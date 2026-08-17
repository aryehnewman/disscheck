"""
Unified LLM provider.

The originating project duplicated ``_init_llm_client`` / ``_call_llm`` across
four modules (base, handbook_parser, dynamic_checker, quality). This is the one
place that knows how to talk to OpenAI, Anthropic, and Google, preserving each
provider's original behavior:

  - OpenAI   : chat.completions with ``max_completion_tokens``
  - Anthropic: plain ``messages.create`` OR a streaming call with extended
               thinking when ``thinking_budget`` is set (used by quality checks)
  - Google   : ``generate_content`` with a JSON response mime type
"""

from __future__ import annotations

import os
import re
import time
from typing import Optional

from ..config import Config, ModelSpec


class LLMProvider:
    """Wraps a single provider/model and exposes a uniform ``complete`` call."""

    # Backoff schedule (seconds) for rate-limit (429/quota) errors. Free-tier
    # Gemini keys cap requests per MINUTE, so waiting out the window and
    # retrying usually succeeds; daily-quota exhaustion won't, hence the cap.
    _RATE_BACKOFF = (15, 30, 60, 120)
    # Shorter fuse for transient 5xx / "model overloaded" server blips.
    _TRANSIENT_BACKOFF = (5, 10, 20, 40)

    def __init__(self, model_key: Optional[str] = None,
                 config: Optional[Config] = None, api_key: Optional[str] = None):
        self.config = config or Config()
        self.model_key = model_key or self.config.model
        self.spec: ModelSpec = self.config.model_spec(self.model_key)
        self.provider = self.spec.provider
        self.model_id = self.spec.model_id
        self.env_key = self.spec.env_key
        self.client = None
        # Minimum seconds between calls (0 = no throttle). Lets free-tier keys
        # pace a ~200-call run under their requests-per-minute cap instead of
        # slamming into 429s. Config field; DISSCHECK_MIN_CALL_INTERVAL env.
        self.min_call_interval = float(
            getattr(self.config, "min_call_interval", 0.0) or 0.0)
        self._last_call = 0.0
        self._init_client(api_key)

    # ------------------------------------------------------------------

    def _init_client(self, api_key: Optional[str] = None):
        try:
            if self.provider == "openai":
                from openai import OpenAI
                key = api_key or os.environ.get(self.env_key)
                if key:
                    # base_url lets OpenAI-compatible vendors (Grok, DeepSeek,
                    # Qwen, GLM) reuse this same client path.
                    kwargs = {"api_key": key}
                    if self.spec.base_url:
                        kwargs["base_url"] = self.spec.base_url
                    self.client = OpenAI(**kwargs)
            elif self.provider == "anthropic":
                from anthropic import Anthropic
                key = api_key or os.environ.get(self.env_key)
                if key:
                    self.client = Anthropic(api_key=key)
            elif self.provider == "google":
                key = api_key or os.environ.get(self.env_key)
                if key:
                    try:
                        from google import genai as google_genai  # current SDK
                        self.client = google_genai.Client(api_key=key)
                        self._google_sdk = "genai"
                    except ImportError:
                        # google-generativeai is EOL'd; kept as a fallback for
                        # environments that still have only the old package.
                        import google.generativeai as legacy_genai
                        legacy_genai.configure(api_key=key)
                        self.client = legacy_genai.GenerativeModel(self.model_id)
                        self._google_sdk = "legacy"
        except Exception as e:  # noqa: BLE001 - surface init failures, keep running
            print(f"Failed to initialize {self.provider} client: {e}")
            self.client = None

    @property
    def available(self) -> bool:
        return self.client is not None

    # ------------------------------------------------------------------

    def complete(self, system_prompt: str, user_prompt: str,
                 temperature: float = 0.1, max_tokens: int = 2000,
                 json_mode: bool = True,
                 thinking_budget: Optional[int] = None) -> Optional[str]:
        """Call the model and return its text response (or None on failure).

        ``thinking_budget`` (Anthropic only) enables extended thinking via a
        streaming request, mirroring the original quality-checker behavior.
        ``json_mode`` (Google only) requests an application/json response.
        """
        if not self.client:
            return None

        # Pace calls for rate-limited (free-tier) keys.
        if self.min_call_interval > 0:
            wait = self.min_call_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)

        for attempt in range(len(self._RATE_BACKOFF) + 1):
            self._last_call = time.monotonic()
            result = self._complete_once(system_prompt, user_prompt, temperature,
                                         max_tokens, json_mode, thinking_budget)
            if not isinstance(result, Exception):
                return result
            msg = str(result)
            low = msg.lower()
            exc_name = type(result).__name__
            rate_limited = ("429" in msg or "quota" in low or "rate limit" in low
                            or "ResourceExhausted" in exc_name)
            # 5xx / "model overloaded" are transient server-side blips (brand-new
            # models hit them often) -- retry those too, on a shorter fuse.
            transient = (any(c in msg for c in ("500 ", "502 ", "503", "504"))
                         or "overloaded" in low or "service unavailable" in low
                         or "try again later" in low
                         or exc_name in ("ServiceUnavailable", "InternalServerError",
                                         "DeadlineExceeded", "APIConnectionError"))
            if not (rate_limited or transient) or attempt >= len(self._RATE_BACKOFF):
                print(f"LLM call error ({self.provider}): {msg}")
                return None
            if rate_limited:
                # Honor the server-suggested delay when present, else back off.
                m = re.search(r"retry_delay\D*(\d+)", msg)
                delay = max(int(m.group(1)) + 1 if m else 0, self._RATE_BACKOFF[attempt])
                reason = "rate-limited"
            else:
                delay = self._TRANSIENT_BACKOFF[attempt]
                reason = "server busy (5xx)"
            print(f"  ⏳ {reason} ({self.provider}); retrying in {delay}s "
                  f"(attempt {attempt + 1}/{len(self._RATE_BACKOFF)})")
            time.sleep(delay)
        return None

    def _complete_once(self, system_prompt, user_prompt, temperature,
                       max_tokens, json_mode, thinking_budget):
        """One raw call. Returns the text (or None) on success, or the caught
        exception object so the retry loop can classify it."""
        try:
            if self.provider == "openai":
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_completion_tokens=max_tokens,
                )
                return response.choices[0].message.content.strip()

            elif self.provider == "anthropic":
                if thinking_budget:
                    # Extended thinking requires streaming and a max_tokens
                    # budget larger than the thinking budget.
                    text_content = ""
                    stream_max = max(max_tokens, thinking_budget + 6000)
                    with self.client.messages.stream(
                        model=self.model_id,
                        max_tokens=stream_max,
                        thinking={"type": "enabled", "budget_tokens": thinking_budget},
                        system=system_prompt,
                        messages=[{"role": "user", "content": user_prompt}],
                    ) as stream:
                        for event in stream:
                            if getattr(event, "type", None) == "content_block_delta":
                                delta = getattr(event, "delta", None)
                                if delta is not None and hasattr(delta, "text"):
                                    text_content += delta.text
                    return text_content.strip()

                response = self.client.messages.create(
                    model=self.model_id,
                    max_tokens=max_tokens,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                return response.content[0].text.strip()

            elif self.provider == "google":
                full_prompt = f"{system_prompt}\n\n{user_prompt}"
                gen_config = {
                    "temperature": temperature,
                    # Gemini needs generous limits for complex JSON responses.
                    "max_output_tokens": max(max_tokens, 8000),
                }
                if json_mode:
                    gen_config["response_mime_type"] = "application/json"
                if getattr(self, "_google_sdk", "") == "genai":
                    response = self.client.models.generate_content(
                        model=self.model_id, contents=full_prompt,
                        config=gen_config,
                    )
                else:
                    response = self.client.generate_content(
                        full_prompt, generation_config=gen_config
                    )
                return response.text.strip()

        except Exception as e:  # noqa: BLE001
            return e

        return None
