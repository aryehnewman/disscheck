"""
Unified LLM provider.

The originating project duplicated ``_init_llm_client`` / ``_call_llm`` across
four modules (base, handbook_parser, dynamic_checker, quality). This is the one
place that knows how to talk to OpenAI, Anthropic, and Google:

  - OpenAI   : chat.completions; reasoning models (GPT-5.5, Kimi K3) get
               ``reasoning_effort`` and no temperature (they 400 on it)
  - Anthropic: always streamed. "adaptive" models (Opus 4.6+, Fable) get
               adaptive thinking + ``output_config.effort`` -- budget_tokens is
               a 400 on them; "budget" models (Haiku 4.5) keep the fixed
               thinking budget when the call site asks for one
  - Google   : ``generate_content`` with a JSON response mime type

Every attempt is tallied into a shared ``CallStats`` (tokens, refusals,
truncations, errors) so a run can report what it cost and what it lost.
"""

from __future__ import annotations

import os
import re
import time
from typing import Optional

from ..config import Config, ModelSpec
from .call_stats import CallStats


def describe_settings(config: Config, model_key: Optional[str] = None) -> dict:
    """The request settings a provider for ``model_key`` resolves to (no client,
    no API call) -- what goes in an eval's run_info."""
    key = model_key or config.model
    spec = config.model_spec(key)
    r = spec.reasoning
    return {
        "model_key": key,
        "provider": spec.provider,
        "model_id": spec.model_id,
        "base_url": spec.base_url,
        "reasoning_control": r or "vendor-default",
        "effort": ((config.effort or "vendor-default")
                   if r in ("adaptive", "reasoning_effort") else None),
        # Only "budget" models consume a thinking budget; None there means
        # each call site's built-in default (quality passes: 10000).
        "thinking_budget": config.thinking_budget if r == "budget" else None,
        "temperature_sent": spec.send_temperature,
    }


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
        self.effort = getattr(self.config, "effort", None)
        self._validate_effort()
        # Shared with every other provider of this run when the Evaluator set
        # one; a private tally otherwise (CLI one-offs, scripts).
        self.stats = getattr(self.config, "call_stats", None) or CallStats()
        if not self.stats.model_id:
            self.stats.model_id = self.model_id
        self._init_client(api_key)

    def _validate_effort(self):
        """Fail loudly at construction on an effort the model can't take --
        otherwise every call 400s and the run silently loses its checks."""
        e = self.effort
        if not e or self.spec.reasoning not in ("adaptive", "reasoning_effort"):
            return
        if e == "off":
            raise ValueError(f"{self.model_key} ({self.model_id}) cannot turn "
                             "reasoning off; use its lowest effort instead.")
        if self.spec.efforts and e not in self.spec.efforts:
            raise ValueError(f"{self.model_key} ({self.model_id}) accepts effort "
                             f"{', '.join(self.spec.efforts)}; got {e!r}.")

    def settings(self) -> dict:
        """The resolved request settings, for the run's provenance record."""
        return describe_settings(self.config, self.model_key)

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

        stats = self._stats()
        for attempt in range(len(self._RATE_BACKOFF) + 1):
            self._last_call = time.monotonic()
            result = self._complete_once(system_prompt, user_prompt, temperature,
                                         max_tokens, json_mode, thinking_budget)
            stats.calls += 1
            if not isinstance(result, Exception):
                if result:
                    stats.ok += 1
                else:
                    stats.empty += 1      # no text (incl. refusals)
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
                stats.note_error(f"{exc_name}: {msg}")
                return None
            stats.retries += 1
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
                return self._openai_once(system_prompt, user_prompt, temperature,
                                         max_tokens)
            elif self.provider == "anthropic":
                return self._anthropic_once(system_prompt, user_prompt,
                                            max_tokens, thinking_budget)
            elif self.provider == "google":
                return self._google_once(system_prompt, user_prompt, temperature,
                                         max_tokens, json_mode)
        except Exception as e:  # noqa: BLE001
            return e

        return None

    # --- per-vendor calls ---------------------------------------------------

    def _stats(self) -> CallStats:
        st = getattr(self, "stats", None)
        if st is None:                       # providers built without __init__
            st = self.stats = CallStats()
        return st

    def _openai_once(self, system_prompt, user_prompt, temperature, max_tokens):
        spec = self.spec
        kwargs = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if spec.send_temperature:
            kwargs["temperature"] = temperature
        if spec.reasoning == "reasoning_effort":
            # Reasoning tokens count against the output cap, so leave headroom
            # (billing is per token used, not per token allowed).
            kwargs[spec.max_tokens_param] = max(max_tokens, 64000)
            if self.effort:
                kwargs["reasoning_effort"] = self.effort
        else:
            kwargs[spec.max_tokens_param] = max_tokens
        response = self.client.chat.completions.create(**kwargs)

        st = self._stats()
        u = getattr(response, "usage", None)
        if u is not None:
            details = getattr(u, "completion_tokens_details", None)
            st.add_usage(getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0),
                         getattr(details, "reasoning_tokens", 0) if details else 0)
        choice = response.choices[0]
        if choice.finish_reason == "content_filter":
            st.refusals += 1
            return None
        if choice.finish_reason == "length":
            st.truncated += 1
        return (choice.message.content or "").strip()

    def _anthropic_once(self, system_prompt, user_prompt, max_tokens, thinking_budget):
        # Temperature is never sent: current Claude models reject it.
        kwargs = {
            "model": self.model_id,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if self.spec.reasoning == "adaptive":
            # Opus 4.6+ / Fable: adaptive thinking, depth set by effort.
            # Thinking counts against max_tokens, so give it headroom. Sent via
            # extra_body so SDKs without these typed params still pass them.
            extra = {"thinking": {"type": "adaptive"}}
            if self.effort:
                extra["output_config"] = {"effort": self.effort}
            kwargs["extra_body"] = extra
            kwargs["max_tokens"] = max(max_tokens, 64000)
        elif thinking_budget:
            # Fixed-budget models (Haiku 4.5): thinking counts against
            # max_tokens, so the answer's own allowance goes on top of the
            # budget -- otherwise a long answer (the defense review) truncates
            # and a retry's larger max_tokens never takes effect.
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
            kwargs["max_tokens"] = min(thinking_budget + max(max_tokens, 6000), 64000)
        else:
            kwargs["max_tokens"] = max_tokens
        with self.client.messages.stream(**kwargs) as stream:
            message = stream.get_final_message()

        st = self._stats()
        u = getattr(message, "usage", None)
        if u is not None:
            st.add_usage((getattr(u, "input_tokens", 0) or 0)
                         + (getattr(u, "cache_read_input_tokens", 0) or 0)
                         + (getattr(u, "cache_creation_input_tokens", 0) or 0),
                         getattr(u, "output_tokens", 0))
        if message.stop_reason == "refusal":
            st.refusals += 1
            return None
        if message.stop_reason == "max_tokens":
            st.truncated += 1
        # Thinking models put a thinking block first; keep only the text.
        text = "".join(b.text for b in message.content if getattr(b, "type", "") == "text")
        return text.strip()

    def _google_once(self, system_prompt, user_prompt, temperature, max_tokens, json_mode):
        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        gen_config = {
            "temperature": temperature,
            # Gemini 3.x thinks by default and thinking counts against this
            # cap; at 8000, Flash truncated some compliance passes on every
            # retry and lost them. Billing is per token used, not allowed.
            "max_output_tokens": max(max_tokens, 64000),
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

        st = self._stats()
        um = getattr(response, "usage_metadata", None)
        if um is not None:
            # Thinking tokens are billed as output but reported separately.
            thoughts = getattr(um, "thoughts_token_count", 0) or 0
            st.add_usage(getattr(um, "prompt_token_count", 0) or 0,
                         (getattr(um, "candidates_token_count", 0) or 0) + thoughts,
                         thoughts)
        candidates = getattr(response, "candidates", None) or []
        reason = str(getattr(candidates[0], "finish_reason", "") or "") if candidates else ""
        if "MAX_TOKENS" in reason:
            st.truncated += 1
        elif any(k in reason for k in ("SAFETY", "PROHIBITED", "BLOCKLIST", "RECITATION")):
            st.refusals += 1
        text = response.text
        return text.strip() if text else None
