"""
Per-run LLM call accounting: what was called, what failed, and what it cost.

One ``CallStats`` is shared by every ``LLMProvider`` built for a paper (the
Evaluator puts it on the Config), so a run's eval JSON can say exactly how many
calls it made, how many failed and why, which review passes were lost, and how
many tokens / dollars it spent. Without this a failed call just drops its check
out of every denominator and the score looks normal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


# USD per 1M tokens (input, output), standard short-context rates. Output
# includes thinking / reasoning tokens, which every vendor bills as output.
# Prices drift -- re-check before quoting a study budget. Sources (Oct 2026):
# Anthropic model table; Google Gemini API pricing (3.8 Flash rises to
# 1.50 / 7.50 on 2027-01-01; 3.1 Pro is 4 / 18 above 200K-token prompts);
# OpenAI pricing (GPT-6 Astra, GPT-6.1 Sol; both higher above 272K-token
# prompts); xAI, Qwen, Moonshot and DeepSeek price cards. A model missing here
# (GLM) reports cost_usd = None.
PRICES_PER_MTOK: Dict[str, tuple] = {
    "claude-fable-5-1": (10.00, 50.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gpt-6-astra": (10.00, 50.00),
    "gpt-6.1-sol": (2.00, 10.00),
    "grok-4.7": (2.00, 6.00),
    "qwen3.8-max": (2.00, 6.00),
    "kimi-k3": (3.00, 15.00),
    # Peak rate; off-peak is half (0.66 / 1.98), so this is an upper bound.
    "deepseek-v4-pro": (1.32, 3.96),
}


def price_for(model_id: str) -> Optional[tuple]:
    return PRICES_PER_MTOK.get(model_id)


@dataclass
class CallStats:
    """Mutable tally shared across one paper's providers."""
    calls: int = 0                  # raw API attempts (incl. retries)
    ok: int = 0                     # attempts that returned text
    errors: int = 0                 # attempts that raised (after classification)
    retries: int = 0                # rate-limit / 5xx backoffs taken
    refusals: int = 0               # stop_reason "refusal" / safety block
    truncated: int = 0              # hit the output cap (stop/finish = max tokens)
    empty: int = 0                  # returned no text
    input_tokens: int = 0
    output_tokens: int = 0          # includes thinking where the vendor reports it
    thinking_tokens: int = 0        # subset of output, where reported separately
    error_samples: List[str] = field(default_factory=list)
    # Review passes whose results were lost after all retries -- the checks
    # they would have produced are absent from the scores.
    failed_passes: List[str] = field(default_factory=list)
    model_id: str = ""

    def add_usage(self, input_tokens: int = 0, output_tokens: int = 0,
                  thinking_tokens: int = 0):
        self.input_tokens += int(input_tokens or 0)
        self.output_tokens += int(output_tokens or 0)
        self.thinking_tokens += int(thinking_tokens or 0)

    def note_error(self, msg: str):
        self.errors += 1
        if len(self.error_samples) < 10:
            self.error_samples.append(msg[:300])

    def failed_pass(self, label: str):
        self.failed_passes.append(label)

    def cost_usd(self) -> Optional[float]:
        p = price_for(self.model_id)
        if p is None:
            return None
        return round(self.input_tokens / 1e6 * p[0] + self.output_tokens / 1e6 * p[1], 4)

    def summary(self) -> dict:
        return {
            "calls": self.calls, "ok": self.ok, "errors": self.errors,
            "retries": self.retries, "refusals": self.refusals,
            "truncated": self.truncated, "empty": self.empty,
            "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "cost_usd": self.cost_usd(),
            "failed_passes": list(self.failed_passes),
            "error_samples": list(self.error_samples),
            "complete": not self.failed_passes,
        }
