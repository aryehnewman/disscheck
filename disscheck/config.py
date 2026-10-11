"""
Central configuration for disscheck.

Everything that was previously hardcoded to one dissertation (model IDs,
scoring weights, words-per-page, and the program/university/field strings that
get injected into LLM prompts) lives here so the tool stays generic.

Values can be overridden three ways, in increasing precedence:
  1. dataclass defaults below
  2. environment variables (see ``Config.from_env``)
  3. explicit keyword arguments / CLI flags
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Dict, Optional


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelSpec:
    """A single LLM provider/model the tool can call.

    ``provider`` names the SDK used to talk to it: "openai", "anthropic" or
    "google". OpenAI-compatible vendors (xAI/Grok, DeepSeek, Qwen, GLM) reuse
    the "openai" SDK with a ``base_url`` override, so several model keys can
    share ``provider="openai"`` while differing by ``base_url`` and ``env_key``.
    """
    provider: str                    # "openai" | "anthropic" | "google"
    model_id: str                    # provider-specific model identifier
    env_key: str                     # environment variable holding the API key
    base_url: Optional[str] = None   # OpenAI-compatible endpoint (else default)
    # How the model's reasoning depth is controlled (see LLMProvider):
    #   ""                 -> no knob; the vendor default is used
    #   "adaptive"         -> Anthropic adaptive thinking + output_config.effort
    #                         (Opus 4.6+, Fable). budget_tokens is a 400 here.
    #   "budget"           -> Anthropic fixed thinking budget (Haiku 4.5, older)
    #   "reasoning_effort" -> OpenAI-style top-level reasoning_effort (GPT-5.x, Kimi K3)
    reasoning: str = ""
    # Effort values the vendor accepts (empty = don't validate client-side).
    efforts: tuple = ()
    # Reasoning models that reject any non-default temperature (GPT-5.5, Kimi
    # K3, every current Anthropic model): temperature is never sent.
    send_temperature: bool = True
    # Output-cap parameter name on the OpenAI-compatible path.
    max_tokens_param: str = "max_completion_tokens"


_FIVE_EFFORTS = ("low", "medium", "high", "xhigh", "max")

# Default model IDs. Override any id with DISSCHECK_MODEL_ID_<KEY> (upper-cased
# registry key, with "-" as "_", e.g. DISSCHECK_MODEL_ID_GEMINI_FLASH) or in
# code. Vendor names drift; scripts/ping_models.py checks each one live.
# Current line-up as of Oct 2026 (gemini / gemini-flash confirmed live on the
# key; the rest from vendor docs -- confirm with the ping script once each key
# is set). Not yet added: Gemini 4 Argon (no public API model ID yet -- add it
# here when Google publishes one), Claude Mythos 5.1 (Project Glasswing only).
DEFAULT_MODELS: Dict[str, ModelSpec] = {
    # --- Anthropic (one key for all) ---
    "fable": ModelSpec("anthropic", "claude-fable-5-1", "ANTHROPIC_API_KEY",
                       reasoning="adaptive", efforts=_FIVE_EFFORTS,
                       send_temperature=False),
    "claude": ModelSpec("anthropic", "claude-opus-5-5", "ANTHROPIC_API_KEY",
                        reasoning="adaptive", efforts=_FIVE_EFFORTS,
                        send_temperature=False),
    "sonnet": ModelSpec("anthropic", "claude-sonnet-5-5", "ANTHROPIC_API_KEY",
                        reasoning="adaptive", efforts=_FIVE_EFFORTS,
                        send_temperature=False),
    "haiku": ModelSpec("anthropic", "claude-haiku-4-5-20251001", "ANTHROPIC_API_KEY",
                       reasoning="budget", send_temperature=False),
    # --- Google (one key for both) ---
    "gemini": ModelSpec("google", "gemini-3.1-pro-preview", "GOOGLE_API_KEY"),
    "gemini-flash": ModelSpec("google", "gemini-3.8-flash", "GOOGLE_API_KEY"),
    # Cheapest + fastest Gemini: dry runs and bulk passes over the corpus.
    "gemini-flash-lite": ModelSpec("google", "gemini-3.5-flash-lite", "GOOGLE_API_KEY"),
    # --- OpenAI: GPT-6 Astra is the flagship, GPT-6.1 Sol the mid tier. Both
    # are reasoning-only (no "none" effort) and reject temperature. ---
    "gpt-astra": ModelSpec("openai", "gpt-6-astra", "OPENAI_API_KEY",
                           reasoning="reasoning_effort", efforts=_FIVE_EFFORTS,
                           send_temperature=False),
    "chatgpt": ModelSpec("openai", "gpt-6.1-sol", "OPENAI_API_KEY",
                         reasoning="reasoning_effort", efforts=_FIVE_EFFORTS,
                         send_temperature=False),
    # --- OpenAI-compatible vendors (same SDK, different base_url + key) ---
    "grok": ModelSpec("openai", "grok-4.7", "XAI_API_KEY", "https://api.x.ai/v1"),
    # DeepSeek V4 Pro may think by default (sources disagree), and thinking
    # counts against max_tokens -- so take the reasoning path for its 64k
    # output headroom. No effort is sent unless --effort is given (vendor
    # default); temperature is sent but ignored while thinking.
    "deepseek": ModelSpec("openai", "deepseek-v4-pro", "DEEPSEEK_API_KEY",
                          "https://api.deepseek.com", reasoning="reasoning_effort"),
    "qwen": ModelSpec("openai", "qwen3.8-max", "DASHSCOPE_API_KEY",
                      "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
    "glm": ModelSpec("openai", "glm-4.6", "ZHIPUAI_API_KEY",      # not re-checked
                     "https://open.bigmodel.cn/api/paas/v4"),
    # Kimi K3: temperature fixed at 1.0 (other values 400); thinking is always
    # on and reasoning_effort accepts only low / high / max (default max).
    "kimi": ModelSpec("openai", "kimi-k3", "MOONSHOT_API_KEY",
                      "https://api.moonshot.ai/v1", reasoning="reasoning_effort",
                      efforts=("low", "high", "max"), send_temperature=False,
                      max_tokens_param="max_tokens"),
}

DEFAULT_MODEL = "gemini"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class Config:
    """Runtime configuration for an evaluation."""

    # --- model selection ---
    model: str = DEFAULT_MODEL
    models: Dict[str, ModelSpec] = field(
        default_factory=lambda: dict(DEFAULT_MODELS)
    )

    # --- scoring weights (must sum to ~1.0) ---
    weight_compliance: float = 0.60
    weight_quality: float = 0.25
    weight_committee: float = 0.15

    # --- aggregation scheme ---
    # "A" (baseline): overall grade = equal-weighted mean of the three bucket
    #     grades (compliance/quality/deep), verdict PASS/FAIL at pass_threshold.
    #     Kept selectable so the before/after aggregation comparison can be run
    #     from the same raw check grades.
    # "B": compliance is pulled out of the quality scalar and reported as
    #     "submission readiness"; the deep checks are aggregated into three
    #     construct axes (soundness = mean of worst-5, significance = mean of
    #     top-3, craft = plain mean); gates on the worst single soundness check
    #     cap the composite; verdict bands FAIL <60 / WARN 60-69 / PASS >=70.
    aggregation: str = "B"
    # Composite axis weights for scheme B (placeholders until refit against
    # ground-truth anchor ranks; the three axes + readiness are the primary
    # report, the scalar is for contexts where a single number is unavoidable).
    weight_soundness: float = 0.5
    weight_significance: float = 0.3
    weight_craft: float = 0.2
    # How the reported deep GRADE is computed under scheme B:
    #   "wholedoc_mean" (default): plain mean of the whole-document review
    #       checks only (Defense Readiness + Research Rigor). On the anchor
    #       corpus (human anchor grades spanning 40-90, Aug 2026) this beat both the axis
    #       composite and the flat all-checks mean: correct ranking on 9/10
    #       anchor pairs, MAE ~7 vs ~8-9. Per-chapter committee dims stay
    #       reported (and in the axes) but no longer drag the score.
    #   "axes": the weighted soundness/significance/craft composite above.
    deep_aggregation: str = "wholedoc_mean"
    # Floor parameters -- explicitly fitted quantities, not truths. The
    # soundness axis stays a floor metric (mean of the worst N), but the hard
    # GATES are OFF by default: capping the composite off a single check proved
    # too aggressive on the pilot corpus -- one 15-grade Feasibility finding
    # tied the calibration pair at the cap, and a single regraded check moved a
    # paper a whole tier. Single-check floors inherit single-run jitter; the
    # worst-N axis already carries the weakness signal into the composite
    # smoothly. Re-enable calibrated gates only if the ground-truth refit
    # earns them, e.g. soundness_gates=((30, 40), (45, 55), (60, 70)).
    soundness_worst_n: int = 5
    # ((worst-soundness-threshold, composite-cap), ...); empty = no gating.
    soundness_gates: tuple = ()

    # --- thresholds / metrics ---
    words_per_page: int = 250
    pass_threshold: int = 70       # grade >= this -> PASS
    warn_threshold: int = 60       # grade in [warn, pass) -> WARN; below -> FAIL

    # --- prompt context (replaces dissertation-specific literals) ---
    # Used to phrase the reviewer persona and avoid topic-specific assumptions.
    program_name: str = "doctoral dissertation"
    university_name: str = ""
    field_name: str = "the candidate's field"
    style_guide: str = "APA 7"
    current_year: Optional[int] = None   # None -> resolved to the real year

    # --- feature toggles ---
    enable_quality: bool = True
    enable_committee: bool = True
    # Whole-document "would this pass a defense?" review: the gap/contribution
    # bargain, the problem->questions->method->results->contribution thread,
    # whether claims are supported by evidence, and limitations/validity.
    enable_defense_review: bool = True
    # Whole-document strict research-rigor / validity review: a demanding
    # methodologist's pass over statistical conclusion, internal, construct, and
    # external validity plus originality -- deliberately stricter than the
    # (mid-tier-calibrated) committee/defense passes. Scores into the deep bucket.
    enable_rigor_review: bool = True

    # Per-dimension weights inside each bucket's average (None -> the tiers in
    # scoring.DEFAULT_DIMENSION_WEIGHTS: core-soundness deep questions x3,
    # important ones x2, everything else x1). Override with a full label->weight
    # dict to run a different weighting scheme.
    dimension_weights: Optional[Dict[str, float]] = None

    # --- max characters of section text sent to the LLM per call ---
    max_section_chars: int = 30000

    # --- minimum seconds between LLM calls (0 = no throttle) ---
    # Free-tier Gemini keys cap requests per minute (~10 RPM on flash models);
    # ~6.5s pacing keeps a full ~200-call review under that cap instead of
    # burning 429 retries. Env: DISSCHECK_MIN_CALL_INTERVAL.
    min_call_interval: float = 0.0

    # --- reasoning / "thinking" effort ---
    # None  -> use each call site's built-in default budget (current behavior).
    # 0     -> disable extended thinking entirely (a "low/off" variant).
    # N     -> force this thinking-token budget everywhere (a "high" variant).
    # Only the Anthropic path consumes this today; it's the knob for a
    # thinking-effort ablation on one model (e.g. Fable high vs low).
    thinking_budget: Optional[int] = None
    # Reasoning effort for models with an effort knob (ModelSpec.reasoning
    # "adaptive" or "reasoning_effort"): "low" .. "max". None -> don't send it
    # and use the vendor default (Opus 5.5 defaults to "medium", Kimi K3 to
    # "max"). Pin it for study runs so the setting is explicit in run_info.
    # Env: DISSCHECK_EFFORT.
    effort: Optional[str] = None

    # Shared per-run call tally (a checkers.call_stats.CallStats). The
    # Evaluator sets a fresh one per paper so every LLMProvider built from this
    # config -- one per chapter checker plus the quality checker -- counts into
    # the same place. Not a setting; never set it by hand.
    call_stats: Optional[object] = field(default=None, repr=False, compare=False)

    def model_spec(self, name: Optional[str] = None) -> ModelSpec:
        """Return the ModelSpec for ``name`` (or the configured default)."""
        key = name or self.model
        return self.models.get(key, self.models[DEFAULT_MODEL])

    def thinking_tokens(self, default: int) -> Optional[int]:
        """Resolve the thinking budget for a call whose built-in default is
        ``default``: the configured override if set, else ``default``."""
        return self.thinking_budget if self.thinking_budget is not None else default

    def year(self) -> int:
        """Resolve the year used in prompts (real current year unless pinned)."""
        return self.current_year or datetime.now().year

    # ------------------------------------------------------------------

    @classmethod
    def from_env(cls, **overrides) -> "Config":
        """Build a Config from environment variables, then apply overrides.

        Recognized env vars:
          DISSCHECK_MODEL                 default model key
          DISSCHECK_MODEL_ID_CHATGPT      override gpt model id
          DISSCHECK_MODEL_ID_CLAUDE       override claude model id
          DISSCHECK_MODEL_ID_GEMINI       override gemini model id
          DISSCHECK_PROGRAM_NAME          program string for prompts
          DISSCHECK_UNIVERSITY_NAME       university string for prompts
          DISSCHECK_FIELD_NAME            field string for prompts
          DISSCHECK_STYLE_GUIDE           citation/format style
          DISSCHECK_AGGREGATION           scoring scheme: "A" (baseline) or "B"
          DISSCHECK_THINKING_BUDGET       thinking-token budget ("budget" models)
          DISSCHECK_EFFORT                reasoning effort (effort-knob models)
        """
        models = dict(DEFAULT_MODELS)
        # Any registry key can be re-pointed with DISSCHECK_MODEL_ID_<KEY>.
        for key, base in list(models.items()):
            override_id = os.environ.get(
                f"DISSCHECK_MODEL_ID_{key.upper().replace('-', '_')}")
            if override_id:
                models[key] = replace(base, model_id=override_id)

        thinking_env = os.environ.get("DISSCHECK_THINKING_BUDGET")
        interval_env = os.environ.get("DISSCHECK_MIN_CALL_INTERVAL")
        cfg = cls(
            model=os.environ.get("DISSCHECK_MODEL", DEFAULT_MODEL),
            models=models,
            min_call_interval=float(interval_env) if interval_env not in (None, "") else 0.0,
            program_name=os.environ.get("DISSCHECK_PROGRAM_NAME", cls.program_name),
            university_name=os.environ.get("DISSCHECK_UNIVERSITY_NAME", cls.university_name),
            field_name=os.environ.get("DISSCHECK_FIELD_NAME", cls.field_name),
            style_guide=os.environ.get("DISSCHECK_STYLE_GUIDE", cls.style_guide),
            aggregation=os.environ.get("DISSCHECK_AGGREGATION", cls.aggregation).upper(),
            thinking_budget=int(thinking_env) if thinking_env not in (None, "") else None,
            effort=os.environ.get("DISSCHECK_EFFORT") or None,
        )
        if overrides:
            cfg = replace(cfg, **overrides)
        return cfg


# Import module name for each provider's SDK.
_PROVIDER_SDK = {
    "openai": ("openai",),
    "anthropic": ("anthropic",),
    # Current SDK first; the EOL'd google-generativeai kept as fallback.
    "google": ("google.genai", "google.generativeai"),
}


def get_available_providers(config: Optional[Config] = None) -> Dict[str, bool]:
    """Return which *model keys* are runnable: SDK installed AND API key set.

    Keyed by registry key ("gemini", "claude", "grok", ...), not by provider,
    because the OpenAI-compatible vendors share the "openai" SDK yet each needs
    its own key and endpoint.
    """
    import importlib
    config = config or Config()
    sdk_ok: Dict[str, bool] = {}
    available: Dict[str, bool] = {}
    for key, spec in config.models.items():
        modules = _PROVIDER_SDK.get(spec.provider)
        if not modules:
            available[key] = False
            continue
        for module in modules:
            if module not in sdk_ok:
                try:
                    importlib.import_module(module)
                    sdk_ok[module] = True
                except ImportError:
                    sdk_ok[module] = False
            if sdk_ok[module]:
                break
        available[key] = bool(any(sdk_ok.get(m) for m in modules)
                              and os.environ.get(spec.env_key))
    return available
