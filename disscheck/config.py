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
    """A single LLM provider/model the tool can call."""
    provider: str          # "openai" | "anthropic" | "google"
    model_id: str          # provider-specific model identifier
    env_key: str           # environment variable holding the API key


# Default model IDs. These mirror the originating project's choices; override
# any of them with DISSCHECK_MODEL_ID_{CHATGPT,CLAUDE,GEMINI} or in code.
DEFAULT_MODELS: Dict[str, ModelSpec] = {
    "chatgpt": ModelSpec("openai", "gpt-5.4", "OPENAI_API_KEY"),
    "claude": ModelSpec("anthropic", "claude-opus-4-6", "ANTHROPIC_API_KEY"),
    "gemini": ModelSpec("google", "gemini-3.1-pro-preview", "GOOGLE_API_KEY"),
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

    # --- max characters of section text sent to the LLM per call ---
    max_section_chars: int = 30000

    def model_spec(self, name: Optional[str] = None) -> ModelSpec:
        """Return the ModelSpec for ``name`` (or the configured default)."""
        key = name or self.model
        return self.models.get(key, self.models[DEFAULT_MODEL])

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
        """
        models = dict(DEFAULT_MODELS)
        for key, env in (
            ("chatgpt", "DISSCHECK_MODEL_ID_CHATGPT"),
            ("claude", "DISSCHECK_MODEL_ID_CLAUDE"),
            ("gemini", "DISSCHECK_MODEL_ID_GEMINI"),
        ):
            override_id = os.environ.get(env)
            if override_id:
                base = models[key]
                models[key] = ModelSpec(base.provider, override_id, base.env_key)

        cfg = cls(
            model=os.environ.get("DISSCHECK_MODEL", DEFAULT_MODEL),
            models=models,
            program_name=os.environ.get("DISSCHECK_PROGRAM_NAME", cls.program_name),
            university_name=os.environ.get("DISSCHECK_UNIVERSITY_NAME", cls.university_name),
            field_name=os.environ.get("DISSCHECK_FIELD_NAME", cls.field_name),
            style_guide=os.environ.get("DISSCHECK_STYLE_GUIDE", cls.style_guide),
        )
        if overrides:
            cfg = replace(cfg, **overrides)
        return cfg


def get_available_providers(config: Optional[Config] = None) -> Dict[str, bool]:
    """Return which providers have both their SDK installed and an API key set."""
    config = config or Config()
    available: Dict[str, bool] = {}

    seen = set()
    for spec in config.models.values():
        if spec.provider in seen:
            continue
        seen.add(spec.provider)

        if spec.provider == "openai":
            try:
                import openai  # noqa: F401
                if os.environ.get(spec.env_key):
                    available["openai"] = True
            except ImportError:
                pass
        elif spec.provider == "anthropic":
            try:
                import anthropic  # noqa: F401
                if os.environ.get(spec.env_key):
                    available["anthropic"] = True
            except ImportError:
                pass
        elif spec.provider == "google":
            try:
                import google.generativeai  # noqa: F401
                if os.environ.get(spec.env_key):
                    available["google"] = True
            except ImportError:
                pass

    return available
