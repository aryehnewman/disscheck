"""
disscheck - LLM-based dissertation compliance feedback.

Evaluate a dissertation draft against a university handbook (optional) and get
structured, actionable feedback on what to fix.

Library usage:
    from disscheck import Config, Evaluator

    evaluator = Evaluator(Config.from_env(model="claude"))
    result, items, requirements = evaluator.run("draft.pdf", handbook_path="handbook.pdf")
    print(result.overall_grade, result.verdict.status)
"""

from .config import Config, ModelSpec, get_available_providers
from .orchestrator import Evaluator
from .checkers.base import Status, CheckResult
from .checkers.handbook_parser import (
    HandbookParser, HandbookRequirements, ChapterSpec, SectionSpec, RequirementSpec,
)
from .checkers.scoring import EvaluationResult, Verdict, Scorer, print_evaluation

__version__ = "0.1.0"

__all__ = [
    "Config", "ModelSpec", "get_available_providers",
    "Evaluator",
    "Status", "CheckResult",
    "HandbookParser", "HandbookRequirements", "ChapterSpec", "SectionSpec", "RequirementSpec",
    "EvaluationResult", "Verdict", "Scorer", "print_evaluation",
    "__version__",
]
