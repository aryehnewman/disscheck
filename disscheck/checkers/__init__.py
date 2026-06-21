"""Checker primitives and engines."""

from .base import (
    Status, CheckResult, PDFContentLoader,
    count_words, count_citations, estimate_pages, parse_json_response,
)
from .llm_provider import LLMProvider
from .handbook_parser import (
    HandbookParser, HandbookRequirements, ChapterSpec, SectionSpec,
    RequirementSpec, FormattingSpec, REQUIREMENTS_FORMAT_VERSION,
)
from .dynamic_checker import DynamicChapterChecker
from .quality import GeneralQualityChecker
from .scoring import (
    Scorer, EvaluationResult, Verdict, PriorityAction,
    ChapterScore, SectionScore, print_evaluation,
)

__all__ = [
    "Status", "CheckResult", "PDFContentLoader",
    "count_words", "count_citations", "estimate_pages", "parse_json_response",
    "LLMProvider",
    "HandbookParser", "HandbookRequirements", "ChapterSpec", "SectionSpec",
    "RequirementSpec", "FormattingSpec", "REQUIREMENTS_FORMAT_VERSION",
    "DynamicChapterChecker", "GeneralQualityChecker",
    "Scorer", "EvaluationResult", "Verdict", "PriorityAction",
    "ChapterScore", "SectionScore", "print_evaluation",
]
