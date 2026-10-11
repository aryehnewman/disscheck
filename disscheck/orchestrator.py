"""
Evaluator - the top-level orchestration.

Pipeline:
  1. Resolve a HandbookRequirements set:
       - no handbook given      -> bundled generic doctoral rubric
       - <handbook>.json        -> pre-parsed requirements
       - <handbook>.pdf         -> parse via LLM (cached next to the PDF)
  2. Run DynamicChapterChecker per chapter (handbook compliance).
  3. Run GeneralQualityChecker (quality + committee review), if enabled.
  4. Score everything into an EvaluationResult, keeping the raw CheckResults
     so a human-rating sheet can be exported.
"""

from __future__ import annotations

import platform
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Optional, Tuple

from .config import Config
from .checkers.base import CheckResult, PDFContentLoader, chapter_split_warnings
from .checkers.call_stats import CallStats
from .checkers.llm_provider import describe_settings
from .checkers.handbook_parser import HandbookParser, HandbookRequirements
from .checkers.dynamic_checker import DynamicChapterChecker
from .checkers.quality import GeneralQualityChecker
from .checkers.scoring import Scorer, EvaluationResult

DEFAULTS_PATH = Path(__file__).parent / "defaults" / "generic_dissertation.requirements.json"
# Rubrics shipped with the package, selectable by name instead of a path
# (``--handbook marymount-dsc``). The Marymount set is the parsed Cybersecurity
# DSc handbook (Fall 2025) -- the requirements only, no handbook text.
BUILTIN_RUBRICS = {
    "generic": DEFAULTS_PATH,
    "marymount-dsc": Path(__file__).parent / "defaults" / "marymount_dsc.requirements.json",
}


class Evaluator:
    """Evaluate a dissertation draft against handbook or generic requirements."""

    def __init__(self, config: Optional[Config] = None, api_key: Optional[str] = None):
        self.config = config or Config.from_env()
        self.api_key = api_key

    # ------------------------------------------------------------------
    # Requirements resolution (the "handbook is optional" logic)
    # ------------------------------------------------------------------

    def load_default_requirements(self) -> HandbookRequirements:
        reqs = HandbookRequirements.load(str(DEFAULTS_PATH))
        reqs.source = "generic_defaults"
        return reqs

    def load_requirements(self, handbook_path: Optional[str] = None,
                          no_cache: bool = False) -> HandbookRequirements:
        """Resolve a requirements set from the handbook argument (which may be None)."""
        if not handbook_path or handbook_path == "generic":
            print("No handbook provided -- using the bundled generic doctoral rubric.")
            return self.load_default_requirements()
        if handbook_path in BUILTIN_RUBRICS:
            print(f"Using the built-in '{handbook_path}' rubric.")
            reqs = HandbookRequirements.load(str(BUILTIN_RUBRICS[handbook_path]))
            reqs.source = "handbook"
            return reqs

        hp = Path(handbook_path)
        if not hp.exists():
            raise FileNotFoundError(f"Handbook not found: {hp}")

        if hp.suffix.lower() == ".json":
            print(f"Loading pre-parsed requirements: {hp.name}")
            reqs = HandbookRequirements.load(str(hp))
            reqs.source = reqs.source or "handbook"
            return reqs

        # PDF handbook: use cache if present (unless disabled).
        auto_cache = str(hp.with_suffix("")) + ".requirements.json"
        if not no_cache and Path(auto_cache).exists():
            print(f"Found cached requirements: {auto_cache}")
            reqs = HandbookParser.load_cached(auto_cache, str(hp))
            reqs.source = "handbook"
            return reqs

        print(f"\nParsing handbook: {hp.name} (this may take a minute; result is cached)")
        parser = HandbookParser(str(hp), config=self.config, api_key=self.api_key)
        reqs = parser.parse()
        parser.save_cached(auto_cache)
        return reqs

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, draft_path: str, requirements: HandbookRequirements,
                 chapters: Optional[List[int]] = None
                 ) -> Tuple[EvaluationResult, List[CheckResult]]:
        """Run the checks and score them. Returns (result, raw_check_results)."""
        draft = Path(draft_path)
        if not draft.exists():
            raise FileNotFoundError(f"Draft not found: {draft}")

        start = time.time()
        started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        chapters_to_check = chapters or [c.number for c in requirements.chapters]
        check_results: List[CheckResult] = []
        # One shared tally for every provider this paper's checkers build, so
        # failures and spend are counted per run (not per checker).
        stats = CallStats()
        run_config = replace(self.config, call_stats=stats)

        # Show how the PDF was split into chapters before any LLM call: every
        # check reads chapter text, so a bad split silently grades the wrong
        # pages. Deterministic, no API cost.
        split = _chapter_split(draft, [c.number for c in requirements.chapters])

        # 1) Handbook / rubric compliance, chapter by chapter.
        for chapter_spec in requirements.chapters:
            if chapter_spec.number not in chapters_to_check:
                continue
            checker = DynamicChapterChecker(
                pdf_path=str(draft),
                chapter_spec=chapter_spec,
                handbook_requirements=requirements,
                config=run_config,
                api_key=self.api_key,
            )
            check_results.extend(checker.run_all_checks())

        # 2) General quality + committee review.
        if self.config.enable_quality:
            chapter_titles = {c.number: c.title for c in requirements.chapters}
            quality_checker = GeneralQualityChecker(
                str(draft), config=run_config,
                chapter_titles=chapter_titles, api_key=self.api_key,
            )
            quality_checker.run_all_checks(chapters=chapters_to_check)
            check_results.extend(quality_checker.results)

        # 3) Score.
        scorer = Scorer(check_results, config=self.config)
        result = scorer.compute()
        result.paper_path = str(draft)
        result.requirements_source = requirements.source
        result.university_name = requirements.university_name
        result.program_name = requirements.program_name
        result.model_used = self.config.model
        result.timestamp = datetime.now().isoformat()
        result.duration_seconds = round(time.time() - start, 1)
        result.run_info = self._run_info(run_config, stats, started_at)
        result.run_info["chapter_split"] = split
        _warn_if_incomplete(result.run_info)
        return result, check_results

    def _run_info(self, run_config: Config, stats: CallStats, started_at: str) -> dict:
        """Everything needed to say exactly what produced a result."""
        info = describe_settings(run_config)
        info.update({
            "started_at_utc": started_at,
            "git_commit": _git_commit(),
            "python": platform.python_version(),
            "sdk_versions": _sdk_versions(),
            "aggregation": run_config.aggregation,
            "deep_aggregation": run_config.deep_aggregation,
            "calls": stats.summary(),
        })
        return info

    def run(self, draft_path: str, handbook_path: Optional[str] = None,
            chapters: Optional[List[int]] = None, no_cache: bool = False
            ) -> Tuple[EvaluationResult, List[CheckResult], HandbookRequirements]:
        """Full pipeline: resolve requirements, evaluate, return everything."""
        requirements = self.load_requirements(handbook_path, no_cache=no_cache)
        result, check_results = self.evaluate(draft_path, requirements, chapters=chapters)
        if handbook_path:
            result.handbook_path = str(handbook_path)
        return result, check_results, requirements


# ---------------------------------------------------------------------------
# Provenance helpers
# ---------------------------------------------------------------------------

def _git_commit() -> str:
    """HEAD commit of the disscheck checkout, '+dirty' if it has local edits."""
    root = Path(__file__).resolve().parent.parent
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=root, capture_output=True, text=True,
                               timeout=10).stdout.strip()
        return f"{sha}+dirty" if sha and dirty else (sha or "unknown")
    except Exception:  # noqa: BLE001 - not a git checkout (pip install, Colab)
        return "unknown"


def _sdk_versions() -> dict:
    out = {}
    for name, module in (("anthropic", "anthropic"), ("openai", "openai"),
                         ("google-genai", "google.genai")):
        try:
            mod = __import__(module, fromlist=["__version__"])
            out[name] = getattr(mod, "__version__", "?")
        except ImportError:
            pass
    return out


def _warn_if_incomplete(info: dict):
    c = info.get("calls", {})
    cost = c.get("cost_usd")
    print(f"\nRun accounting [{info.get('model_id')}]: {c.get('calls', 0)} calls, "
          f"{c.get('errors', 0)} errors, {c.get('refusals', 0)} refusals, "
          f"{c.get('truncated', 0)} truncated, {c.get('retries', 0)} retries | "
          f"{c.get('input_tokens', 0):,} in / {c.get('output_tokens', 0):,} out tokens"
          + (f" | ${cost:.2f}" if cost is not None else " | cost: no price on file"))
    if c.get("failed_passes"):
        print("!" * 70)
        print(f"!! INCOMPLETE RUN: {len(c['failed_passes'])} review pass(es) lost after "
              "all retries -- their checks are missing from the scores:")
        for label in c["failed_passes"]:
            print(f"!!   - {label}")
        for sample in c.get("error_samples", [])[:3]:
            print(f"!!   error: {sample}")
        print("!" * 70)


class UnreadablePDFError(ValueError):
    """The PDF's text layer can't be reviewed (garbled fonts, scan, letter-spaced)."""


def _chapter_split(draft: Path, expected: List[int]) -> dict:
    """Print the chapter map and any split problems; return them for run_info.

    Raises UnreadablePDFError -- before any LLM call is paid for -- when the
    text layer is garbage, since every check would grade gibberish.
    """
    try:
        loader = PDFContentLoader(str(draft))
        unreadable = loader.text_layer_problem()
    except Exception as e:  # noqa: BLE001 - the checkers will report a bad PDF
        print(f"\n(chapter map unavailable: {e})")
        return {}
    if unreadable:
        raise UnreadablePDFError(f"{draft.name}: {unreadable}. Skipped; no API calls made.")
    cmap = loader.chapter_map()
    problems, notes = chapter_split_warnings(cmap, expected=tuple(expected))
    if loader.text_repair_note:
        print(f"\nText layer repaired: {loader.text_repair_note}")
    print("\nChapter map (PDF pages · words):")
    for num, c in cmap.items():
        print(f"  Ch{num}: pages {c['first_page']:>3}-{c['last_page']:<3} "
              f"({c['pages']:>2} pp) · {c['words']:>6,} words")
    for note in notes:
        print(f"  note: {note}")
    if problems:
        print("!" * 70)
        print("!! CHAPTER SPLIT LOOKS WRONG -- checks will read the wrong pages:")
        for prob in problems:
            print(f"!!   - {prob}")
        print("!" * 70)
    return {"chapters": {str(k): v for k, v in cmap.items()},
            "problems": problems, "notes": notes,
            "text_repair": loader.text_repair_note}
