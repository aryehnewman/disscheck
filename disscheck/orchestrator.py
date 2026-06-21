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

import time
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Tuple

from .config import Config
from .checkers.base import CheckResult
from .checkers.handbook_parser import HandbookParser, HandbookRequirements
from .checkers.dynamic_checker import DynamicChapterChecker
from .checkers.quality import GeneralQualityChecker
from .checkers.scoring import Scorer, EvaluationResult

DEFAULTS_PATH = Path(__file__).parent / "defaults" / "generic_dissertation.requirements.json"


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
        if not handbook_path:
            print("No handbook provided -- using the bundled generic doctoral rubric.")
            return self.load_default_requirements()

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
        chapters_to_check = chapters or [c.number for c in requirements.chapters]
        check_results: List[CheckResult] = []

        # 1) Handbook / rubric compliance, chapter by chapter.
        for chapter_spec in requirements.chapters:
            if chapter_spec.number not in chapters_to_check:
                continue
            checker = DynamicChapterChecker(
                pdf_path=str(draft),
                chapter_spec=chapter_spec,
                handbook_requirements=requirements,
                config=self.config,
                api_key=self.api_key,
            )
            check_results.extend(checker.run_all_checks())

        # 2) General quality + committee review.
        if self.config.enable_quality:
            chapter_titles = {c.number: c.title for c in requirements.chapters}
            quality_checker = GeneralQualityChecker(
                str(draft), config=self.config,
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
        return result, check_results

    def run(self, draft_path: str, handbook_path: Optional[str] = None,
            chapters: Optional[List[int]] = None, no_cache: bool = False
            ) -> Tuple[EvaluationResult, List[CheckResult], HandbookRequirements]:
        """Full pipeline: resolve requirements, evaluate, return everything."""
        requirements = self.load_requirements(handbook_path, no_cache=no_cache)
        result, check_results = self.evaluate(draft_path, requirements, chapters=chapters)
        if handbook_path:
            result.handbook_path = str(handbook_path)
        return result, check_results, requirements
