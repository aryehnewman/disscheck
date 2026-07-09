"""
Scoring system.

Aggregates individual ``CheckResult``s into section/chapter scores, an overall
grade, and an actionable ``Verdict`` with prioritized actions. Grade weights
come from ``Config`` so they can be tuned without editing this module.
"""

from __future__ import annotations

import re
import json
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional
from pathlib import Path

from .base import Status, CheckResult
from ..config import Config


# ---------------------------------------------------------------------------
# Score buckets
# ---------------------------------------------------------------------------
# Every check rolls up into exactly one of three independent buckets, each
# graded and passed/failed on its own (no single blanket verdict):
#   compliance : handbook per-subsection requirement checks
#   quality    : the general-writing dimensions below
#   deep       : the committee review + defense-readiness dimensions (the
#                "is this real scholarship / deep feedback" layer)
BUCKETS = ("compliance", "quality", "deep")

# Dimension label (tail of a "Quality"-category rule) that belongs to `quality`.
# Anything Quality-category that isn't one of these is `deep`.
_QUALITY_LABELS = {
    "Grammar", "Missing Citations", "Clarity", "Dissertation Quality",
    "Contradictions", "Style / Formatting", "Paragraph Structure",
}


def bucket_of(result: CheckResult) -> str:
    """Which of compliance / quality / deep a check belongs to."""
    if result.category != "Quality":
        return "compliance"
    label = result.rule.rsplit(":", 1)[-1].strip()
    return "quality" if label in _QUALITY_LABELS else "deep"


# Per-dimension weights inside a bucket's average. Not every deep question is
# equally diagnostic of a sound dissertation: whether the statistics are
# appropriate, whether the results can be attributed to what the author claims,
# and whether the research questions were actually answered say far more than
# how polished the scholarly voice is (writing already has its own bucket).
# Tiers: 3.0 = core soundness · 2.0 = important · 1.0 = standard (default).
# Compliance checks and quality dimensions stay at 1.0 (equal) by default.
DEFAULT_DIMENSION_WEIGHTS = {
    # -- core soundness (x3) --
    "Statistical Soundness":        3.0,
    "Internal Validity":            3.0,
    "Research Questions Answered":  3.0,
    "Claims Supported by Evidence": 3.0,
    "Methodological Soundness":     3.0,
    # -- important (x2) --
    "Sample Adequacy":              2.0,
    "Construct Validity":           2.0,
    "Generalizability":             2.0,
    "Contribution Fills Gap":       2.0,
    "Intellectual Rigor":           2.0,
    "Coherence (Golden Thread)":    2.0,
    # -- quality bucket: substance over mechanics (x2) --
    # Uncited claims and internal contradictions are scholarship errors;
    # grammar/style/paragraphing are mechanics and stay at x1.
    "Missing Citations":            2.0,
    "Contradictions":               2.0,
    # everything else (novelty, research gap, significance, limitations,
    # command of literature, technical sophistication, originality,
    # scholarly writing, remaining quality dimensions, all compliance
    # checks): 1.0
}


def dimension_weight(result: CheckResult, weights: Optional[Dict[str, float]] = None) -> float:
    """The weight of one check inside its bucket's weighted average."""
    table = DEFAULT_DIMENSION_WEIGHTS if weights is None else weights
    label = result.rule.rsplit(":", 1)[-1].strip()
    return table.get(label, 1.0)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class PriorityAction:
    priority: int
    severity: str           # "critical", "major", "minor"
    chapter: str
    section: str
    action: str
    reason: str


@dataclass
class Verdict:
    status: str             # "PASS", "REVISE", "FAIL"
    summary: str
    priority_actions: List[PriorityAction] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)


@dataclass
class SectionScore:
    chapter_number: int
    chapter_title: str
    section_key: str
    section_name: str
    total_checks: int
    passed: int
    warned: int
    failed: int
    grade: float
    check_results: List[Dict] = field(default_factory=list)


@dataclass
class ChapterScore:
    number: int
    title: str
    sections: List[SectionScore] = field(default_factory=list)
    grade: float = 0.0
    compliance_rate: float = 0.0


@dataclass
class EvaluationResult:
    """Complete evaluation result for one paper against one requirements set."""
    paper_path: str = ""
    handbook_path: str = ""
    requirements_source: str = ""      # "handbook" | "generic_defaults" | "merged"
    university_name: str = ""
    program_name: str = ""
    model_used: str = ""
    timestamp: str = ""
    duration_seconds: float = 0.0
    chapters: List[ChapterScore] = field(default_factory=list)
    quality_scores: Dict[str, Dict] = field(default_factory=dict)
    # Per-bucket {grade, status ("PASS"/"FAIL"/"N/A"), n_checks} for
    # compliance / quality / deep. The overall grade is their equal-weighted mean.
    buckets: Dict[str, Dict] = field(default_factory=dict)
    overall_grade: float = 0.0
    overall_compliance_rate: float = 0.0
    verdict: Optional[Verdict] = None

    def to_json(self) -> dict:
        return asdict(self)

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "EvaluationResult":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("verdict") and isinstance(data["verdict"], dict):
            actions = [PriorityAction(**a) if isinstance(a, dict) else a
                       for a in data["verdict"].get("priority_actions", [])]
            data["verdict"]["priority_actions"] = actions
            data["verdict"] = Verdict(**data["verdict"])
        chapters = []
        for ch in data.get("chapters", []):
            sections = [SectionScore(**s) if isinstance(s, dict) else s
                        for s in ch.get("sections", [])]
            ch["sections"] = sections
            chapters.append(ChapterScore(**ch))
        data["chapters"] = chapters
        return cls(**data)


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------

class Scorer:
    """Aggregates check results into scores and a verdict."""

    def __init__(self, check_results: List[CheckResult],
                 quality_results: Optional[Dict] = None,
                 config: Optional[Config] = None):
        self.check_results = check_results
        self.quality_results = quality_results or {}
        self.config = config or Config()

    def compute(self) -> EvaluationResult:
        chapter_map: Dict[str, List[CheckResult]] = {}
        quality_items: List[CheckResult] = []

        for r in self.check_results:
            if r.category == "Quality":
                quality_items.append(r)
            else:
                chapter_map.setdefault(r.category, []).append(r)

        chapters = self._build_chapter_scores(chapter_map)
        quality_scores = self._build_quality_scores(quality_items)
        buckets = self._build_buckets()

        # Overall grade = equal-weighted mean of the buckets that actually ran.
        present = [buckets[b]["grade"] for b in BUCKETS if buckets[b]["grade"] is not None]
        overall = round(sum(present) / len(present), 1) if present else 0.0

        # N/A checks (wholly-inapplicable requirements) are not scored: they
        # already carry no grade (so they don't affect bucket averages) and are
        # excluded from the pass-rate denominator here.
        scored = [r for r in self.check_results if r.status != Status.NA]
        total = len(scored)
        passed = sum(1 for r in scored if r.status == Status.PASS)
        compliance_rate = passed / total if total > 0 else 0.0

        verdict = self._generate_verdict(buckets, overall)

        return EvaluationResult(
            chapters=chapters,
            quality_scores=quality_scores,
            buckets=buckets,
            overall_grade=overall,
            overall_compliance_rate=round(compliance_rate, 3),
            verdict=verdict,
        )

    def _build_buckets(self) -> Dict[str, Dict]:
        """Weighted mean grade + pass/fail for each bucket.

        Dimensions are weighted within their bucket (see
        DEFAULT_DIMENSION_WEIGHTS): the deep questions most diagnostic of a
        sound dissertation count for more than peripheral ones, so a paper
        cannot offset a failed statistical core with polished prose.
        """
        threshold = self.config.pass_threshold
        weights_table = getattr(self.config, "dimension_weights", None)
        grouped: Dict[str, List[tuple]] = {b: [] for b in BUCKETS}
        for r in self.check_results:
            grade = r.details.get("grade") if r.details else None
            if grade is None:            # e.g. an "LLM evaluation failed" WARN
                continue
            grouped[bucket_of(r)].append((grade, dimension_weight(r, weights_table)))

        buckets: Dict[str, Dict] = {}
        for b in BUCKETS:
            pairs = grouped[b]
            total_w = sum(w for _, w in pairs)
            if pairs and total_w > 0:
                g = round(sum(g * w for g, w in pairs) / total_w, 1)
                buckets[b] = {"grade": g,
                              "status": "PASS" if g >= threshold else "FAIL",
                              "n_checks": len(pairs)}
            else:
                buckets[b] = {"grade": None, "status": "N/A", "n_checks": 0}
        return buckets

    def _build_chapter_scores(self, chapter_map: Dict[str, List[CheckResult]]) -> List[ChapterScore]:
        chapters = []
        for category, results in sorted(chapter_map.items()):
            ch_num = 0
            m = re.search(r"Chapter\s*(\d+)", category)
            if m:
                ch_num = int(m.group(1))

            passed = sum(1 for r in results if r.status == Status.PASS)
            warned = sum(1 for r in results if r.status == Status.WARNING)
            failed = sum(1 for r in results if r.status == Status.FAIL)
            # N/A requirements (wholly inapplicable to this study) are excluded
            # from the denominator so they neither help nor hurt the chapter rate.
            total = passed + warned + failed

            if total > 0:
                grade = ((passed * 90) + (warned * 65) + (failed * 30)) / total
                compliance_rate = passed / total
            else:
                grade, compliance_rate = 0.0, 0.0

            grades_from_details = [r.details["grade"] for r in results
                                   if r.details and "grade" in r.details]
            if grades_from_details:
                grade = sum(grades_from_details) / len(grades_from_details)

            chapters.append(ChapterScore(
                number=ch_num, title=category,
                grade=round(grade, 1), compliance_rate=round(compliance_rate, 3),
            ))
        return chapters

    def _build_quality_scores(self, quality_items: List[CheckResult]) -> Dict[str, Dict]:
        scores = {}
        for r in quality_items:
            parts = r.rule.split(":")
            category = (parts[-1] if len(parts) >= 2 else r.rule).strip().lower().replace(" ", "_")
            grade = r.details.get("grade", 0) if r.details else 0
            scores[category] = {"status": r.status.value, "grade": grade, "message": r.message}
        return scores

    def _generate_verdict(self, buckets: Dict[str, Dict], overall_grade: float) -> Verdict:
        actions = []
        priority_counter = 0
        for r in self.check_results:
            if r.status not in (Status.FAIL, Status.WARNING):
                continue
            priority_counter += 1
            action_text = ""
            if r.details and r.details.get("action"):
                action_text = r.details["action"]
            elif r.message:
                action_text = r.message
            if r.status == Status.FAIL:
                grade = r.details.get("grade", 100) if r.details else 100
                severity = "critical" if grade < 50 else "major"
            else:
                severity = "minor"
            actions.append(PriorityAction(
                priority=priority_counter, severity=severity,
                chapter=r.category, section=r.rule,
                action=action_text, reason=r.message,
            ))

        severity_order = {"critical": 0, "major": 1, "minor": 2}
        actions.sort(key=lambda a: severity_order.get(a.severity, 3))
        for i, a in enumerate(actions):
            a.priority = i + 1

        strengths = []
        pass_count = sum(1 for r in self.check_results if r.status == Status.PASS)
        total = sum(1 for r in self.check_results if r.status != Status.NA)
        if pass_count > 0:
            strengths.append(f"{pass_count}/{total} checks passed")

        # Overall verdict = straight threshold on the equal-weighted aggregate.
        # No critical-fail override; each bucket already stands on its own.
        threshold = self.config.pass_threshold
        status = "PASS" if overall_grade >= threshold else "FAIL"
        detail = ", ".join(f"{b} {buckets[b]['grade']:.0f}"
                           for b in BUCKETS if buckets[b]["grade"] is not None)
        failing = [b for b in BUCKETS if buckets[b]["status"] == "FAIL"]
        if status == "PASS":
            summary = (f"Passes at {threshold} — overall {overall_grade:.0f}/100 ({detail})."
                       + (f" Weakest: {', '.join(failing)}." if failing else ""))
        else:
            summary = (f"Below the {threshold} pass line — overall {overall_grade:.0f}/100 "
                       f"({detail}). Failing: {', '.join(failing) or 'none'}.")

        return Verdict(status=status, summary=summary,
                       priority_actions=actions, strengths=strengths)

    # ------------------------------------------------------------------

    def print_report(self):
        result = self.compute()
        print_evaluation(result)
        return result


def print_evaluation(result: EvaluationResult):
    """Print a human-readable report for an already-computed EvaluationResult."""
    print("\n" + "=" * 70)
    print("EVALUATION REPORT")
    print("=" * 70)
    if result.university_name:
        print(f"University: {result.university_name}")
    if result.program_name:
        print(f"Program: {result.program_name}")
    if result.requirements_source:
        print(f"Requirements: {result.requirements_source}")
    if result.model_used:
        print(f"Model: {result.model_used}")

    if result.chapters:
        print(f"\n{'-' * 70}\nCHAPTER SCORES\n{'-' * 70}")
        for ch in result.chapters:
            icon = "✅" if ch.grade >= 80 else ("⚠️" if ch.grade >= 60 else "❌")
            print(f"  {icon} {ch.title}: {ch.grade:.1f}/100 ({ch.compliance_rate:.0%} compliance)")

    if result.quality_scores:
        print(f"\n{'-' * 70}\nQUALITY SCORES\n{'-' * 70}")
        _qi = {"PASS": "✅", "WARNING": "⚠️", "WARN": "⚠️", "FAIL": "❌"}
        for category, data in result.quality_scores.items():
            st = data.get("status", "UNKNOWN")
            print(f"  {_qi.get(st, '•')} {category}: {data.get('grade', 0)}/100")

    if result.buckets:
        print(f"\n{'-' * 70}\nBUCKET SCORES (each pass/fail on its own)\n{'-' * 70}")
        _bi = {"PASS": "✅", "FAIL": "❌", "N/A": "➖"}
        for b in BUCKETS:
            data = result.buckets.get(b, {})
            g = data.get("grade")
            g_str = f"{g:.1f}/100" if g is not None else "n/a"
            print(f"  {_bi.get(data.get('status'), '•')} {b.capitalize():11}"
                  f" {g_str:>10}  ({data.get('status')})")

    print(f"\n{'=' * 70}")
    print(f"  OVERALL GRADE: {result.overall_grade:.1f}/100")
    print(f"  Compliance Rate: {result.overall_compliance_rate:.0%}")

    if result.verdict:
        v = result.verdict
        _vi = {"PASS": "🎉", "REVISE": "⚠️", "FAIL": "❌"}
        print(f"\n  {_vi.get(v.status, '•')} VERDICT: {v.status}")
        print(f"  {v.summary}")
        if v.priority_actions:
            print(f"\n{'-' * 70}\nPRIORITY ACTIONS\n{'-' * 70}")
            _si = {"critical": "🔴", "major": "🟠", "minor": "🔵"}
            for a in v.priority_actions[:10]:
                print(f"  {_si.get(a.severity, '•')} [{a.severity.upper()}] {a.section}")
                if a.action:
                    print(f"     → {a.action}")
        if v.strengths:
            print(f"\n  Strengths: {', '.join(v.strengths)}")
    print("\n" + "=" * 70)
