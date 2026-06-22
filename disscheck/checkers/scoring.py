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

        compliance_grades = [ch.grade for ch in chapters if ch.grade > 0]
        avg_compliance = (sum(compliance_grades) / len(compliance_grades)) if compliance_grades else 0.0

        quality_grades = [v.get("grade", 0) for v in quality_scores.values() if v.get("grade")]
        avg_quality = (sum(quality_grades) / len(quality_grades)) if quality_grades else 0.0

        wc = self.config.weight_compliance
        wq = self.config.weight_quality + self.config.weight_committee
        if avg_compliance > 0 and avg_quality > 0:
            overall = avg_compliance * wc + avg_quality * wq
        elif avg_compliance > 0:
            overall = avg_compliance
        elif avg_quality > 0:
            overall = avg_quality
        else:
            overall = 0.0

        total = len(self.check_results)
        passed = sum(1 for r in self.check_results if r.status == Status.PASS)
        compliance_rate = passed / total if total > 0 else 0.0

        verdict = self._generate_verdict(chapters, quality_items, overall)

        return EvaluationResult(
            chapters=chapters,
            quality_scores=quality_scores,
            overall_grade=round(overall, 1),
            overall_compliance_rate=round(compliance_rate, 3),
            verdict=verdict,
        )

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
            total = len(results)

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

    def _generate_verdict(self, chapters, quality_items, overall_grade) -> Verdict:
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
        total = len(self.check_results)
        if pass_count > 0:
            strengths.append(f"{pass_count}/{total} checks passed")

        critical_fails = sum(1 for a in actions if a.severity == "critical")
        major_fails = sum(1 for a in actions if a.severity == "major")

        if overall_grade >= 80 and critical_fails == 0:
            status = "PASS"
            summary = "Paper meets requirements. Minor improvements may be beneficial."
        elif overall_grade >= 60 and critical_fails == 0:
            status = "REVISE"
            minor = len(actions) - major_fails - critical_fails
            summary = f"Paper needs revisions. {major_fails} major and {minor} minor issues identified."
        else:
            status = "FAIL"
            summary = (f"Paper has significant gaps. {critical_fails} critical and "
                       f"{major_fails} major issues require attention.")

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
