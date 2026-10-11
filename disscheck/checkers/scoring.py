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
    "Terminological Precision",
}


def bucket_of(result: CheckResult) -> str:
    """Which of compliance / quality / deep a check belongs to."""
    if result.category != "Quality":
        return "compliance"
    label = result.rule.rsplit(":", 1)[-1].strip()
    return "quality" if label in _QUALITY_LABELS else "deep"


# ---------------------------------------------------------------------------
# Construct classes (Aggregation B)
# ---------------------------------------------------------------------------
# Under scheme B every deep check belongs to one of three construct axes, each
# aggregated by what it measures:
#   soundness    : is the study actually valid? A single fatal flaw sinks a
#                  study, so this is a FLOOR metric -- the mean of the worst 5.
#   significance : does the contribution matter? A dissertation needs one real
#                  contribution, not nine, so this is a PEAK metric -- the mean
#                  of the top 3.
#   craft        : scholarly execution; a plain mean is fine.
CONSTRUCT_CLASSES = ("soundness", "significance", "craft")

_SOUNDNESS_LABELS = {
    "Methodological Soundness", "Internal Validity", "Construct Validity",
    "Statistical Soundness", "Claims Supported by Evidence",
    "Research Questions Answered", "Sample Adequacy",
    "Coherence (Golden Thread)", "Limitations & Validity",
    "Feasibility & Reproducibility",
    # It must be unambiguous WHAT is being studied, and the study must belong
    # to the candidate's field. Both are floor-type failures: no amount of
    # polish rescues a dissertation whose object is unclear or off-field.
    "Object of Study", "Field Alignment",
    # A finding whose most plausible rival explanation was never confronted is
    # not yet a finding -- a floor-type failure, so it feeds the worst-N mean.
    "Rival Explanations",
}
_SIGNIFICANCE_LABELS = {
    "Novelty vs Prior Work", "Contribution Significance", "Research Gap",
    "Contribution Fills Gap", "Originality & Contribution",
    # "Asking the right questions": was this problem a field priority worth the
    # effort (prioritization), does anyone act on the answer (utility), does
    # the answer outlive its artifacts (durability), and can successors build
    # on it (buildability)? All peak-type: one genuinely important, usable,
    # lasting contribution is what a dissertation needs.
    "Problem Prioritization", "Practical Utility", "Durability",
    "Buildability",
}
_CRAFT_LABELS = {
    "Scholarly Writing", "Command of Literature", "Technical Sophistication",
    "Intellectual Rigor", "Generalizability",
    # Padding -- content that does not bear on the research questions -- is an
    # execution flaw, not a validity flaw: it dilutes but does not invalidate.
    "Focus & Relevance",
    # Reporting THAT results occurred without interrogating WHY is shallow
    # execution -- it weakens the work without invalidating the findings.
    "Analytical Depth",
}

# How many checks each floor/peak aggregate draws on. Defaults; the floor size
# and the gates are Config fields (soundness_worst_n / soundness_gates) so the
# ground-truth refit can fit them instead of inheriting hand-picked values.
SOUNDNESS_WORST_N = 5
SIGNIFICANCE_TOP_N = 3

# Opt-in gates on the worst single soundness check: a paper whose validity
# floor is this low cannot composite above the cap. OFF by default (Config
# ships soundness_gates=()) -- on the pilot corpus a single-check cap proved
# too aggressive: it quantized the corpus into tiers, tied papers the raw
# grades separate, and inherited single-run jitter. Kept for the ground-truth
# refit to re-enable with fitted values if the anchors support it.
# (worst soundness grade <= threshold) -> composite cap.
SOUNDNESS_GATES = ((30, 40), (45, 55), (60, 70))


def construct_class_of(result: CheckResult) -> Optional[str]:
    """Which construct axis a deep check feeds (None for non-deep checks).

    An unrecognized deep label falls into craft (the plain mean) -- the least
    distorting default for a dimension nobody classified.
    """
    if bucket_of(result) != "deep":
        return None
    label = result.rule.rsplit(":", 1)[-1].strip()
    if label in _SOUNDNESS_LABELS:
        return "soundness"
    if label in _SIGNIFICANCE_LABELS:
        return "significance"
    return "craft"


def soundness_cap(min_grade: Optional[float],
                  gates: Optional[tuple] = None) -> Optional[float]:
    """The composite cap implied by the worst single soundness check."""
    if min_grade is None:
        return None
    for threshold, cap in (SOUNDNESS_GATES if gates is None else gates):
        if min_grade <= threshold:
            return float(cap)
    return None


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
    status: str             # "PASS", "WARN", "FAIL" (scheme B) / "PASS", "REVISE", "FAIL" (A)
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
    # compliance / quality / deep. Under Aggregation A the overall grade is
    # their equal-weighted mean; under B they are descriptive only.
    buckets: Dict[str, Dict] = field(default_factory=dict)
    # Aggregation B: per-axis {grade, status, n_checks, basis} for
    # soundness / significance / craft. Checks with no grade (N/A or failed
    # LLM calls) are excluded from every axis denominator.
    axes: Dict[str, Dict] = field(default_factory=dict)
    aggregation: str = ""                     # "A" or "B" (scheme that scored this)
    soundness_min: Optional[float] = None     # worst single soundness check
    composite_cap: Optional[float] = None     # cap applied by the soundness gates
    # The composite BEFORE the gate cap. The gates quantize the corpus into
    # tiers (a fitted, overfit-prone choice); the ungated value preserves the
    # within-tier ordering for rank-based analyses and the anchor refit.
    composite_uncapped: Optional[float] = None
    # THE result under scheme B: three independent scores -- compliance,
    # quality, deep -- each {grade, status (FAIL/WARN/PASS band), n_checks}.
    # There is deliberately NO single roll-up score: a paper passes or fails
    # each bucket on its own. deep's grade is the axis composite
    # (soundness/significance/craft); compliance and quality are their
    # buckets' weighted means.
    scores: Dict[str, Dict] = field(default_factory=dict)
    # Compliance reported on its own: it measures handbook conformity, not
    # quality, so it stays out of the composite scalar.
    submission_readiness: Optional[float] = None
    # "template-polished, substance-weak" when compliance - deep >= 15.
    divergence_flag: str = ""
    overall_grade: float = 0.0
    overall_compliance_rate: float = 0.0
    verdict: Optional[Verdict] = None
    # Provenance + accounting for the run that produced this result: exact
    # model id, effort / thinking settings, git commit, SDK versions, and the
    # call tally (tokens, cost, errors, refusals, lost review passes).
    # run_info["calls"]["complete"] is False when any review pass was lost.
    run_info: Dict = field(default_factory=dict)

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

        scheme = str(getattr(self.config, "aggregation", "B") or "B").upper()

        # N/A checks (wholly-inapplicable requirements) are not scored: they
        # carry no grade, so they are excluded from every denominator -- bucket
        # averages, axis aggregates, and the pass rate here.
        scored = [r for r in self.check_results if r.status != Status.NA]
        total = len(scored)
        passed = sum(1 for r in scored if r.status == Status.PASS)
        compliance_rate = passed / total if total > 0 else 0.0

        axes: Dict[str, Dict] = {}
        scores: Dict[str, Dict] = {}
        soundness_min = cap = uncapped = None
        readiness = divergence = None

        if scheme == "A":
            # Baseline: equal-weighted mean of the buckets that actually ran.
            present = [buckets[b]["grade"] for b in BUCKETS if buckets[b]["grade"] is not None]
            overall = round(sum(present) / len(present), 1) if present else 0.0
            verdict = self._generate_verdict_a(buckets, overall)
        else:
            axes, soundness_min = self._build_axes()
            deep_score, cap, uncapped = self._composite(axes, buckets, soundness_min)
            # Default deep grade: the plain mean of the whole-document review
            # checks alone. The per-chapter committee dims and the floor/peak
            # axis machinery consistently WORSENED agreement with the human
            # anchor grades; the whole-doc mean ranked every anchor pair
            # correctly. Axes stay reported as diagnostic structure.
            deep_n = None
            if getattr(self.config, "deep_aggregation", "wholedoc_mean") == "wholedoc_mean":
                wd = self._wholedoc_grades()
                if wd:
                    deep_score = round(sum(wd) / len(wd), 1)
                    deep_n = len(wd)
                    # Opt-in soundness gates cap this grade the same way they
                    # cap the axis composite.
                    if cap is not None and deep_score > cap:
                        deep_score = round(float(cap), 1)
            scores = self._build_scores(buckets, deep_score, deep_n)
            readiness = buckets["compliance"]["grade"]
            divergence = self._divergence(buckets)
            # overall_grade is kept ONLY as a legacy scalar (= the deep score);
            # the reported result is the three scores.
            overall = deep_score
            verdict = self._generate_verdict_b(scores, axes, cap, soundness_min,
                                               divergence)

        return EvaluationResult(
            chapters=chapters,
            quality_scores=quality_scores,
            buckets=buckets,
            axes=axes,
            aggregation=scheme,
            soundness_min=soundness_min,
            composite_cap=cap,
            composite_uncapped=uncapped,
            scores=scores,
            submission_readiness=readiness,
            divergence_flag=divergence or "",
            overall_grade=overall,
            overall_compliance_rate=round(compliance_rate, 3),
            verdict=verdict,
        )

    # --- Aggregation B -------------------------------------------------

    # Rule prefixes of the whole-document review passes; these checks (and
    # only these) feed the default "wholedoc_mean" deep grade.
    _WHOLEDOC_PREFIXES = ("Defense Readiness:", "Research Rigor:")

    def _wholedoc_grades(self) -> List[float]:
        grades = []
        for r in self.check_results:
            if not r.rule.startswith(self._WHOLEDOC_PREFIXES):
                continue
            g = r.details.get("grade") if r.details else None
            if g is not None:
                grades.append(float(g))
        return grades

    def _band_status(self, grade: Optional[float]) -> str:
        """Non-overlapping verdict bands: FAIL <warn / WARN [warn,pass) / PASS >=pass."""
        if grade is None:
            return "N/A"
        if grade >= self.config.pass_threshold:
            return "PASS"
        return "WARN" if grade >= self.config.warn_threshold else "FAIL"

    def _build_axes(self):
        """Per-construct-axis aggregate grades over the graded deep checks."""
        grouped: Dict[str, List[float]] = {c: [] for c in CONSTRUCT_CLASSES}
        for r in self.check_results:
            cls = construct_class_of(r)
            if cls is None:
                continue
            grade = r.details.get("grade") if r.details else None
            if grade is None:                # N/A or failed LLM call: no grade,
                continue                     # excluded from the denominator
            grouped[cls].append(float(grade))

        worst_n = getattr(self.config, "soundness_worst_n", SOUNDNESS_WORST_N)

        def agg(cls: str, grades: List[float]) -> Optional[float]:
            if not grades:
                return None
            if cls == "soundness":           # floor: mean of the worst N
                use = sorted(grades)[:worst_n]
            elif cls == "significance":      # peak: mean of the top N
                use = sorted(grades, reverse=True)[:SIGNIFICANCE_TOP_N]
            else:                            # craft: plain mean
                use = grades
            return round(sum(use) / len(use), 1)

        basis = {"soundness": f"mean of worst {worst_n}",
                 "significance": f"mean of top {SIGNIFICANCE_TOP_N}",
                 "craft": "mean"}
        axes = {}
        for cls in CONSTRUCT_CLASSES:
            g = agg(cls, grouped[cls])
            axes[cls] = {"grade": g, "status": self._band_status(g),
                         "n_checks": len(grouped[cls]), "basis": basis[cls]}
        soundness_min = min(grouped["soundness"]) if grouped["soundness"] else None
        return axes, soundness_min

    def _composite(self, axes: Dict[str, Dict], buckets: Dict[str, Dict],
                   soundness_min: Optional[float]):
        """Weighted axis composite, capped by the soundness gates.

        Weights renormalize over the axes that actually have graded checks. If
        no deep checks ran at all, fall back to the bucket mean so a
        compliance-only run still gets a defensible number.
        """
        weights = {"soundness": self.config.weight_soundness,
                   "significance": self.config.weight_significance,
                   "craft": self.config.weight_craft}
        present = [(axes[c]["grade"], weights[c]) for c in CONSTRUCT_CLASSES
                   if axes[c]["grade"] is not None]
        if present:
            composite = sum(g * w for g, w in present) / sum(w for _, w in present)
        else:
            bucket_grades = [buckets[b]["grade"] for b in BUCKETS
                             if buckets[b]["grade"] is not None]
            composite = sum(bucket_grades) / len(bucket_grades) if bucket_grades else 0.0
        uncapped = round(composite, 1)
        cap = soundness_cap(soundness_min,
                            getattr(self.config, "soundness_gates", None))
        if cap is not None and composite > cap:
            return round(cap, 1), cap, uncapped
        return uncapped, cap, uncapped

    def _divergence(self, buckets: Dict[str, Dict]) -> Optional[str]:
        """Flag the template-polished profile: high handbook conformity over weak substance."""
        comp = buckets["compliance"]["grade"]
        deep = buckets["deep"]["grade"]
        if comp is not None and deep is not None and comp - deep >= 15:
            return "template-polished, substance-weak"
        return None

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
            # None (not 0) for grade-less checks -- an N/A dimension must not
            # read as the worst possible score downstream.
            grade = r.details.get("grade") if r.details else None
            scores[category] = {"status": r.status.value, "grade": grade, "message": r.message}
        return scores

    def _priority_actions(self) -> List[PriorityAction]:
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
        return actions

    def _strengths(self) -> List[str]:
        strengths = []
        pass_count = sum(1 for r in self.check_results if r.status == Status.PASS)
        total = sum(1 for r in self.check_results if r.status != Status.NA)
        if pass_count > 0:
            strengths.append(f"{pass_count}/{total} checks passed")
        return strengths

    def _generate_verdict_a(self, buckets: Dict[str, Dict], overall_grade: float) -> Verdict:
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
                       priority_actions=self._priority_actions(),
                       strengths=self._strengths())

    def _build_scores(self, buckets: Dict[str, Dict],
                      deep_score: Optional[float],
                      deep_n: Optional[int] = None) -> Dict[str, Dict]:
        """The three reported scores: compliance / quality / deep, each banded
        on its own. deep's grade is the axis composite; compliance and quality
        are their buckets' weighted means. No single roll-up is computed."""
        scores: Dict[str, Dict] = {}
        for b in ("compliance", "quality"):
            g = buckets[b]["grade"]
            scores[b] = {"grade": g, "status": self._band_status(g),
                         "n_checks": buckets[b]["n_checks"]}
        # n_checks reports the denominator of the grade actually shown: the
        # whole-document check count under wholedoc_mean, else the bucket's.
        deep_n = deep_n if deep_n is not None else buckets["deep"]["n_checks"]
        scores["deep"] = {"grade": deep_score if deep_n else None,
                          "status": self._band_status(deep_score) if deep_n else "N/A",
                          "n_checks": deep_n}
        return scores

    def _generate_verdict_b(self, scores: Dict[str, Dict], axes: Dict[str, Dict],
                            cap: Optional[float], soundness_min: Optional[float],
                            divergence: Optional[str]) -> Verdict:
        # The paper gets THREE scores, each banded FAIL < warn <= WARN < pass
        # <= PASS -- no single roll-up. Verdict.status is only the machine
        # summary for exit codes and dashboards: the WORST band among the
        # scores that ran (a paper is only as done as its weakest bucket).
        order = {"FAIL": 0, "WARN": 1, "PASS": 2}
        present = [s["status"] for s in scores.values() if s["grade"] is not None]
        status = min(present, key=lambda s: order.get(s, -1)) if present else "FAIL"

        parts = []
        for name in ("compliance", "quality", "deep"):
            s = scores.get(name, {})
            if s.get("grade") is None:
                continue
            line = f"{name} {s['grade']:.1f} ({s['status']})"
            if name == "deep":
                detail = " · ".join(f"{c} {axes[c]['grade']:.0f}"
                                    for c in CONSTRUCT_CLASSES
                                    if axes.get(c, {}).get("grade") is not None)
                if detail:
                    line += f" [{detail}]"
                if cap is not None:
                    line += (f" — capped at {cap:.0f} by the soundness gate "
                             f"(worst soundness check {soundness_min:.0f})")
            parts.append(line)
        summary = "Scores — " + " · ".join(parts) if parts else "No graded checks."
        if divergence:
            summary += f". Flag: {divergence}"
        summary += "."

        return Verdict(status=status, summary=summary,
                       priority_actions=self._priority_actions(),
                       strengths=self._strengths())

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
            g = data.get("grade")
            print(f"  {_qi.get(st, '•')} {category}: "
                  f"{'n/a' if g is None else f'{g}/100'}")

    if result.buckets:
        print(f"\n{'-' * 70}\nBUCKET SCORES (each pass/fail on its own)\n{'-' * 70}")
        _bi = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌", "N/A": "➖"}
        for b in BUCKETS:
            data = result.buckets.get(b, {})
            g = data.get("grade")
            g_str = f"{g:.1f}/100" if g is not None else "n/a"
            print(f"  {_bi.get(data.get('status'), '•')} {b.capitalize():11}"
                  f" {g_str:>10}  ({data.get('status')})")

    if result.scores:
        print(f"\n{'-' * 70}\nPAPER SCORES (three independent scores — no single roll-up)\n{'-' * 70}")
        _si = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌", "N/A": "➖"}
        _label = {"compliance": "Compliance", "quality": "Quality",
                  "deep": "Deep feedback"}
        for name in ("compliance", "quality", "deep"):
            s = result.scores.get(name, {})
            g = s.get("grade")
            g_str = f"{g:.1f}/100" if g is not None else "n/a"
            print(f"  {_si.get(s.get('status'), '•')} {_label[name]:14}"
                  f" {g_str:>10}  ({s.get('status')}, {s.get('n_checks', 0)} checks)")

    if result.axes:
        print(f"\n{'-' * 70}\nCONSTRUCT AXES (inside the deep-feedback score)\n{'-' * 70}")
        _ai = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌", "N/A": "➖"}
        for c in CONSTRUCT_CLASSES:
            data = result.axes.get(c, {})
            g = data.get("grade")
            g_str = f"{g:.1f}/100" if g is not None else "n/a"
            print(f"  {_ai.get(data.get('status'), '•')} {c.capitalize():13}"
                  f" {g_str:>10}  ({data.get('basis', '')}, {data.get('n_checks', 0)} checks)")
        if result.submission_readiness is not None:
            print(f"  📋 Submission readiness: {result.submission_readiness:.1f}% "
                  f"(handbook conformity — reported separately, not in the composite)")
        if result.composite_cap is not None:
            uncapped = (f" (uncapped {result.composite_uncapped:.1f})"
                        if result.composite_uncapped is not None else "")
            print(f"  🚧 Composite capped at {result.composite_cap:.0f} — worst "
                  f"soundness check is {result.soundness_min:.0f}/100{uncapped}")
        if result.divergence_flag:
            print(f"  🚩 {result.divergence_flag}")

    print(f"\n{'=' * 70}")
    if result.scores:
        triplet = " · ".join(
            f"{n} {result.scores[n]['grade']:.1f}" for n in ("compliance", "quality", "deep")
            if result.scores.get(n, {}).get("grade") is not None)
        print(f"  SCORES: {triplet}")
    else:
        print(f"  OVERALL GRADE: {result.overall_grade:.1f}/100")
    print(f"  Compliance Rate: {result.overall_compliance_rate:.0%}")

    if result.verdict:
        v = result.verdict
        _vi = {"PASS": "🎉", "WARN": "⚠️", "REVISE": "⚠️", "FAIL": "❌"}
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
