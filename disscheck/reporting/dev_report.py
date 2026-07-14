"""
Dev debug artifacts.

After every evaluation the CLI drops two files in ``dev/`` (gitignored) that
always reflect the most recent run, so you can eyeball that the checks are
actually firing and discriminating:

  - ``dev/scorecard.csv`` : one compact row per thing checked -- overall, each
    chapter, each chapter subsection, and each quality/committee dimension --
    with its score, PASS/WARN/FAIL status and an is_* boolean flag.
  - ``dev/report.md``     : a readable narrative of the same run (verdict,
    per-run pass/warn/fail counts, dimension notes, and EVERY requirement --
    pass and fail -- grouped by chapter -> subsection with its reason and fix).

Both are built from the in-memory ``EvaluationResult`` + ``CheckResult`` list,
so unlike the rating sheet they include PASS items. Listing the passes matters:
it's what lets you audit recall (did the tool wave through something it should
have flagged?), not just the precision of the items it did flag.
"""

from __future__ import annotations

import re
import csv
from pathlib import Path
from typing import List, Dict, Optional

from ..checkers.base import CheckResult, Status
from ..checkers.scoring import EvaluationResult

DEV_DIR = "dev"

# Committee/quality dimension label -> (group, is_* flag). Labels are exactly
# what quality.py emits as the tail of each rule ("Chapter 1: Intro: Grammar").
_DIMENSIONS = {
    "Grammar":                    ("quality",   "is_grammatical"),
    "Missing Citations":          ("quality",   "is_accurate"),
    "Clarity":                    ("quality",   "is_clear"),
    "Dissertation Quality":       ("quality",   "is_doctoral"),
    "Contradictions":             ("quality",   "is_consistent"),
    "Style / Formatting":         ("quality",   "is_apa_compliant"),
    "Paragraph Structure":        ("quality",   "is_structured"),
    "Terminological Precision":   ("quality",   "is_precise"),
    "Originality & Contribution": ("committee", "is_original"),
    "Methodological Soundness":   ("committee", "is_sound"),
    "Command of Literature":      ("committee", "is_grounded"),
    "Intellectual Rigor":         ("committee", "is_rigorous"),
    "Scholarly Writing":          ("committee", "is_polished"),
    "Technical Sophistication":   ("committee", "is_deep"),
    # Whole-document defense-readiness review.
    "Research Gap":                 ("defense", "is_gap_clear"),
    "Contribution Fills Gap":       ("defense", "is_gap_filled"),
    "Contribution Significance":    ("defense", "is_significant"),
    "Coherence (Golden Thread)":    ("defense", "is_coherent"),
    "Claims Supported by Evidence": ("defense", "is_evidence_based"),
    "Limitations & Validity":       ("defense", "is_limitations_addressed"),
    "Object of Study":              ("defense", "is_object_clear"),
    "Focus & Relevance":            ("defense", "is_focused"),
    "Field Alignment":              ("defense", "is_in_field"),
    # Whole-document research-rigor review.
    "Statistical Soundness":        ("rigor", "is_statistically_sound"),
    "Sample Adequacy":              ("rigor", "is_sample_adequate"),
    "Internal Validity":            ("rigor", "is_internally_valid"),
    "Construct Validity":           ("rigor", "is_construct_valid"),
    "Generalizability":             ("rigor", "is_generalizable"),
    "Novelty vs Prior Work":        ("rigor", "is_novel"),
    "Research Questions Answered":  ("rigor", "is_rqs_answered"),
    "Feasibility & Reproducibility": ("rigor", "is_feasible"),
}

_ICON = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌", "N/A": "➖"}
_PREFIX = re.compile(r"^Ch(?:apter)?\s*\d+:\s*")      # strip "Ch1: " / "Chapter 1: "
_CH_NUM = re.compile(r"Chapter\s+(\d+)")

SCORECARD_COLUMNS = ["paper", "section", "chapter", "item", "flag",
                     "score", "status", "is_pass", "n_issues", "worst_check"]


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _status(r: CheckResult) -> str:
    s = r.status.value.upper()
    return "WARN" if s == "WARNING" else s


def _grade(r: CheckResult):
    if r.details and r.details.get("grade") is not None:
        return r.details.get("grade")
    return None


def _worst(statuses) -> str:
    for s in ("FAIL", "WARN", "PASS", "N/A"):
        if s in statuses:
            return s
    return ""


def _chapter_status(grade: float) -> str:
    if grade >= 80:
        return "PASS"
    return "WARN" if grade >= 60 else "FAIL"


def _slug(name: str) -> str:
    return "is_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _icon(status: str) -> str:
    return _ICON.get((status or "").upper(), "•")


def _sub_and_check(rule: str):
    rest = _PREFIX.sub("", rule, count=1)
    subsection, _, check = rest.partition(" - ")
    subsection = subsection.strip()
    return subsection, (check.strip() or subsection)


# --------------------------------------------------------------------------
# regroup the flat CheckResult list
# --------------------------------------------------------------------------

def _split(check_results: List[CheckResult]):
    """Return (compliance, dimensions).

    compliance:  {chapter_label -> {subsection -> [(check, grade, status), ...]}}
    dimensions:  {label -> {"group","flag","items":[(chapter_heading, grade, status,
                             message, action)]}}
    """
    compliance: Dict[str, Dict[str, list]] = {}
    dimensions: Dict[str, dict] = {}
    for r in check_results:
        if r.category == "Quality":
            label = r.rule.rsplit(":", 1)[-1].strip()
            group, flag = _DIMENSIONS.get(label, ("quality", _slug(label)))
            heading = r.rule.rsplit(":", 1)[0].strip()
            action = (r.details or {}).get("action", "")
            dimensions.setdefault(label, {"group": group, "flag": flag, "items": []})
            dimensions[label]["items"].append(
                (heading, _grade(r), _status(r), r.message or "", action))
        else:
            chapter = r.category or "Other"
            subsection, check = _sub_and_check(r.rule)
            (compliance.setdefault(chapter, {})
                       .setdefault(subsection, [])
                       .append((check, _grade(r), _status(r), r.message or "",
                                (r.details or {}).get("action", ""))))
    return compliance, dimensions


def _dim_order(label: str) -> int:
    for i, key in enumerate(_DIMENSIONS):
        if key == label:
            return i
    return len(_DIMENSIONS) + 1


# --------------------------------------------------------------------------
# scorecard.csv
# --------------------------------------------------------------------------

def _scorecard_rows(result: EvaluationResult, check_results: List[CheckResult]) -> list:
    paper = Path(result.paper_path).stem if result.paper_path else "paper"
    compliance, dimensions = _split(check_results)
    rows = []

    def add(section, chapter, item, flag, score, status, n="", worst=""):
        rows.append([paper, section, chapter, item, flag, score, status,
                     str(status == "PASS").upper(), n, worst])

    vstatus = result.verdict.status if result.verdict else ""
    add("overall", "", "Overall", "is_overall_pass",
        result.overall_grade, "WARN" if vstatus == "REVISE" else vstatus)

    # The three independent buckets, each graded and passed/failed on its own.
    for b in ("compliance", "quality", "deep"):
        bd = (result.buckets or {}).get(b, {})
        g = bd.get("grade")
        add("bucket", "", b.capitalize(), f"is_{b}_pass",
            "" if g is None else g, bd.get("status", "N/A"))

    # Aggregation B: the three reported scores (banded), then the construct
    # axes inside deep, then submission readiness.
    for name in ("compliance", "quality", "deep"):
        sd = (result.scores or {}).get(name)
        if not sd:
            continue
        g = sd.get("grade")
        add("score", "", f"{name.capitalize()} score", f"is_{name}_score_pass",
            "" if g is None else g, sd.get("status", "N/A"),
            n=sd.get("n_checks", ""))

    for a in ("soundness", "significance", "craft"):
        ad = (result.axes or {}).get(a)
        if not ad:
            continue
        g = ad.get("grade")
        add("axis", "", a.capitalize(), f"is_{a}_pass",
            "" if g is None else g, ad.get("status", "N/A"),
            n=ad.get("n_checks", ""), worst=ad.get("basis", ""))
    if result.submission_readiness is not None:
        add("readiness", "", "Submission readiness", "is_submission_ready",
            result.submission_readiness,
            "PASS" if result.submission_readiness >= 70 else "FAIL")

    for ch in result.chapters:
        chapter = ch.title
        subs = compliance.get(chapter, {})
        n_issues = sum(1 for checks in subs.values()
                       for _, _, st, *_ in checks if st in ("WARN", "FAIL"))
        add("compliance", chapter, "(chapter overall)",
            f"is_ch{ch.number}_compliant", ch.grade,
            _chapter_status(ch.grade), n_issues)
        for subsection, checks in sorted(subs.items()):
            grades = [g for _, g, *_ in checks if g is not None]
            avg = round(sum(grades) / len(grades)) if grades else ""
            st = _worst([c[2] for c in checks])
            issues = sum(1 for c in checks if c[2] in ("WARN", "FAIL"))
            worst_check = min(checks, key=lambda c: c[1] if c[1] is not None else 999)[0]
            add("compliance", chapter, subsection, _slug(subsection),
                avg, st, issues, worst_check)

    for label in sorted(dimensions, key=_dim_order):
        d = dimensions[label]
        grades = [g for _, g, *_ in d["items"] if g is not None]
        avg = round(sum(grades) / len(grades)) if grades else ""
        st = _worst([it[2] for it in d["items"]])
        issues = sum(1 for it in d["items"] if it[2] in ("WARN", "FAIL"))
        add(d["group"], "", label, d["flag"], avg, st, issues)
    return rows


def write_scorecard(result: EvaluationResult, check_results: List[CheckResult],
                    path: str) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(SCORECARD_COLUMNS)
        w.writerows(_scorecard_rows(result, check_results))
    return path


# --------------------------------------------------------------------------
# report.md
# --------------------------------------------------------------------------

def _render_report(result: EvaluationResult, check_results: List[CheckResult]) -> str:
    compliance, dimensions = _split(check_results)
    paper = Path(result.paper_path).stem if result.paper_path else "paper"
    out = [f"# {paper}\n"]

    vstatus = result.verdict.status if result.verdict else ""
    v_icon = _icon("WARN" if vstatus == "REVISE" else vstatus)
    if result.scores:
        triplet = " · ".join(
            f"**{n}** {result.scores[n]['grade']} ({_icon(result.scores[n]['status'])} "
            f"{result.scores[n]['status']})"
            for n in ("compliance", "quality", "deep")
            if result.scores.get(n, {}).get("grade") is not None)
        out.append(f"**Scores:** {triplet} · "
                   f"**Compliance rate:** {result.overall_compliance_rate:.0%}")
    else:
        out.append(f"**Overall grade:** {result.overall_grade}/100 · "
                   f"**Compliance:** {result.overall_compliance_rate:.0%} · "
                   f"**Verdict:** {v_icon} {vstatus}")
    if result.verdict and result.verdict.summary:
        out.append(f"\n> {result.verdict.summary}")
    out.append("")
    out.append(f"Paper: `{result.paper_path}`  ")
    out.append(f"Requirements: {result.requirements_source} · "
               f"Model: {result.model_used} · Run: {result.timestamp}\n")

    passed = sum(1 for r in check_results if r.status == Status.PASS)
    warned = sum(1 for r in check_results if r.status == Status.WARNING)
    failed = sum(1 for r in check_results if r.status == Status.FAIL)
    na = sum(1 for r in check_results if r.status == Status.NA)
    scored = passed + warned + failed
    na_note = f" · ➖ {na} n/a" if na else ""
    out.append(f"**Checks:** {scored} scored — ✅ {passed} pass · "
               f"⚠️ {warned} warn · ❌ {failed} fail{na_note}\n")

    if result.buckets:
        parts = []
        for b in ("compliance", "quality", "deep"):
            bd = result.buckets.get(b, {})
            g = bd.get("grade")
            parts.append(f"{_icon(bd.get('status'))} **{b}** {g if g is not None else 'n/a'}"
                         f" ({bd.get('status')})")
        out.append("**Buckets:** " + " · ".join(parts) + "\n")

    if result.axes:
        parts = []
        for a in ("soundness", "significance", "craft"):
            ad = result.axes.get(a, {})
            g = ad.get("grade")
            parts.append(f"{_icon(ad.get('status'))} **{a}** {g if g is not None else 'n/a'}"
                         f" ({ad.get('basis', '')})")
        out.append("**Axes:** " + " · ".join(parts) + "\n")
        extras = []
        if result.submission_readiness is not None:
            extras.append(f"**Submission readiness:** {result.submission_readiness}%")
        if result.composite_cap is not None:
            uncapped = (f", uncapped {result.composite_uncapped}"
                        if result.composite_uncapped is not None else "")
            extras.append(f"**Gate:** composite capped at {result.composite_cap:.0f} "
                          f"(worst soundness check {result.soundness_min:.0f}{uncapped})")
        if result.divergence_flag:
            extras.append(f"🚩 **{result.divergence_flag}**")
        if extras:
            out.append(" · ".join(extras) + "\n")

    # Dimension scores (aggregated across chapters)
    def dim_block(group):
        lines = []
        for label in sorted(dimensions, key=_dim_order):
            d = dimensions[label]
            if d["group"] != group:
                continue
            grades = [g for _, g, *_ in d["items"] if g is not None]
            avg = round(sum(grades) / len(grades)) if grades else "n/a"
            st = _worst([it[2] for it in d["items"]])
            flagged = sum(1 for it in d["items"] if it[2] in ("WARN", "FAIL"))
            n = len(d["items"])
            note = f" — flagged in {flagged}/{n} chapters" if flagged else ""
            lines.append(f"- {_icon(st)} **{label}** — avg {avg}/100 ({st}){note}")
        return lines

    out.append("## Dimension scores\n")
    out.append("**General quality**\n")
    out += dim_block("quality")
    out.append("\n**Committee review**\n")
    out += dim_block("committee")
    defense_block = dim_block("defense")
    if defense_block:
        out.append("\n**Defense readiness**\n")
        out += defense_block
    rigor_block = dim_block("rigor")
    if rigor_block:
        out.append("\n**Research rigor**\n")
        out += rigor_block
    out.append("")

    # Handbook compliance: every subsection, flagged requirements detailed
    out.append("## Handbook compliance by chapter\n")
    for ch in result.chapters:
        cs = _chapter_status(ch.grade)
        out.append(f"### {ch.title} — {ch.grade}/100 ({_icon(cs)} {cs})\n")
        subs = compliance.get(ch.title, {})
        if not subs:
            out.append("_No subsection checks recorded._\n")
            continue
        for subsection, checks in sorted(subs.items()):
            st = _worst([c[2] for c in checks])
            grades = [g for _, g, *_ in checks if g is not None]
            avg = round(sum(grades) / len(grades)) if grades else "n/a"
            p = sum(1 for c in checks if c[2] == "PASS")
            w = sum(1 for c in checks if c[2] == "WARN")
            fl = sum(1 for c in checks if c[2] == "FAIL")
            out.append(f"- {_icon(st)} **{subsection}** — {avg}/100 "
                       f"(✅ {p} · ⚠️ {w} · ❌ {fl})")
            # Every requirement, pass and fail -- so recall (false negatives) is
            # auditable, not just the precision of the flagged items.
            for check, grade, cst, message, action in sorted(
                    checks, key=lambda c: c[1] if c[1] is not None else 999):
                g = grade if grade is not None else "n/a"
                out.append(f"  - {_icon(cst)} **{check}** ({g}): {message}")
                if action and cst != "PASS":
                    out.append(f"    - *Fix:* {action}")
        out.append("")

    # Per-chapter quality & committee review -- every dimension, all statuses.
    notes = {}
    for label, d in dimensions.items():
        for heading, grade, st, message, action in d["items"]:
            notes.setdefault(heading, []).append((label, grade, st, message, action))
    if notes:
        out.append("## Quality & committee review (per chapter)\n")
        for heading in sorted(notes, key=lambda h: (_CH_NUM.search(h).group(1)
                                                    if _CH_NUM.search(h) else h)):
            out.append(f"### {heading}\n")
            for label, grade, st, message, action in notes[heading]:
                g = grade if grade is not None else "n/a"
                out.append(f"- {_icon(st)} **{label}** ({g}): {message}")
                if action and st != "PASS":
                    out.append(f"  - *Fix:* {action}")
            out.append("")

    return "\n".join(out)


def write_report(result: EvaluationResult, check_results: List[CheckResult],
                 path: str) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(_render_report(result, check_results), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# public entry point
# --------------------------------------------------------------------------

def write_dev_artifacts(result: EvaluationResult, check_results: List[CheckResult],
                        out_dir: Optional[str] = None) -> None:
    """Write dev/scorecard.csv and dev/report.md for the run just completed.

    Best-effort: never raise into the caller -- a debug artifact must not be
    able to fail a real evaluation.
    """
    out = Path(out_dir or DEV_DIR)
    try:
        write_scorecard(result, check_results, str(out / "scorecard.csv"))
        write_report(result, check_results, str(out / "report.md"))
        print(f"\nDev debug artifacts: {out / 'scorecard.csv'} · {out / 'report.md'}")
    except Exception as e:  # noqa: BLE001 - debug artifact must never break a run
        print(f"\n(dev debug artifacts skipped: {e})")
