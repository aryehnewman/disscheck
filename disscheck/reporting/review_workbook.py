"""
Manual-scoring review workbook.

Turns the per-paper rating sheets (written with ``--rate-all`` so PASS items are
included, not just WARN/FAIL) into a single ``.xlsx`` with one tab per paper.

Each tab lists EVERY check the tool produced -- pass and fail -- so both
precision (are the flags right?) and recall (did it wave anything through it
shouldn't have?) can be scored by hand. The left columns are what the tool
said; the right columns are blank for a human rater:

    category · location · check · verdict · grade · tool_feedback · suggested_fix
    | is_accurate · recommend_fix · feedback_depth · notes

A leading "Summary" tab lists each paper's overall grade, verdict and
pass/warn/fail counts.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Dict

# Dimension label (tail of a Quality rule) -> human category bucket.
_CATEGORY = {
    "Grammar":                    "Grammar",
    "Missing Citations":          "Citations",
    "Clarity":                    "Clarity",
    "Dissertation Quality":       "Doctoral quality",
    "Contradictions":             "Consistency",
    "Style / Formatting":         "Formatting",
    "Paragraph Structure":        "Structure",
    "Originality & Contribution": "Scientific contribution",
    "Methodological Soundness":   "Methodology",
    "Command of Literature":      "Literature command",
    "Intellectual Rigor":         "Intellectual rigor",
    "Scholarly Writing":          "Scholarly writing",
    "Technical Sophistication":   "Technical depth",
    "Research Gap":               "Research gap",
    "Contribution Fills Gap":     "Contribution vs RQ",
    "Contribution Significance":  "Significance",
    "Coherence (Golden Thread)":  "Coherence",
    "Claims Supported by Evidence": "Evidence",
    "Limitations & Validity":     "Limitations",
    "Statistical Soundness":      "Statistical soundness",
    "Sample Adequacy":            "Sample adequacy",
    "Internal Validity":          "Internal validity",
    "Construct Validity":         "Construct validity",
    "Generalizability":           "Generalizability",
    "Novelty vs Prior Work":      "Novelty",
    "Research Questions Answered": "RQ answers",
    "Feasibility & Reproducibility": "Feasibility",
    "Terminological Precision":   "Terminology",
    "Object of Study":            "Object of study",
    "Focus & Relevance":          "Relevance",
    "Field Alignment":            "Field fit",
    "Problem Prioritization":     "Prioritization",
    "Practical Utility":          "Utility",
    "Durability":                 "Durability",
    "Buildability":               "Buildability",
    "Analytical Depth":           "Analytical depth",
    "Rival Explanations":         "Rival explanations",
}
# Whole-document dimensions (judged once, not per chapter): the
# defense-readiness and research-rigor reviews.
_WHOLE_DOC = {"Research Gap", "Contribution Fills Gap", "Contribution Significance",
              "Coherence (Golden Thread)", "Claims Supported by Evidence",
              "Limitations & Validity", "Object of Study", "Focus & Relevance",
              "Field Alignment",
              "Problem Prioritization", "Practical Utility", "Durability",
              "Buildability", "Analytical Depth", "Rival Explanations",
              "Statistical Soundness", "Sample Adequacy", "Internal Validity",
              "Construct Validity", "Generalizability", "Novelty vs Prior Work",
              "Research Questions Answered", "Feasibility & Reproducibility"}

# Stable column ordering for sorting rows within a tab.
_ORDER = ["Compliance", "Grammar", "Citations", "Clarity", "Terminology",
          "Structure", "Formatting", "Consistency", "Doctoral quality",
          "Scientific contribution", "Methodology", "Literature command",
          "Intellectual rigor", "Scholarly writing", "Technical depth",
          "Research gap", "Contribution vs RQ", "Significance",
          "Coherence", "Evidence", "Limitations",
          "Object of study", "Relevance", "Field fit",
          "Prioritization", "Utility", "Durability", "Buildability",
          "Analytical depth", "Rival explanations",
          "Statistical soundness", "Sample adequacy", "Internal validity",
          "Construct validity", "Generalizability", "Novelty", "RQ answers",
          "Feasibility"]

# "bucket" tags each check as one of the three scored buckets (matches
# scoring.bucket_of): compliance vs quality vs deep (committee + defense).
TOOL_COLUMNS = ["bucket", "category", "location", "check", "verdict", "grade",
                "tool_feedback", "evidence", "suggested_fix"]
RATER_COLUMNS = ["is_accurate", "recommend_fix", "feedback_depth", "notes"]
COLUMNS = TOOL_COLUMNS + RATER_COLUMNS

# Human categories that roll up into the "quality" bucket; every non-Compliance
# category that isn't one of these is "deep" (committee review + defense readiness).
_QUALITY_CATS = {"Grammar", "Citations", "Clarity", "Doctoral quality",
                 "Consistency", "Formatting", "Structure", "Terminology"}

_COMPLIANCE_RULE = re.compile(r"^Ch(?:apter)?\s*(\d+):\s*(.*)$")
_VERDICT_FILL = {"PASS": "C6EFCE", "WARN": "FFEB9C", "FAIL": "FFC7CE"}
_VERDICT_FONT = {"PASS": "006100", "WARN": "9C6500", "FAIL": "9C0006"}
_WIDTHS = {"bucket": 11, "category": 22, "location": 26, "check": 30, "verdict": 9,
           "grade": 7, "tool_feedback": 78, "evidence": 46, "suggested_fix": 60, "is_accurate": 12,
           "recommend_fix": 14, "feedback_depth": 16, "notes": 32}


def bucket_for(category: str) -> str:
    """Roll a check's category up into compliance / quality / deep."""
    if category == "Compliance":
        return "compliance"
    return "quality" if category in _QUALITY_CATS else "deep"


def classify(category_col: str, rule: str):
    """(category, location, check) for one rating-sheet row."""
    if category_col == "Quality":
        label = rule.rsplit(":", 1)[-1].strip()
        category = _CATEGORY.get(label, label)
        location = "Whole document" if label in _WHOLE_DOC \
            else rule.rsplit(":", 1)[0].strip()
        return category, location, label
    m = _COMPLIANCE_RULE.match(rule)
    if m:
        chn, rest = m.group(1), m.group(2)
        subsection, _, check = rest.partition(" - ")
        return "Compliance", f"Ch{chn} / {subsection.strip()}", (check.strip() or subsection.strip())
    return "Compliance", category_col or "?", rule


def _verdict(status: str) -> str:
    s = (status or "").upper()
    return "WARN" if s == "WARNING" else s


def _grade(v):
    """Grades as numbers, so Excel can sort / average them (blank for N/A)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return ""
    return int(f) if f.is_integer() else f


def row_from_rating(r: Dict) -> Dict:
    category, location, check = classify(r.get("category", ""), r.get("rule", ""))
    return {
        "bucket": bucket_for(category),
        "category": category,
        "location": location,
        "check": check,
        "verdict": _verdict(r.get("status", "")),
        "grade": _grade(r.get("grade", "")),
        "tool_feedback": (r.get("message") or "").strip(),
        "evidence": (r.get("evidence") or "").strip(),
        "suggested_fix": (r.get("action") or "").strip(),
    }


def _sort_key(row: Dict):
    cat = row["category"]
    ci = _ORDER.index(cat) if cat in _ORDER else len(_ORDER)
    return (ci, row["location"], row["check"])


def _safe_sheet_name(name: str, used: set) -> str:
    # Excel: <=31 chars, none of []:*?/\
    clean = re.sub(r"[\[\]:*?/\\]", "-", name)[:31] or "sheet"
    base, i = clean, 1
    while clean.lower() in used:
        suffix = f"~{i}"
        clean = base[:31 - len(suffix)] + suffix
        i += 1
    used.add(clean.lower())
    return clean


def _write_index(ws, papers, wrap):
    """A leading 'how to score' tab: what every column means and how to rate."""
    from openpyxl.styles import Font
    bold, title = Font(bold=True), Font(bold=True, size=14)

    def row(a="", b="", *, head=False, big=False):
        ws.append([a, b])
        r = ws.max_row
        if big:
            ws.cell(row=r, column=1).font = title
        elif head:
            ws.cell(row=r, column=1).font = bold
        ws.cell(row=r, column=2).alignment = wrap

    row("disscheck — manual scoring workbook", big=True)
    row("", "One tab per paper. Each row is one check the tool produced. "
            "Read the left (tool) columns, then score the last four columns.")
    row()
    row("TOOL-FILLED COLUMNS", "read these to judge the finding", head=True)
    for a, b in [
        ("category", "the kind of check — see the three buckets below"),
        ("location", "where in the paper (e.g. 'Ch1 / Problem Statement', or 'Whole document')"),
        ("check", "the specific requirement being evaluated"),
        ("verdict", "the tool's call: PASS / WARN / FAIL"),
        ("grade", "the tool's 0-100 score for this check"),
        ("tool_feedback", "what the model actually said — the finding you are judging"),
        ("suggested_fix", "the fix the model proposed (blank if it passed)"),
    ]:
        row(a, b)
    row()
    row("YOU FILL IN", "one judgement per row", head=True)
    for a, b in [
        ("is_accurate", "Is the finding factually correct about THIS paper?   Y = yes · N = no/hallucinated · P = partly"),
        ("recommend_fix", "Would you recommend this fix to the student?   Y / N   (blank if it passed / N/A)"),
        ("feedback_depth", "Shallow or structurally deep?   1 = shallow/generic · 2 = moderate · 3 = deep/structural"),
        ("notes", "anything else — free text"),
    ]:
        row(a, b)
    row()
    row("THE THREE BUCKETS", "each scored pass/fail at 70", head=True)
    for a, b in [
        ("Compliance", "handbook per-section requirements: required elements, structure, section length"),
        ("Quality", "grammar, missing citations, clarity, doctoral quality, contradictions, formatting, paragraph structure"),
        ("Deep", "committee + defense readiness: originality, methodology, literature, rigor, writing, technical depth, "
                 "research gap, contribution-vs-RQ, significance, coherence, evidence, limitations"),
    ]:
        row(a, b)
    row()
    row("VERDICT / GRADE", "non-overlapping bands: FAIL = below 60 · WARN = 60-69 · PASS = 70 and up", head=True)
    row()
    if any(p.get("rows_out") is not None for p in papers):
        row("ANALYSIS TABS", "computed across every paper in this workbook", head=True)
        for a, b in [
            ("Overall", "per bucket: descriptive stats of the reported score, verdict-band "
                        "counts, and check-level PASS / WARN / FAIL / N/A rates"),
            ("Distribution", "how many papers fall in each 10-point score range, per bucket"),
            ("Correlations", "Spearman rank correlation between the three scores (and the "
                             "human anchor grade when supplied)"),
            ("By category", "every subcategory (Grammar, Methodology, Research gap, ...): grade "
                            "stats and verdict rates across papers, weakest first"),
            ("By check", "the same for each individual check at each location"),
            ("Anchors", "tool scores vs human anchor grades: pairwise ordering, Spearman, MAE"),
            ("Run accounting", "per paper: exact model, calls, errors, lost passes, tokens, cost"),
            ("All checks", "every row from every paper tab in one long table -- filter or "
                           "pivot this one"),
        ]:
            row(a, b)
        row()
    row("PAPER TABS", "overall grade · verdict", head=True)
    for p in papers:
        s = p.get("summary", {})
        row(p["name"], f"overall {s.get('overall_grade', '?')} · {s.get('verdict', '?')}")

    ws.column_dimensions["A"].width = 20
    ws.column_dimensions["B"].width = 98
    ws.freeze_panes = "A2"


def build_workbook(papers: List[Dict], out_path: str) -> str:
    """papers: [{"name", "rows": [rating dicts], "summary": {...}}]. Writes xlsx."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill
    from openpyxl.utils import get_column_letter

    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill("solid", fgColor="404040")
    wrap = Alignment(vertical="top", wrap_text=True)
    top = Alignment(vertical="top")
    used_names: set = set()

    wb = Workbook()

    # --- Index / how-to-score tab (first) ---
    idx = wb.active
    idx.title = _safe_sheet_name("Index", used_names)
    _write_index(idx, papers, wrap)

    # --- Summary tab ---
    ws = wb.create_sheet(_safe_sheet_name("Summary", used_names))
    summary_cols = ["paper", "verdict",
                    "compliance", "quality", "deep",
                    "deep bucket (diagnostic)",
                    "checks", "pass", "warn", "fail"]
    ws.append(summary_cols)
    for c in range(1, len(summary_cols) + 1):
        cell = ws.cell(row=1, column=c)
        cell.font, cell.fill = header_font, header_fill
    for p in papers:
        rows = p["rows"]
        counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
        for r in rows:
            counts[_verdict(r.get("status", ""))] = \
                counts.get(_verdict(r.get("status", "")), 0) + 1
        s = p.get("summary", {})
        bk = s.get("buckets", {}) or {}
        sc = s.get("scores", {}) or {}

        def grade(table, name):
            g = (table.get(name) or {}).get("grade")
            return "" if g is None else g

        def reported(name):
            # The REPORTED score; buckets only as a fallback for old evals.
            g = grade(sc, name)
            return g if g != "" else grade(bk, name)

        ws.append([p["name"], s.get("verdict", ""),
                   reported("compliance"), reported("quality"), reported("deep"),
                   grade(bk, "deep"),
                   len(rows), counts["PASS"], counts["WARN"], counts["FAIL"]])
    for col, w in zip("ABCDEFGHIJ", [34, 13, 9, 11, 9, 8, 8, 7, 7, 7]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"

    # --- corpus analysis tabs (when the caller asked for them) ---
    if any(p.get("rows_out") is not None for p in papers):
        from . import analysis as an

        def table(name, head, rows, widths=None):
            t = wb.create_sheet(_safe_sheet_name(name, used_names))
            t.append(head)
            for c in range(1, len(head) + 1):
                cell = t.cell(row=1, column=c)
                cell.font, cell.fill, cell.alignment = header_font, header_fill, top
            for r in rows:
                t.append(r)
            for c_idx in range(1, len(head) + 1):
                w = (widths or {}).get(c_idx) or max(10, min(40, len(str(head[c_idx - 1])) + 2))
                t.column_dimensions[get_column_letter(c_idx)].width = w
            t.freeze_panes = "A2"

        table("Overall", *an.bucket_table(papers), {1: 12})
        table("Distribution", *an.distribution_table(papers))
        table("Correlations", *an.correlation_table(papers), {1: 18, 2: 16, 3: 16, 4: 16, 5: 16})
        table("By category", *an.category_table(papers), {1: 12, 2: 24})
        table("By check", *an.check_table(papers), {1: 12, 2: 22, 3: 30, 4: 36})
        if any(p.get("human") is not None for p in papers):
            table("Anchors", *an.anchor_table(papers), {1: 34})
        table("Run accounting", *an.accounting_table(papers), {1: 34, 4: 24, 15: 50})
        long_cols = ["paper", "variant", "set"] + COLUMNS
        table("All checks", long_cols,
              [[p["paper"], p.get("variant", ""), p.get("set", "")]
               + [r.get(c, "") for c in COLUMNS] for p in papers for r in p["rows_out"]],
              {1: 34, 5: 22, 6: 26, 7: 30, 10: 60, 11: 40, 12: 50})

    # --- one tab per paper ---
    for p in papers:
        ws = wb.create_sheet(_safe_sheet_name(p["name"], used_names))
        ws.append(COLUMNS)
        for c in range(1, len(COLUMNS) + 1):
            cell = ws.cell(row=1, column=c)
            cell.font, cell.fill, cell.alignment = header_font, header_fill, top

        rows = sorted((row_from_rating(r) for r in p["rows"]), key=_sort_key)
        for row in rows:
            ws.append([row[c] if c in row else "" for c in COLUMNS])
            r_idx = ws.max_row
            for c_idx, col in enumerate(COLUMNS, start=1):
                cell = ws.cell(row=r_idx, column=c_idx)
                cell.alignment = wrap if col in ("tool_feedback", "suggested_fix") else top
            vcell = ws.cell(row=r_idx, column=COLUMNS.index("verdict") + 1)
            v = row["verdict"]
            if v in _VERDICT_FILL:
                vcell.fill = PatternFill("solid", fgColor=_VERDICT_FILL[v])
                vcell.font = Font(bold=True, color=_VERDICT_FONT[v])

        for c_idx, col in enumerate(COLUMNS, start=1):
            ws.column_dimensions[get_column_letter(c_idx)].width = _WIDTHS.get(col, 16)
        ws.freeze_panes = "A2"

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return out_path
