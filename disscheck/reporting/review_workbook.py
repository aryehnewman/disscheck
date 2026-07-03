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
}
# Whole-document defense-readiness dimensions (judged once, not per chapter).
_WHOLE_DOC = {"Research Gap", "Contribution Fills Gap", "Contribution Significance",
              "Coherence (Golden Thread)", "Claims Supported by Evidence",
              "Limitations & Validity"}

# Stable column ordering for sorting rows within a tab.
_ORDER = ["Compliance", "Grammar", "Citations", "Clarity", "Structure",
          "Formatting", "Consistency", "Doctoral quality",
          "Scientific contribution", "Methodology", "Literature command",
          "Intellectual rigor", "Scholarly writing", "Technical depth",
          "Research gap", "Contribution vs RQ", "Significance",
          "Coherence", "Evidence", "Limitations"]

TOOL_COLUMNS = ["category", "location", "check", "verdict", "grade",
                "tool_feedback", "suggested_fix"]
RATER_COLUMNS = ["is_accurate", "recommend_fix", "feedback_depth", "notes"]
COLUMNS = TOOL_COLUMNS + RATER_COLUMNS

_COMPLIANCE_RULE = re.compile(r"^Ch(?:apter)?\s*(\d+):\s*(.*)$")
_VERDICT_FILL = {"PASS": "C6EFCE", "WARN": "FFEB9C", "FAIL": "FFC7CE"}
_VERDICT_FONT = {"PASS": "006100", "WARN": "9C6500", "FAIL": "9C0006"}
_WIDTHS = {"category": 22, "location": 26, "check": 30, "verdict": 9, "grade": 7,
           "tool_feedback": 78, "suggested_fix": 60, "is_accurate": 12,
           "recommend_fix": 14, "feedback_depth": 16, "notes": 32}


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


def row_from_rating(r: Dict) -> Dict:
    category, location, check = classify(r.get("category", ""), r.get("rule", ""))
    return {
        "category": category,
        "location": location,
        "check": check,
        "verdict": _verdict(r.get("status", "")),
        "grade": r.get("grade", ""),
        "tool_feedback": (r.get("message") or "").strip(),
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

    # --- Summary tab ---
    ws = wb.active
    ws.title = _safe_sheet_name("Summary", used_names)
    summary_cols = ["paper", "overall_grade", "verdict", "checks",
                    "pass", "warn", "fail"]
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
        ws.append([p["name"], s.get("overall_grade", ""), s.get("verdict", ""),
                   len(rows), counts["PASS"], counts["WARN"], counts["FAIL"]])
    for col, w in zip("ABCDEFG", [34, 14, 10, 9, 8, 8, 8]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"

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
