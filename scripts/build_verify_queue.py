#!/usr/bin/env python3
"""
Build the verification workbook: the full review workbook plus a Verify_Queue
sheet of the load-bearing checks and a GroundTruth scaffold.

Under Aggregation B a handful of checks carry the score: the worst deep checks
set the soundness floor (and the gate cap), and the top significance checks set
the significance peak. A floor/peak metric inherits the error of its inputs, so
those rows must be human-verified BEFORE any rescore is trusted. The queue is,
per paper:

  - the worst 8 graded deep checks   (they carry the soundness floor / gates)
  - the top 3 significance-class checks (they carry the significance peak)
  - the Limitations & Validity row   (candor-trap re-check: the old prompt
    rewarded confessing flaws; verify what the grade was actually given for)

deduplicated (a row selected for several reasons appears once, reasons joined),
plus ~20 seeded-random PASS rows across the corpus to estimate the
false-negative rate (things the tool passed that it shouldn't have).

The GroundTruth sheet is one row per paper with the external-criterion columns
(committee outcome, blind Lovitts holistic rating, faculty anchors, downstream
publications/citations) left blank for hand entry.

Usage:
  python scripts/build_verify_queue.py [-i dev/finetune] [-o dev/finetune/review_with_queue.xlsx]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from disscheck.checkers.base import CheckResult, Status
from disscheck.checkers.scoring import construct_class_of, bucket_of
from disscheck.reporting.review_workbook import (
    build_workbook, row_from_rating, TOOL_COLUMNS, RATER_COLUMNS,
)

RANDOM_SEED = 7          # fixed so the PASS-audit sample is reproducible
WORST_DEEP_N = 8
TOP_SIGNIFICANCE_N = 3
PASS_AUDIT_N = 20

QUEUE_COLUMNS = ["paper", "queue_reason"] + TOOL_COLUMNS + RATER_COLUMNS

GROUNDTRUTH_COLUMNS = [
    "paper", "committee_outcome", "lovitts_holistic",
    "faculty_anchor_1", "faculty_anchor_2",
    "derived_publications", "proquest_citations", "chapter_became_paper",
    "notes",
]


def _read_ratings(path: Path):
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines()
             if not ln.startswith("#")]
    return list(csv.DictReader(lines))


def _summary(eval_path: Path):
    if not eval_path.exists():
        return {}
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    return {
        "overall_grade": data.get("overall_grade", ""),
        "verdict": (data.get("verdict") or {}).get("status", ""),
        "buckets": data.get("buckets", {}),
    }


def _grade(r: dict):
    try:
        return float(r.get("grade", ""))
    except (TypeError, ValueError):
        return None


def _check_result(r: dict) -> CheckResult:
    """Minimal CheckResult so scoring's bucket/class logic is the single truth."""
    return CheckResult(r.get("rule", ""), Status.PASS, "", r.get("category", ""), {})


def build_queue(papers):
    """[(paper_name, reason, rating_row)] for the load-bearing checks."""
    queued = []          # (paper, {row_key: [reasons]})
    for p in papers:
        name, rows = p["name"], p["rows"]
        graded_deep = [r for r in rows
                       if bucket_of(_check_result(r)) == "deep"
                       and r.get("status") != "N/A" and _grade(r) is not None]

        reasons: dict = {}   # id(row) -> (row, [reason, ...])

        def mark(row, reason):
            key = id(row)
            if key not in reasons:
                reasons[key] = (row, [])
            if reason not in reasons[key][1]:
                reasons[key][1].append(reason)

        for r in sorted(graded_deep, key=_grade)[:WORST_DEEP_N]:
            mark(r, "soundness floor (worst-8 deep)")
        significance = [r for r in graded_deep
                        if construct_class_of(_check_result(r)) == "significance"]
        for r in sorted(significance, key=_grade, reverse=True)[:TOP_SIGNIFICANCE_N]:
            mark(r, "significance peak (top-3)")
        for r in graded_deep:
            if r.get("rule", "").rsplit(":", 1)[-1].strip() == "Limitations & Validity":
                mark(r, "candor-trap re-check (Limitations)")

        order = {"soundness floor (worst-8 deep)": 0,
                 "significance peak (top-3)": 1,
                 "candor-trap re-check (Limitations)": 2}
        items = sorted(reasons.values(), key=lambda x: (order[x[1][0]], _grade(x[0])))
        for row, why in items:
            queued.append((name, " + ".join(why), row))
    return queued


def sample_pass_rows(papers, already, n=PASS_AUDIT_N, seed=RANDOM_SEED):
    """Seeded random PASS rows across all papers and buckets, none already queued."""
    pool = []
    for p in papers:
        for r in p["rows"]:
            if r.get("status") == "PASS" and id(r) not in already:
                pool.append((p["name"], r))
    rng = random.Random(seed)
    return sorted(rng.sample(pool, min(n, len(pool))), key=lambda x: x[0])


def _style_header(ws, ncols):
    from openpyxl.styles import Font, PatternFill, Alignment
    for c in range(1, ncols + 1):
        cell = ws.cell(row=1, column=c)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="404040")
        cell.alignment = Alignment(vertical="top")
    ws.freeze_panes = "A2"


def add_verify_queue(wb, queue_rows, audit_rows):
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    ws = wb.create_sheet("Verify_Queue", 1)      # right after Index
    ws.append(QUEUE_COLUMNS)
    _style_header(ws, len(QUEUE_COLUMNS))

    wrap = Alignment(vertical="top", wrap_text=True)
    fill = {"PASS": "C6EFCE", "WARN": "FFEB9C", "FAIL": "FFC7CE"}
    font = {"PASS": "006100", "WARN": "9C6500", "FAIL": "9C0006"}

    def emit(paper, reason, rating):
        row = row_from_rating(rating)
        ws.append([paper, reason] + [row.get(c, "") for c in TOOL_COLUMNS]
                  + [""] * len(RATER_COLUMNS))
        i = ws.max_row
        for c_idx, col in enumerate(QUEUE_COLUMNS, start=1):
            ws.cell(row=i, column=c_idx).alignment = \
                wrap if col in ("tool_feedback", "suggested_fix", "evidence") else \
                Alignment(vertical="top")
        v = row.get("verdict", "")
        if v in fill:
            vcell = ws.cell(row=i, column=QUEUE_COLUMNS.index("verdict") + 1)
            vcell.fill = PatternFill("solid", fgColor=fill[v])
            vcell.font = Font(bold=True, color=font[v])

    for paper, reason, rating in queue_rows:
        emit(paper, reason, rating)
    for paper, rating in audit_rows:
        emit(paper, "random PASS audit (false-negative estimate)", rating)

    widths = {"paper": 32, "queue_reason": 34, "bucket": 11, "category": 22,
              "location": 26, "check": 30, "verdict": 9, "grade": 7,
              "tool_feedback": 78, "evidence": 46, "suggested_fix": 60,
              "is_accurate": 12, "recommend_fix": 14, "feedback_depth": 16,
              "notes": 32}
    for c_idx, col in enumerate(QUEUE_COLUMNS, start=1):
        ws.column_dimensions[get_column_letter(c_idx)].width = widths.get(col, 16)


def add_groundtruth(wb, papers):
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    ws = wb.create_sheet("GroundTruth", 2)
    ws.append(GROUNDTRUTH_COLUMNS)
    _style_header(ws, len(GROUNDTRUTH_COLUMNS))
    for p in papers:
        # All corpus papers were accepted by their committees; the range
        # restriction is a stated fact of the study, not a blank to fill.
        ws.append([p["name"], "passed (accepted dissertation)"] + [""] * 7)

    notes = [
        "",
        "lovitts_holistic: YOUR blind holistic rating on the Lovitts scale — "
        "outstanding / very good / acceptable / unacceptable. Rate before "
        "looking at the tool's scores.",
        "faculty_anchor_1/2: independent faculty holistic ratings on the same "
        "scale, if obtainable (even 2 raters x 3 papers beats none).",
        "derived_publications: count of peer-reviewed papers derived from the "
        "dissertation (Scholar search by author).",
        "proquest_citations: citations to the ProQuest document itself.",
        "chapter_became_paper: Y/N — did any chapter become a standalone paper?",
        "committee_outcome is prefilled: all corpus papers passed. State this "
        "range restriction explicitly in the paper.",
    ]
    for line in notes:
        ws.append([line])
        ws.cell(row=ws.max_row, column=1).font = Font(italic=True, size=9)

    widths = [32, 26, 18, 16, 16, 20, 18, 20, 40]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build review_with_queue.xlsx.")
    ap.add_argument("-i", "--input", default="dev/finetune")
    ap.add_argument("-o", "--output", default=None,
                    help="Output .xlsx (default: <input>/review_with_queue.xlsx).")
    args = ap.parse_args(argv)

    in_dir = Path(args.input)
    sheets = sorted(in_dir.glob("*.ratings.csv"))
    if not sheets:
        print(f"No *.ratings.csv found in {in_dir}.")
        sys.exit(1)

    papers = []
    for sheet in sheets:
        name = sheet.name[:-len(".ratings.csv")]
        papers.append({"name": name, "rows": _read_ratings(sheet),
                       "summary": _summary(sheet.with_name(f"{name}.eval.json"))})

    out = args.output or str(in_dir / "review_with_queue.xlsx")
    build_workbook(papers, out)

    queue = build_queue(papers)
    already = {id(rating) for _, _, rating in queue}
    audit = sample_pass_rows(papers, already)

    from openpyxl import load_workbook
    wb = load_workbook(out)
    add_verify_queue(wb, queue, audit)
    add_groundtruth(wb, papers)
    wb.save(out)

    per_paper: dict = {}
    for paper, _, _ in queue:
        per_paper[paper] = per_paper.get(paper, 0) + 1
    print(f"\nVerify_Queue: {len(queue)} load-bearing rows "
          f"+ {len(audit)} random PASS-audit rows")
    for paper, n in sorted(per_paper.items()):
        print(f"  {paper}: {n}")
    print(f"GroundTruth: {len(papers)} rows scaffolded")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
