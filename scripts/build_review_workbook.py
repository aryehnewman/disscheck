#!/usr/bin/env python3
"""
Build the review workbook from per-paper rating sheets.

Reads every ``<paper>.ratings.csv`` (write them with ``--rate-all`` so passes
are included) in an input directory, plus the matching ``<paper>.eval.json``,
and writes an ``.xlsx`` with:

  Index, Summary              how to score; each paper's three scores
  Overall ... Run accounting  corpus analysis (see disscheck/reporting/analysis.py)
  All checks                  every check of every paper in one long table
  one tab per paper           the manual-scoring tabs

Files from run_variants.py are named ``<paper>__<variant>``; the variant is
split out into its own column.

Usage:
  python scripts/build_review_workbook.py [-i dev/finetune] [-o review.xlsx]
         [--dev-dir "../training_data - fine turning"] [--anchors anchors.csv]
         [--no-analysis]

--dev-dir   folder of development-set PDFs; matching papers get set = "dev"
            (all others "study") so analyses can be split.
--anchors   CSV with columns ``paper,human_grade`` (paper = file stem, a
            prefix is enough); adds the Anchors tab and a human column in
            Correlations.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from disscheck.reporting.review_workbook import build_workbook, row_from_rating


def _read_ratings(path: Path):
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines()
             if not ln.startswith("#")]
    return list(csv.DictReader(lines))


def _summary(eval_path: Path):
    if not eval_path.exists():
        return {}, {}
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    return {
        "overall_grade": data.get("overall_grade", ""),
        "verdict": (data.get("verdict") or {}).get("status", ""),
        "buckets": data.get("buckets", {}),
        # The three REPORTED scores (compliance/quality/deep) -- what the
        # Summary tab shows; buckets stay as diagnostic/fallback.
        "scores": data.get("scores", {}),
        "duration_seconds": data.get("duration_seconds", ""),
    }, data.get("run_info") or {}


def _read_anchors(path: Path) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        return {row["paper"].strip(): float(row["human_grade"])
                for row in csv.DictReader(f) if row.get("human_grade", "").strip()}


def _match_anchor(paper: str, anchors: dict):
    for key, grade in anchors.items():
        if paper == key or paper.startswith(key) or key.startswith(paper):
            return grade
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description="Assemble the review workbook.")
    ap.add_argument("-i", "--input", default="dev/finetune",
                    help="Directory of <paper>.ratings.csv files (default: dev/finetune).")
    ap.add_argument("-o", "--output", default=None,
                    help="Output .xlsx (default: <input>/review.xlsx).")
    ap.add_argument("--dev-dir", default=None,
                    help="Folder of dev-set PDFs; their papers are tagged set=dev.")
    ap.add_argument("--anchors", default=None,
                    help="CSV of paper,human_grade for the Anchors tab.")
    ap.add_argument("--no-analysis", action="store_true",
                    help="Only the Index, Summary and per-paper tabs.")
    args = ap.parse_args(argv)

    in_dir = Path(args.input)
    sheets = sorted(in_dir.glob("*.ratings.csv"))
    if not sheets:
        print(f"No *.ratings.csv found in {in_dir}. "
              f"Run disscheck with --rate-all first.")
        sys.exit(1)

    dev = {p.stem for p in Path(args.dev_dir).glob("*.pdf")} if args.dev_dir else set()
    anchors = _read_anchors(Path(args.anchors)) if args.anchors else {}

    papers = []
    for sheet in sheets:
        name = sheet.name[:-len(".ratings.csv")]
        paper, _, variant = name.partition("__")
        rows = _read_ratings(sheet)
        summary, run_info = _summary(sheet.with_name(f"{name}.eval.json"))
        entry = {"name": name, "rows": rows, "summary": summary,
                 "paper": paper, "variant": variant, "run_info": run_info}
        if not args.no_analysis:
            entry["rows_out"] = [{**row_from_rating(r), "_paper": name} for r in rows]
            entry["set"] = ("dev" if paper in dev else "study") if dev else ""
            entry["human"] = _match_anchor(paper, anchors) if anchors else None
        papers.append(entry)
    print(f"  {len(papers)} paper(s), {sum(len(p['rows']) for p in papers)} checks"
          + (f", {sum(p.get('set') == 'dev' for p in papers)} dev" if dev else "")
          + (f", {sum(p.get('human') is not None for p in papers)} anchored" if anchors else ""))

    out = args.output or str(in_dir / "review.xlsx")
    build_workbook(papers, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
