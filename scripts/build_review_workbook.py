#!/usr/bin/env python3
"""
Build the manual-scoring review workbook from per-paper rating sheets.

Reads every ``<paper>.ratings.csv`` (write them with ``--rate-all`` so passes
are included) in an input directory, plus the matching ``<paper>.eval.json`` for
the summary tab, and writes an ``.xlsx`` with one tab per paper.

Usage:
  python scripts/build_review_workbook.py [-i dev/finetune] [-o dev/finetune/review.xlsx]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from disscheck.reporting.review_workbook import build_workbook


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
        # The three REPORTED scores (compliance/quality/deep) -- what the
        # Summary tab shows; buckets stay as diagnostic/fallback.
        "scores": data.get("scores", {}),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Assemble the review workbook.")
    ap.add_argument("-i", "--input", default="dev/finetune",
                    help="Directory of <paper>.ratings.csv files (default: dev/finetune).")
    ap.add_argument("-o", "--output", default=None,
                    help="Output .xlsx (default: <input>/review.xlsx).")
    args = ap.parse_args(argv)

    in_dir = Path(args.input)
    sheets = sorted(in_dir.glob("*.ratings.csv"))
    if not sheets:
        print(f"No *.ratings.csv found in {in_dir}. "
              f"Run disscheck with --rate-all first.")
        sys.exit(1)

    papers = []
    for sheet in sheets:
        name = sheet.name[:-len(".ratings.csv")]
        rows = _read_ratings(sheet)
        summary = _summary(sheet.with_name(f"{name}.eval.json"))
        papers.append({"name": name, "rows": rows, "summary": summary})
        print(f"  {name}: {len(rows)} checks")

    out = args.output or str(in_dir / "review.xlsx")
    build_workbook(papers, out)
    print(f"\nWrote {out} ({len(papers)} paper tab(s) + Summary)")


if __name__ == "__main__":
    main()
