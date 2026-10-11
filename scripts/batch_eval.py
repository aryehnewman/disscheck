#!/usr/bin/env python3
"""
Batch-evaluate a folder of dissertation PDFs.

For each PDF in the input directory, runs disscheck and writes:
  - <output>/<name>.eval.json     the full EvaluationResult
  - <output>/<name>.ratings.csv   a human-rating sheet of every WARN/FAIL item

It also writes a combined summary CSV and a single merged rating sheet across all
papers, which is convenient for a human-rating study of feedback quality.

Usage:
  python scripts/batch_eval.py CORPUS_DIR [-o OUTPUT_DIR]
                               [--handbook HANDBOOK] [--model gemini]
                               [--chapters 1 2 3] [--rate-all] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from disscheck.config import Config, DEFAULT_MODELS
from disscheck.orchestrator import Evaluator
from disscheck.reporting.rating_sheet import (
    build_feedback_items, write_rating_csv, ITEM_COLUMNS, RATER_COLUMNS,
)
from disscheck.reporting.dev_report import write_dev_artifacts


def main(argv=None):
    ap = argparse.ArgumentParser(description="Batch-evaluate dissertation PDFs with disscheck.")
    ap.add_argument("corpus", help="Directory containing dissertation PDFs.")
    ap.add_argument("-o", "--output", default="results", help="Output directory (default: results).")
    ap.add_argument("--handbook", default=None, help="Handbook PDF/JSON (default: generic rubric).")
    ap.add_argument("--model", default=None, choices=sorted(DEFAULT_MODELS))
    ap.add_argument("--effort", default=None,
                    help="Reasoning effort for effort-knob models (default: vendor's).")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--chapters", nargs="+", type=int, default=None)
    ap.add_argument("--rate-all", action="store_true", help="Include PASS items in rating sheets.")
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N PDFs.")
    args = ap.parse_args(argv)

    corpus = Path(args.corpus)
    pdfs = sorted(p for p in corpus.glob("*.pdf"))
    if args.limit:
        pdfs = pdfs[: args.limit]
    if not pdfs:
        print(f"No PDFs found in {corpus}")
        sys.exit(1)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    overrides = {}
    if args.model:
        overrides["model"] = args.model
    if args.effort:
        overrides["effort"] = args.effort
    config = Config.from_env(**overrides)
    evaluator = Evaluator(config=config, api_key=args.api_key)

    summary_rows = []
    merged_items = []

    for i, pdf in enumerate(pdfs, 1):
        stem = pdf.stem
        print(f"\n{'#' * 70}\n# [{i}/{len(pdfs)}] {pdf.name}\n{'#' * 70}")
        try:
            result, check_results, _ = evaluator.run(
                str(pdf), handbook_path=args.handbook, chapters=args.chapters,
            )
        except Exception as e:  # keep the batch going if one paper fails
            print(f"  ERROR evaluating {pdf.name}: {e}")
            summary_rows.append({"paper": pdf.name, "error": str(e)})
            continue

        result.save(str(out / f"{stem}.eval.json"))
        write_rating_csv(check_results, str(out / f"{stem}.ratings.csv"),
                         include_pass=args.rate_all,
                         metadata={"paper": pdf.name, "model": result.model_used})
        # Refresh the dev/ debug artifacts for the most recent paper.
        write_dev_artifacts(result, check_results)

        for it in build_feedback_items(check_results, include_pass=args.rate_all):
            merged_items.append({"paper": pdf.name, **it})

        summary_rows.append({
            "paper": pdf.name,
            "overall_grade": result.overall_grade,
            "compliance_rate": result.overall_compliance_rate,
            "verdict": result.verdict.status if result.verdict else "",
            "requirements_source": result.requirements_source,
            "duration_s": result.duration_seconds,
            "model_id": result.run_info.get("model_id", ""),
            "cost_usd": result.run_info.get("calls", {}).get("cost_usd"),
            "complete": result.run_info.get("calls", {}).get("complete", ""),
            "error": "",
        })

    # Combined summary.
    summary_path = out / "summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        cols = ["paper", "overall_grade", "compliance_rate", "verdict",
                "requirements_source", "duration_s", "model_id", "cost_usd",
                "complete", "error"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in summary_rows:
            w.writerow({c: row.get(c, "") for c in cols})

    # Merged rating sheet across all papers.
    merged_path = out / "all_ratings.csv"
    with open(merged_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["paper"] + ITEM_COLUMNS + RATER_COLUMNS)
        for it in merged_items:
            w.writerow([it["paper"]] + [it[c] for c in ITEM_COLUMNS] + ["" for _ in RATER_COLUMNS])

    print(f"\nDone. Summary: {summary_path}")
    print(f"Merged rating sheet ({len(merged_items)} items): {merged_path}")


if __name__ == "__main__":
    main()
