#!/usr/bin/env python3
"""
Re-score existing evaluation results without re-running the LLM.

Scoring (bucket averages, dimension weights, chapter scores, verdict) is
deterministic given the findings, so when the scoring model changes -- e.g.
dimension weights -- existing runs can be brought onto the current scheme by
recomputing from each paper's ``<paper>.ratings.csv`` (written with
``--rate-all``, so every finding is present) and rewriting the matching
``<paper>.eval.json`` in place. Run metadata (paper, model, timestamp,
duration) is preserved from the old eval file.

Usage:
  python scripts/rescore.py [-i dev/finetune] [paper ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from disscheck.config import Config
from disscheck.checkers.base import CheckResult, Status
from disscheck.checkers.scoring import Scorer

_STATUS = {"PASS": Status.PASS, "WARNING": Status.WARNING, "WARN": Status.WARNING,
           "FAIL": Status.FAIL, "N/A": Status.NA}


def load_check_results(ratings_csv: Path):
    rows = [r for r in csv.reader(open(ratings_csv, encoding="utf-8"))
            if r and not r[0].startswith("#")]
    hdr = rows[0]
    results = []
    for d in (dict(zip(hdr, r)) for r in rows[1:]):
        details = {}
        grade = (d.get("grade") or "").strip()
        if grade:
            try:
                details["grade"] = float(grade)
            except ValueError:
                pass
        for k in ("action", "evidence", "model"):
            if d.get(k):
                details[k] = d[k]
        results.append(CheckResult(d["rule"], _STATUS.get(d["status"], Status.WARNING),
                                   d.get("message", ""), d.get("category", ""), details))
    return results


def rescore(in_dir: Path, name: str, aggregation: str = "B") -> str:
    ratings, eval_path = in_dir / f"{name}.ratings.csv", in_dir / f"{name}.eval.json"
    if not ratings.exists() or not eval_path.exists():
        return f"{name}: missing ratings or eval file, skipped"
    old = json.loads(eval_path.read_text(encoding="utf-8"))
    result = Scorer(load_check_results(ratings),
                    config=Config(aggregation=aggregation)).compute()
    new = result.to_json()
    # Keep the original run's identity; only the computed scores change.
    for k in ("paper_path", "handbook_path", "requirements_source", "university_name",
              "program_name", "model_used", "timestamp", "duration_seconds"):
        if k in old:
            new[k] = old[k]
    eval_path.write_text(json.dumps(new, indent=2), encoding="utf-8")

    def _fmt(d):
        scores = d.get("scores") or {}
        if scores:
            return " / ".join(f"{k[:4]} {v['grade']:.0f} {v['status'][0]}"
                              for k, v in scores.items() if v.get("grade") is not None)
        return f"{d.get('overall_grade')} {((d.get('verdict') or {}).get('status'))}"
    return f"{name}: {_fmt(old)} -> {_fmt(new)}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Re-score eval results from rating sheets.")
    ap.add_argument("-i", "--input", default="dev/finetune")
    ap.add_argument("-a", "--aggregation", default="B", choices=["A", "B"],
                    help="Scoring scheme: A = baseline equal-bucket-mean, "
                         "B = construct axes + soundness gates (default).")
    ap.add_argument("papers", nargs="*",
                    help="Paper names (default: every *.ratings.csv in the input dir).")
    args = ap.parse_args(argv)
    in_dir = Path(args.input)
    names = args.papers or sorted(p.name[:-len(".ratings.csv")]
                                  for p in in_dir.glob("*.ratings.csv"))
    for name in names:
        print(" ", rescore(in_dir, name, aggregation=args.aggregation))


if __name__ == "__main__":
    main()
