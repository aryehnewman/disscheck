#!/usr/bin/env python3
"""
Regrade existing findings from their text alone (severity classification).

"The feedback is right, but the grading is wrong": the finding texts are
trusted, the reviewer LLM's numeric grades are not. This script re-derives
every grade from the findings themselves:

  1. Each graded check's finding text (message + suggested fix) -- WITHOUT the
     paper and WITHOUT the original grade -- is classified
     fatal / major / minor / cosmetic / none by an LLM (batched calls).
  2. A fixed table maps severity -> grade (severity.SEVERITY_GRADES).
  3. The Scorer recomputes the paper's three scores (compliance / quality /
     deep) from the mapped grades.

Outputs, per paper (the originals are never modified):
  - <paper>.severity.csv        item_id, rule, severity, grade_llm, grade_mapped
  - <paper>.severity.eval.json  the re-scored EvaluationResult

Plus a corpus leniency report: mean(LLM grade - mapped grade) by severity.

Usage:
  python scripts/severity_regrade.py [-i dev/feedback_checks] [--model gemini] [paper ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from disscheck.config import Config
from disscheck.checkers.base import CheckResult, Status
from disscheck.checkers.llm_provider import LLMProvider
from disscheck.checkers.scoring import Scorer
from disscheck.checkers.severity import classify_findings, mapped_grade

_STATUS = {"PASS": Status.PASS, "WARNING": Status.WARNING, "WARN": Status.WARNING,
           "FAIL": Status.FAIL, "N/A": Status.NA}


def read_ratings(path: Path):
    rows = [r for r in csv.reader(open(path, encoding="utf-8"))
            if r and not r[0].startswith("#")]
    hdr = rows[0]
    return [dict(zip(hdr, r)) for r in rows[1:]]


def finding_text(r: dict) -> str:
    parts = [r.get("message", "").strip()]
    if r.get("action", "").strip():
        parts.append(f"Suggested fix: {r['action'].strip()}")
    return " ".join(p for p in parts if p)


def regrade_paper(in_dir: Path, name: str, llm) -> dict:
    ratings = read_ratings(in_dir / f"{name}.ratings.csv")
    graded = [r for r in ratings
              if r.get("status") != "N/A" and (r.get("grade") or "").strip()]

    items = [{"id": r["item_id"], "check": r["rule"].rsplit(":", 1)[-1].strip(),
              "text": finding_text(r)} for r in graded]
    severities = classify_findings(items, llm)

    # Severity file: the audit trail from finding -> class -> grade.
    sev_path = in_dir / f"{name}.severity.csv"
    with open(sev_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "rule", "severity", "grade_llm", "grade_mapped"])
        for r in graded:
            sev = severities.get(str(r["item_id"]), "")
            w.writerow([r["item_id"], r["rule"], sev, r["grade"],
                        "" if not sev else mapped_grade(sev)])

    # Re-scored result from mapped grades (unclassified checks keep the
    # original grade rather than getting an invented one).
    results, deltas = [], []
    for r in ratings:
        details = {}
        grade_str = (r.get("grade") or "").strip()
        sev = severities.get(str(r.get("item_id", "")))
        if sev is not None:
            details["grade"] = mapped_grade(sev)
            details["severity"] = sev
            if grade_str:
                details["grade_llm"] = float(grade_str)
                deltas.append((sev, float(grade_str) - details["grade"]))
        elif grade_str:
            details["grade"] = float(grade_str)
        for k in ("action", "evidence", "model"):
            if r.get(k):
                details[k] = r[k]
        results.append(CheckResult(r["rule"], _STATUS.get(r["status"], Status.WARNING),
                                   r.get("message", ""), r.get("category", ""), details))

    result = Scorer(results, config=Config()).compute()
    out = result.to_json()
    old = json.loads((in_dir / f"{name}.eval.json").read_text(encoding="utf-8"))
    for k in ("paper_path", "handbook_path", "requirements_source", "university_name",
              "program_name", "model_used", "timestamp", "duration_seconds"):
        if k in old:
            out[k] = old[k]
    (in_dir / f"{name}.severity.eval.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")

    return {"name": name, "n_findings": len(graded),
            "n_classified": len(severities), "deltas": deltas,
            "old_scores": old.get("scores") or {}, "new_scores": out["scores"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Regrade findings via severity classification.")
    ap.add_argument("-i", "--input", default="dev/feedback_checks")
    ap.add_argument("--model", default=None, help="LLM key for classification (default: config).")
    ap.add_argument("papers", nargs="*")
    args = ap.parse_args(argv)

    config = Config.from_env(**({"model": args.model} if args.model else {}))
    llm = LLMProvider(config.model, config)
    if not llm.available:
        print(f"ERROR: {llm.env_key} not set."); sys.exit(2)

    in_dir = Path(args.input)
    names = args.papers or sorted(p.name[:-len(".ratings.csv")]
                                  for p in in_dir.glob("*.ratings.csv"))

    all_deltas = []
    print(f"{'paper':32} {'llm-graded scores':>28} -> severity-mapped scores")
    for name in names:
        info = regrade_paper(in_dir, name, llm)
        all_deltas.extend(info["deltas"])

        def fmt(scores):
            return " / ".join(f"{k[:4]} {v['grade']:.0f}{v['status'][0]}"
                              for k, v in scores.items()
                              if v.get("grade") is not None) or "-"
        print(f"{info['name']:32} {fmt(info['old_scores']):>28} -> {fmt(info['new_scores'])}"
              f"   ({info['n_classified']}/{info['n_findings']} classified)")

    if all_deltas:
        print("\nLeniency (LLM grade - severity-mapped grade), by severity class:")
        for sev in ("fatal", "major", "minor", "cosmetic", "none"):
            ds = [d for s, d in all_deltas if s == sev]
            if ds:
                print(f"  {sev:9} n={len(ds):4}  mean {sum(ds)/len(ds):+6.1f}")
        ds = [d for _, d in all_deltas]
        print(f"  {'ALL':9} n={len(ds):4}  mean {sum(ds)/len(ds):+6.1f}")


if __name__ == "__main__":
    main()
