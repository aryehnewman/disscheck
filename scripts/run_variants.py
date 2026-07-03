#!/usr/bin/env python3
"""
Run one paper (or a folder of papers) across several model / thinking VARIANTS
and save a per-variant result, so their feedback can be compared.

A variant is ``model`` or ``model:effort``:
    gemini                 # default thinking
    claude  chatgpt        # already-supported SDKs
    grok  deepseek  qwen  glm   # OpenAI-compatible vendors (need their keys)
    fable:high  fable:low  # same model, different thinking budget (an ablation)

``effort`` maps to a thinking-token budget (Anthropic only):
    off=0  low=2000  medium=10000  high=16000  max=24000

Per (paper, variant) it writes:  <out>/<paper>__<variant>.eval.json (+ .ratings.csv)
Then compare them with:          python scripts/build_divergence.py -i <out>

Variants whose model has no API key (or unknown SDK) are skipped with a note.
NOTHING here runs on import or on a schedule -- invoke it when you're ready to
spend the API time.

Usage:
  python scripts/run_variants.py PATH --variants gemini claude fable:high fable:low
         [--handbook H] [-o results/variants] [--chapters N ...] [--limit N] [--no-rate-all]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from disscheck.config import Config, get_available_providers
from disscheck.orchestrator import Evaluator
from disscheck.reporting.rating_sheet import write_rating_csv

EFFORT = {"off": 0, "low": 2000, "medium": 10000, "med": 10000,
          "high": 16000, "max": 24000}


def parse_variant(v: str):
    """'model' or 'model:effort' -> (model_key, thinking_budget|None, label)."""
    model, _, effort = v.partition(":")
    model = model.strip()
    effort = effort.strip().lower()
    if effort and effort not in EFFORT:
        raise SystemExit(f"Unknown thinking effort '{effort}' in variant '{v}'. "
                         f"Choose from: {', '.join(EFFORT)}")
    budget = EFFORT[effort] if effort else None
    label = f"{model}-{effort}" if effort else model
    return model, budget, label


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run a paper across model/thinking variants.")
    ap.add_argument("path", help="A dissertation PDF or a folder of PDFs.")
    ap.add_argument("--variants", nargs="+", required=True,
                    help="e.g. gemini claude chatgpt fable:high fable:low grok")
    ap.add_argument("--handbook", default=None, help="Handbook PDF/JSON (default: generic).")
    ap.add_argument("-o", "--output", default="results/variants", help="Output directory.")
    ap.add_argument("--chapters", nargs="+", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="Only the first N PDFs.")
    ap.add_argument("--no-rate-all", action="store_true",
                    help="Only write WARN/FAIL to the rating sheet (default: all checks).")
    args = ap.parse_args(argv)

    path = Path(args.path)
    pdfs = [path] if path.suffix.lower() == ".pdf" else sorted(path.glob("*.pdf"))
    if args.limit:
        pdfs = pdfs[: args.limit]
    if not pdfs:
        print(f"No PDFs found at {path}")
        sys.exit(1)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    available = get_available_providers()
    variants = [parse_variant(v) for v in args.variants]
    runnable = [(m, b, lab) for (m, b, lab) in variants if available.get(m)]
    skipped = [lab for (m, b, lab) in variants if not available.get(m)]
    if skipped:
        print(f"Skipping (no API key / unknown model): {', '.join(skipped)}")
    if not runnable:
        print("No runnable variants. Set the relevant API keys in .env and retry.")
        sys.exit(1)

    print(f"{len(pdfs)} paper(s) x {len(runnable)} variant(s) "
          f"= {len(pdfs) * len(runnable)} evaluations\n")

    for pdf in pdfs:
        for model, budget, label in runnable:
            print(f"{'#' * 70}\n# {pdf.name}  |  variant: {label}\n{'#' * 70}")
            overrides = {"model": model}
            if budget is not None:
                overrides["thinking_budget"] = budget
            config = Config.from_env(**overrides)
            try:
                result, check_results, _ = Evaluator(config=config).run(
                    str(pdf), handbook_path=args.handbook, chapters=args.chapters)
            except Exception as e:  # keep going across variants/papers
                print(f"  ERROR ({pdf.name} / {label}): {e}")
                continue
            stem = f"{pdf.stem}__{label}"
            result.save(str(out / f"{stem}.eval.json"))
            write_rating_csv(check_results, str(out / f"{stem}.ratings.csv"),
                             include_pass=not args.no_rate_all,
                             metadata={"paper": pdf.name, "variant": label,
                                       "model": result.model_used})
            v = result.verdict.status if result.verdict else "?"
            print(f"  -> {stem}: {result.overall_grade}/100 ({v})\n")

    print(f"Done. Compare with:  python scripts/build_divergence.py -i {out}")


if __name__ == "__main__":
    main()
