#!/usr/bin/env python3
"""
Build the cross-variant divergence workbook from per-variant eval results.

Reads every ``<paper>__<variant>.eval.json`` (as written by run_variants.py) in
a directory, groups them by paper, and writes an ``.xlsx`` where each paper tab
is a metric x variant matrix with a spread column -- so you can see whether the
models score the paper the same or diverge, and on which dimensions.

Usage:
  python scripts/build_divergence.py [-i results/variants] [-o results/variants/divergence.xlsx]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from disscheck.reporting.divergence import build_divergence


def main(argv=None):
    ap = argparse.ArgumentParser(description="Assemble the divergence workbook.")
    ap.add_argument("-i", "--input", default="results/variants",
                    help="Directory of <paper>__<variant>.eval.json files.")
    ap.add_argument("-o", "--output", default=None,
                    help="Output .xlsx (default: <input>/divergence.xlsx).")
    args = ap.parse_args(argv)

    in_dir = Path(args.input)
    evals = sorted(in_dir.glob("*__*.eval.json"))
    if not evals:
        print(f"No '<paper>__<variant>.eval.json' files in {in_dir}. "
              f"Run scripts/run_variants.py first.")
        sys.exit(1)

    # Group variants under their paper.
    papers: dict = {}
    for ep in evals:
        stem = ep.name[:-len(".eval.json")]
        paper, _, variant = stem.rpartition("__")
        if not paper:
            paper, variant = variant, "default"
        papers.setdefault(paper, {})[variant] = json.loads(ep.read_text(encoding="utf-8"))

    ordered = [{"name": name, "variants": variants}
               for name, variants in sorted(papers.items())]
    for p in ordered:
        print(f"  {p['name']}: {len(p['variants'])} variant(s) -> "
              f"{', '.join(p['variants'])}")

    out = args.output or str(in_dir / "divergence.xlsx")
    build_divergence(ordered, out)
    print(f"\nWrote {out} ({len(ordered)} paper tab(s) + Summary)")


if __name__ == "__main__":
    main()
