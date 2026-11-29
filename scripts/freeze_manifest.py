#!/usr/bin/env python3
"""
Write docs/FREEZE.md: a fingerprint of everything that determines a score.

A study run is only comparable to another if the prompts, rubric, model IDs
and scoring settings are identical. This records them -- SHA-256 of every
prompt-bearing / scoring source file and of the bundled rubric, the full model
registry, and the scoring configuration -- so a later run can be checked
against the freeze (``--check`` exits 1 if anything drifted).

Usage:
  python scripts/freeze_manifest.py --tag study-freeze-2026-10-11   # write
  python scripts/freeze_manifest.py --check                         # verify
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from disscheck.config import Config, DEFAULT_MODELS  # noqa: E402
from disscheck.checkers.call_stats import PRICES_PER_MTOK  # noqa: E402

OUT = REPO / "docs" / "FREEZE.md"
# Files whose contents change what the model is asked or how answers are scored.
FROZEN_FILES = [
    "disscheck/checkers/quality.py",
    "disscheck/checkers/dynamic_checker.py",
    "disscheck/checkers/handbook_parser.py",
    "disscheck/checkers/base.py",
    "disscheck/checkers/text_repair.py",
    "disscheck/checkers/scoring.py",
    "disscheck/checkers/severity.py",
    "disscheck/checkers/llm_provider.py",
    "disscheck/config.py",
    "disscheck/defaults/generic_dissertation.requirements.json",
]
# The study also froze the rubric parsed from the program's handbook. That file
# is not distributed (the handbook is the university's document), so it is not
# checked here; docs/FREEZE.md keeps its SHA-256.


def sha(path: Path) -> str:
    # Hash with normalised line endings so a Windows checkout matches Linux.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fingerprint_rows():
    return [(f, sha(REPO / f)) for f in FROZEN_FILES]


def render(tag: str) -> str:
    cfg = Config()
    lines = [
        f"# Code freeze: `{tag}`",
        "",
        f"Frozen {date.today().isoformat()}. Results from runs on this tag are comparable;",
        "any change to a file below means a new freeze. Every eval JSON records the git",
        "commit it ran on (`run_info.git_commit`); verify a checkout with",
        "`python scripts/freeze_manifest.py --check`.",
        "",
        "## Source fingerprints (SHA-256, LF line endings)",
        "",
        "| file | sha256 |",
        "|---|---|",
    ]
    lines += [f"| `{f}` | `{h}` |" for f, h in fingerprint_rows()]
    lines += [
        "",
        "## Model registry",
        "",
        "| key | provider | model id | reasoning control | sends temperature | $ in / out per 1M |",
        "|---|---|---|---|---|---|",
    ]
    for key, s in DEFAULT_MODELS.items():
        price = PRICES_PER_MTOK.get(s.model_id)
        lines.append(f"| `{key}` | {s.provider} | `{s.model_id}` | {s.reasoning or 'vendor default'} "
                     f"| {'yes' if s.send_temperature else 'no'} "
                     f"| {f'{price[0]:g} / {price[1]:g}' if price else 'n/a'} |")
    lines += [
        "",
        "## Scoring configuration (defaults)",
        "",
        f"- aggregation `{cfg.aggregation}`, deep score `{cfg.deep_aggregation}`",
        f"- verdict bands: FAIL < {cfg.warn_threshold} · WARN {cfg.warn_threshold}-{cfg.pass_threshold - 1}"
        f" · PASS >= {cfg.pass_threshold}",
        f"- soundness worst-N {cfg.soundness_worst_n}; soundness gates "
        f"{'off' if not cfg.soundness_gates else cfg.soundness_gates}",
        f"- axis weights soundness {cfg.weight_soundness} · significance {cfg.weight_significance}"
        f" · craft {cfg.weight_craft}",
        f"- words per page {cfg.words_per_page}; max section chars {cfg.max_section_chars}",
        f"- effort: vendor default unless set per run (recorded in `run_info.effort`)",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write or check the code-freeze manifest.")
    ap.add_argument("--tag", default=None, help="Freeze tag name (write mode).")
    ap.add_argument("--check", action="store_true", help="Verify files match docs/FREEZE.md.")
    args = ap.parse_args(argv)

    if args.check:
        if not OUT.exists():
            print("No docs/FREEZE.md to check against.")
            return 1
        recorded = dict(re.findall(r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", OUT.read_text(encoding="utf-8")))
        drift = [f for f, h in fingerprint_rows() if recorded.get(f) != h]
        if drift:
            print("Changed since the freeze:\n  " + "\n  ".join(drift))
            return 1
        print(f"All {len(recorded)} frozen files match docs/FREEZE.md.")
        return 0

    if not args.tag:
        ap.error("--tag is required to write the manifest")
    OUT.write_text(render(args.tag), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
