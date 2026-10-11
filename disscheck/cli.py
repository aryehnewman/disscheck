#!/usr/bin/env python3
"""
disscheck - LLM-based dissertation compliance feedback.

Evaluate a dissertation DRAFT against a university HANDBOOK (optional). When no
handbook is given, a bundled generic doctoral rubric is used instead.

Examples:
  disscheck draft.pdf --report-dir report/ --open     # what the Colab notebook does
  disscheck draft.pdf --handbook marymount-dsc --report-dir report/
  disscheck draft.pdf
  disscheck draft.pdf --handbook handbook.pdf
  disscheck draft.pdf --handbook handbook.pdf --model claude --chapters 1 2
  disscheck draft.pdf -o results/eval.json --rating-sheet results/ratings.csv
  disscheck draft.pdf --no-committee -q
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from .config import Config, DEFAULT_MODELS
from .orchestrator import Evaluator
from .checkers.scoring import print_evaluation
from .reporting.rating_sheet import write_rating_csv, write_rating_json
from .reporting.dev_report import write_dev_artifacts


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="disscheck",
        description="Evaluate a dissertation draft against a handbook (optional) and report what to fix.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("draft", help="Path to the dissertation draft PDF (required)")
    p.add_argument("--handbook", default=None,
                   help="Path to the university handbook PDF (or a pre-parsed .json), or a "
                        "built-in rubric name: 'marymount-dsc' or 'generic'. "
                        "If omitted, the bundled generic doctoral rubric is used.")
    p.add_argument("--model", default=None, choices=sorted(DEFAULT_MODELS),
                   help="LLM to use (default: from config / DISSCHECK_MODEL).")
    p.add_argument("--effort", default=None,
                   help="Reasoning effort for models with an effort knob "
                        "(low/medium/high/xhigh/max; default: the vendor's).")
    p.add_argument("--api-key", default=None, help="LLM API key (else read from env).")
    p.add_argument("--chapters", nargs="+", type=int, default=None,
                   help="Only check these chapter numbers (default: all).")
    p.add_argument("--no-quality", action="store_true",
                   help="Skip the general quality + committee review pass.")
    p.add_argument("--no-committee", action="store_true",
                   help="Run quality checks but skip the committee-chair review.")
    p.add_argument("--no-defense-review", action="store_true",
                   help="Skip the whole-document defense-readiness review "
                        "(research questions/contribution, coherence, evidence, limitations).")
    p.add_argument("--no-rigor-review", action="store_true",
                   help="Skip the whole-document research-rigor review "
                        "(statistical soundness, sample adequacy, internal/construct "
                        "validity, generalizability, novelty).")
    p.add_argument("--no-cache", action="store_true",
                   help="Re-parse the handbook even if a cached .requirements.json exists.")
    p.add_argument("-o", "--output", default=None, help="Write the full result to this JSON file.")
    p.add_argument("--rating-sheet", default=None,
                   help="Write a human-rating sheet (.csv or .json) of every feedback item.")
    p.add_argument("--rate-all", action="store_true",
                   help="Include PASS items in the rating sheet (default: only WARN/FAIL).")
    p.add_argument("--report-dir", default=None,
                   help="Write the full report set here, as the Colab notebook does: "
                        "<draft>.report.html (report card + trends), <draft>.report.md, "
                        "<draft>.results.csv (every check) and <draft>.eval.json.")
    p.add_argument("--open", action="store_true",
                   help="With --report-dir: open the HTML report card in your browser.")
    p.add_argument("-q", "--quiet", action="store_true", help="Print only the score and verdict.")
    return p


def main(argv=None):
    # Emoji/Unicode status icons must not crash on a Windows console (cp1252).
    # Force UTF-8 on the output streams where supported (Python 3.7+). Also make
    # them line-buffered so progress streams live even when stdout is redirected
    # to a file or pipe (otherwise it block-buffers and nothing appears until the
    # process exits -- opaque during long background runs).
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass

    args = build_parser().parse_args(argv)

    draft = Path(args.draft)
    if not draft.exists():
        print(f"Error: draft not found: {draft}")
        sys.exit(2)

    # Build config from env, then apply CLI overrides.
    overrides = {}
    if args.model:
        overrides["model"] = args.model
    if args.effort:
        overrides["effort"] = args.effort
    if args.no_quality:
        overrides["enable_quality"] = False
    if args.no_committee:
        overrides["enable_committee"] = False
    if args.no_defense_review:
        overrides["enable_defense_review"] = False
    if args.no_rigor_review:
        overrides["enable_rigor_review"] = False
    config = Config.from_env(**overrides)

    evaluator = Evaluator(config=config, api_key=args.api_key)
    result, check_results, requirements = evaluator.run(
        str(draft), handbook_path=args.handbook,
        chapters=args.chapters, no_cache=args.no_cache,
    )

    # Report.
    if args.quiet:
        print(f"\n{'=' * 50}")
        if result.scores:
            for name in ("compliance", "quality", "deep"):
                s = result.scores.get(name, {})
                if s.get("grade") is not None:
                    print(f"{name.capitalize()}: {s['grade']:.1f}/100 ({s['status']})")
        else:
            print(f"Score: {result.overall_grade:.1f}/100")
        print(f"Compliance: {result.overall_compliance_rate:.0%}")
        print(f"Requirements: {result.requirements_source}")
        if result.verdict:
            print(f"Verdict: {result.verdict.status}")
            print(f"Summary: {result.verdict.summary}")
            critical = [a for a in result.verdict.priority_actions if a.severity == "critical"]
            if critical:
                print(f"\n🔴 Critical issues ({len(critical)}):")
                for a in critical[:5]:
                    print(f"  - {a.section}: {a.action}")
        print(f"\nDuration: {result.duration_seconds}s")
        print(f"{'=' * 50}")
    else:
        print_evaluation(result)

    # Outputs.
    if args.output:
        result.save(args.output)
        print(f"\nResults saved to: {args.output}")

    if args.rating_sheet:
        metadata = {
            "paper": result.paper_path,
            "handbook": result.handbook_path or "(generic defaults)",
            "requirements_source": result.requirements_source,
            "model": result.model_used,
            "overall_grade": result.overall_grade,
            "timestamp": result.timestamp,
        }
        ext = Path(args.rating_sheet).suffix.lower()
        if ext == ".json":
            write_rating_json(check_results, args.rating_sheet,
                              include_pass=args.rate_all, metadata=metadata)
        else:
            write_rating_csv(check_results, args.rating_sheet,
                             include_pass=args.rate_all, metadata=metadata)

    if args.report_dir:
        _write_report_set(result, check_results, draft, Path(args.report_dir), args.open)

    # Refresh the dev/ debug artifacts (scorecard + report) -- only for
    # developers: when a dev/ folder already exists here (the repo checkout) or
    # DISSCHECK_DEV_ARTIFACTS is set, so users never get a stray dev/ folder.
    if Path("dev").is_dir() or os.environ.get("DISSCHECK_DEV_ARTIFACTS"):
        write_dev_artifacts(result, check_results)

    # Exit code mirrors the verdict (0 PASS, 1 WARN/REVISE, 2 FAIL).
    if result.verdict:
        sys.exit({"PASS": 0, "WARN": 1, "REVISE": 1, "FAIL": 2}.get(result.verdict.status, 0))


def _write_report_set(result, check_results, draft: Path, out: Path, open_browser: bool):
    """The Colab notebook's outputs, from the command line."""
    from .reporting.dev_report import write_report
    from .reporting.html_report import render_report_page

    out.mkdir(parents=True, exist_ok=True)
    stem = draft.stem
    paths = {
        "report card": out / f"{stem}.report.html",
        "written report": out / f"{stem}.report.md",
        "every check (CSV)": out / f"{stem}.results.csv",
        "full result (JSON)": out / f"{stem}.eval.json",
    }
    paths["report card"].write_text(
        render_report_page(result, check_results, title=f"disscheck · {draft.name}"),
        encoding="utf-8")
    write_report(result, check_results, str(paths["written report"]))
    write_rating_csv(check_results, str(paths["every check (CSV)"]), include_pass=True,
                     metadata={"paper": draft.name, "model": result.model_used,
                               "model_id": result.run_info.get("model_id", "")})
    result.save(str(paths["full result (JSON)"]))
    print(f"\nReport set written to {out}/")
    for label, path in paths.items():
        print(f"  {label:<20} {path.name}")
    if open_browser:
        import webbrowser
        webbrowser.open(paths["report card"].resolve().as_uri())


if __name__ == "__main__":
    main()
