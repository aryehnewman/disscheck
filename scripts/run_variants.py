#!/usr/bin/env python3
"""
Run one paper (or a folder of papers) across several model / thinking VARIANTS
and save a per-variant result, so their feedback can be compared.

A variant is ``model`` or ``model:effort``:
    gemini  gemini-flash             # vendor-default thinking
    fable  claude  sonnet  haiku     # Anthropic
    gpt-astra  chatgpt               # OpenAI (GPT-6 Astra, GPT-6.1 Sol)
    kimi  grok  deepseek  qwen  glm  # OpenAI-compatible vendors (need their keys)
    claude:low  claude:max           # same model, different effort (an ablation)

``effort`` goes to whatever control the model has (config ModelSpec.reasoning):
    adaptive / reasoning_effort models (Opus, Fable, Sonnet, GPT-6, Kimi):
        the effort level itself -- low medium high xhigh max (Kimi: low high max);
        "off" is rejected, these models cannot stop reasoning
    budget models (Haiku 4.5): a thinking-token budget --
        off=0  low=2000  medium=10000  high=16000  xhigh=20000  max=24000
    Gemini: no effort knob is wired, so gemini:<effort> is rejected
A variant the model can't take is rejected before any API call is made.

Per (paper, variant) it writes:  <out>/<paper>__<variant>.eval.json (+ .ratings.csv)
Then compare them with:          python scripts/build_divergence.py -i <out>

Variants whose model has no API key (or unknown SDK) are skipped with a note.
NOTHING here runs on import or on a schedule -- invoke it when you're ready to
spend the API time.

Usage:
  python scripts/run_variants.py PATH --variants gemini claude fable:high fable:low
         [--handbook H] [-o results/variants] [--chapters N ...] [--limit N] [--no-rate-all]
         [--workers N] [--skip-existing] [--exclude GLOB ...]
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
          "high": 16000, "xhigh": 20000, "max": 24000}


def parse_variant(v: str, models=None):
    """'model' or 'model:effort' -> (model_key, thinking_budget|None,
    effort|None, label). Rejects an effort the model can't take."""
    model, _, effort = v.partition(":")
    model = model.strip()
    effort = effort.strip().lower()
    if effort == "med":
        effort = "medium"
    if effort and effort not in EFFORT:
        raise SystemExit(f"Unknown thinking effort '{effort}' in variant '{v}'. "
                         f"Choose from: {', '.join(EFFORT)}")
    label = f"{model}-{effort}" if effort else model
    if not effort:
        return model, None, None, label
    spec = (models or Config().models).get(model)
    reasoning = spec.reasoning if spec else ""
    if reasoning == "budget":
        return model, EFFORT[effort], None, label
    if reasoning in ("adaptive", "reasoning_effort"):
        if effort == "off":
            raise SystemExit(f"Variant '{v}': {model} cannot turn reasoning off; "
                             "use its lowest effort instead.")
        if spec.efforts and effort not in spec.efforts:
            raise SystemExit(f"Variant '{v}': {model} accepts effort "
                             f"{', '.join(spec.efforts)}.")
        return model, None, effort, label
    raise SystemExit(f"Variant '{v}': {model} has no effort control wired; "
                     "run it without ':effort'.")


def _run_one(pdf: str, model: str, budget, effort, label: str, out: str,
             handbook, chapters, rate_all: bool, quiet: bool) -> dict:
    """Evaluate one (paper, variant) and save it. Returns a small summary.

    With ``quiet`` (parallel workers) the checkers' console chatter is
    captured instead of printed, so the terminal shows one line per paper;
    the captured tail is returned only when the run errors.
    """
    import contextlib
    import io
    import traceback

    pdf_path = Path(pdf)
    stem = f"{pdf_path.stem}__{label}"
    buf = io.StringIO()
    ctx = (contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext())
    summary = {"stem": stem, "paper": pdf_path.name, "label": label}
    with ctx:
        try:
            overrides = {"model": model}
            if budget is not None:
                overrides["thinking_budget"] = budget
            if effort is not None:
                overrides["effort"] = effort
            config = Config.from_env(**overrides)
            result, check_results, _ = Evaluator(config=config).run(
                str(pdf_path), handbook_path=handbook, chapters=chapters)
            result.save(str(Path(out) / f"{stem}.eval.json"))
            write_rating_csv(check_results, str(Path(out) / f"{stem}.ratings.csv"),
                             include_pass=rate_all,
                             metadata={"paper": pdf_path.name, "variant": label,
                                       "model": result.model_used,
                                       "model_id": result.run_info.get("model_id", "")})
        except Exception as e:  # keep going across variants/papers
            summary["error"] = f"{type(e).__name__}: {e}"
            if quiet:
                summary["tail"] = (buf.getvalue()[-2000:] + "\n" + traceback.format_exc())[-3000:]
            return summary
    calls = result.run_info.get("calls", {})
    scores = result.scores or {}
    summary.update({
        "scores": {k: (scores.get(k) or {}).get("grade") for k in ("compliance", "quality", "deep")},
        "cost": calls.get("cost_usd"),
        "complete": calls.get("complete", True),
        "lost": len(calls.get("failed_passes", [])),
        "errors": calls.get("errors", 0),
        "retries": calls.get("retries", 0),
        "secs": result.duration_seconds,
    })
    return summary


def _fmt(s: dict) -> str:
    if s.get("error"):
        return f"{s['stem']}: ERROR {s['error']}"
    sc = s["scores"]
    parts = " / ".join(f"{k[0].upper()} {'n/a' if v is None else round(v)}"
                       for k, v in sc.items())
    cost = s.get("cost")
    line = (f"{s['stem']}: {parts}  |  {s.get('secs', 0):.0f}s"
            + (f"  ${cost:.3f}" if cost is not None else ""))
    if s.get("retries"):
        line += f"  ({s['retries']} retries)"
    if not s.get("complete", True):
        line += f"  ** INCOMPLETE: {s['lost']} pass(es) lost **"
    return line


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
    ap.add_argument("--exclude", nargs="*", default=["ProQuestDocuments*"],
                    help="File-name globs to skip (default: ProQuest export files).")
    ap.add_argument("--workers", type=int, default=1,
                    help="Papers evaluated in parallel (default 1 = full console output; "
                         ">1 prints one line per finished paper).")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip (paper, variant) pairs whose .eval.json already exists "
                         "-- resumes an interrupted bulk run.")
    args = ap.parse_args(argv)

    path = Path(args.path)
    pdfs = [path] if path.suffix.lower() == ".pdf" else sorted(path.glob("*.pdf"))
    excluded = [p for p in pdfs if any(p.match(g) for g in (args.exclude or []))]
    pdfs = [p for p in pdfs if p not in excluded]
    if excluded:
        print(f"Excluded {len(excluded)} file(s): {', '.join(p.name for p in excluded)}")
    if args.limit:
        pdfs = pdfs[: args.limit]
    if not pdfs:
        print(f"No PDFs found at {path}")
        sys.exit(1)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    available = get_available_providers()
    variants = [parse_variant(v) for v in args.variants]
    runnable = [(m, b, e, lab) for (m, b, e, lab) in variants if available.get(m)]
    skipped = [lab for (m, b, e, lab) in variants if not available.get(m)]
    if skipped:
        print(f"Skipping (no API key / unknown model): {', '.join(skipped)}")
    if not runnable:
        print("No runnable variants. Set the relevant API keys in .env and retry.")
        sys.exit(1)

    jobs = [(str(pdf), m, b, e, lab) for pdf in pdfs for (m, b, e, lab) in runnable]
    if args.skip_existing:
        before = len(jobs)
        jobs = [j for j in jobs
                if not (out / f"{Path(j[0]).stem}__{j[4]}.eval.json").exists()]
        if before - len(jobs):
            print(f"Skipping {before - len(jobs)} already-finished evaluation(s).")
    print(f"{len(pdfs)} paper(s) x {len(runnable)} variant(s) -> {len(jobs)} evaluation(s) "
          f"to run, {args.workers} at a time\n")

    totals = {}                         # label -> [cost_usd, runs, incomplete, errors]

    def tally(s):
        t = totals.setdefault(s["label"], [0.0, 0, 0, 0])
        if s.get("error"):
            t[3] += 1
            return
        t[0] += s.get("cost") or 0.0
        t[1] += 1
        t[2] += 0 if s.get("complete", True) else 1

    common = (str(out), args.handbook, args.chapters, not args.no_rate_all)
    if args.workers <= 1:
        for pdf, m, b, e, lab in jobs:
            print(f"{'#' * 70}\n# {Path(pdf).name}  |  variant: {lab}\n{'#' * 70}")
            s = _run_one(pdf, m, b, e, lab, *common, quiet=False)
            tally(s)
            print(f"  -> {_fmt(s)}\n")
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_run_one, pdf, m, b, e, lab, *common, quiet=True)
                       for pdf, m, b, e, lab in jobs]
            for fut in as_completed(futures):
                done += 1
                try:
                    s = fut.result()
                except Exception as e:  # worker crashed outright
                    s = {"stem": "?", "label": "?", "error": f"worker crashed: {e}"}
                tally(s)
                print(f"[{done}/{len(jobs)}] {_fmt(s)}", flush=True)
                if s.get("tail"):
                    print("    " + s["tail"].strip().replace("\n", "\n    "), flush=True)

    if totals:
        print("\nSpend by variant (USD, from recorded token usage):")
        for label, (cost, runs, bad, errs) in totals.items():
            print(f"  {label:<22} ${cost:8.2f} over {runs} run(s)"
                  + (f"   {bad} INCOMPLETE" if bad else "")
                  + (f"   {errs} ERRORED" if errs else ""))
        print(f"Project a full study with:  python scripts/estimate_cost.py -i {out}")
    print(f"Build the analysis workbook with:  python scripts/build_review_workbook.py -i {out}")
    print(f"Compare variants with:  python scripts/build_divergence.py -i {out}")


if __name__ == "__main__":
    main()
