"""
Corpus-level analysis tables for the review workbook.

Given every paper's rows (one per check, as ``review_workbook.row_from_rating``
builds them) plus its reported scores and run accounting, these functions
return plain tables -- ``(header, rows)`` -- at three levels:

  overall      per-bucket descriptive statistics of the reported scores, their
               distribution, and how the three scores relate (Spearman)
  subcategory  per category and per individual check: grade statistics and
               PASS / WARN / FAIL / N/A rates across papers
  quality      run accounting (calls, errors, lost passes, tokens, cost) and,
               when human anchor grades are supplied, agreement with them

No third-party stats dependency: medians, quartiles and rank correlations are
computed with the standard library.
"""

from __future__ import annotations

import math
import re
import statistics
from typing import Dict, List, Optional, Sequence, Tuple

BUCKETS = ("compliance", "quality", "deep")
Table = Tuple[List[str], List[list]]

_CH_PREFIX = re.compile(r"^Chapter\s+(\d+)\b")


def _num(v) -> Optional[float]:
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def _r(v, nd=1):
    return "" if v is None else round(v, nd)


def describe(values: Sequence[float]) -> dict:
    """n, mean, sd, min, q1, median, q3, max (blank where undefined)."""
    vals = sorted(v for v in values if v is not None)
    n = len(vals)
    if not n:
        return {"n": 0}
    q1 = q3 = None
    if n >= 2:
        q1, _, q3 = statistics.quantiles(vals, n=4, method="inclusive")
    return {"n": n, "mean": statistics.mean(vals),
            "sd": statistics.stdev(vals) if n > 1 else None,
            "min": vals[0], "q1": q1, "median": statistics.median(vals),
            "q3": q3, "max": vals[-1]}


def _ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1                      # average rank for ties
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs: Sequence, ys: Sequence) -> Tuple[Optional[float], int]:
    """Spearman rho over the pairs where both values exist; (rho, n)."""
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    n = len(pairs)
    if n < 3:
        return None, n
    rx, ry = _ranks([p[0] for p in pairs]), _ranks([p[1] for p in pairs])
    mx, my = statistics.mean(rx), statistics.mean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    var = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return (cov / var if var else None), n


def band(grade: Optional[float]) -> str:
    """The reported verdict bands: FAIL < 60 · WARN 60-69 · PASS >= 70."""
    if grade is None:
        return "N/A"
    return "PASS" if grade >= 70 else "WARN" if grade >= 60 else "FAIL"


def score(paper: dict, bucket: str) -> Optional[float]:
    return _num(((paper.get("summary") or {}).get("scores") or {}).get(bucket, {}).get("grade"))


def generic_location(location: str) -> str:
    """'Chapter 3: Research Methods' -> 'Ch3' so per-chapter quality checks
    pool across papers whose chapter titles differ."""
    m = _CH_PREFIX.match(location or "")
    return f"Ch{m.group(1)}" if m else location


# ---------------------------------------------------------------------------
# Overall
# ---------------------------------------------------------------------------

def bucket_table(papers: List[dict]) -> Table:
    head = ["bucket", "papers scored", "mean", "sd", "min", "Q1", "median", "Q3", "max",
            "FAIL (<60)", "WARN (60-69)", "PASS (>=70)",
            "checks", "check PASS %", "check WARN %", "check FAIL %", "check N/A"]
    rows = []
    for b in BUCKETS:
        vals = [score(p, b) for p in papers]
        d = describe(vals)
        bands = [band(v) for v in vals if v is not None]
        checks = [r for p in papers for r in p["rows_out"] if r["bucket"] == b]
        graded = [r for r in checks if r["verdict"] != "N/A"]
        pct = lambda v: _r(100 * sum(r["verdict"] == v for r in graded) / len(graded)) \
            if graded else ""
        rows.append([b, d["n"], _r(d.get("mean")), _r(d.get("sd")), _r(d.get("min")),
                     _r(d.get("q1")), _r(d.get("median")), _r(d.get("q3")), _r(d.get("max")),
                     bands.count("FAIL"), bands.count("WARN"), bands.count("PASS"),
                     len(checks), pct("PASS"), pct("WARN"), pct("FAIL"),
                     len(checks) - len(graded)])
    return head, rows


def distribution_table(papers: List[dict], width: int = 10) -> Table:
    head = ["score range"] + list(BUCKETS)
    edges = list(range(0, 100, width))
    rows = []
    for lo in edges:
        hi = lo + width
        label = f"{lo}-{hi - 1}" if hi < 100 else f"{lo}-100"
        counts = []
        for b in BUCKETS:
            vals = [score(p, b) for p in papers]
            counts.append(sum(1 for v in vals if v is not None
                              and (lo <= v < hi or (hi >= 100 and v == 100))))
        rows.append([label] + counts)
    return head, rows


def correlation_table(papers: List[dict]) -> Table:
    cols = list(BUCKETS) + (["human"] if any(p.get("human") is not None for p in papers) else [])

    def series(name):
        return [p.get("human") if name == "human" else score(p, name) for p in papers]

    head = ["Spearman rho (n)"] + cols
    rows = []
    for a in cols:
        row = [a]
        for b in cols:
            rho, n = spearman(series(a), series(b))
            row.append("" if rho is None else f"{rho:.2f} (n={n})")
        rows.append(row)
    return head, rows


# ---------------------------------------------------------------------------
# Subcategory
# ---------------------------------------------------------------------------

def _group_stats(groups: Dict[tuple, List[dict]], key_cols: List[str]) -> Table:
    head = key_cols + ["checks", "papers", "mean grade", "sd", "min", "median", "max",
                       "PASS %", "WARN %", "FAIL %", "N/A"]
    rows = []
    for key, items in groups.items():
        graded = [r for r in items if r["verdict"] != "N/A"]
        grades = [_num(r["grade"]) for r in graded]
        d = describe(grades)
        pct = lambda v: _r(100 * sum(r["verdict"] == v for r in graded) / len(graded)) \
            if graded else ""
        rows.append(list(key) + [len(items), len({r["_paper"] for r in items}),
                                 _r(d.get("mean")), _r(d.get("sd")), _r(d.get("min")),
                                 _r(d.get("median")), _r(d.get("max")),
                                 pct("PASS"), pct("WARN"), pct("FAIL"),
                                 len(items) - len(graded)])
    # Bucket order, then weakest first inside a bucket.
    order = {b: i for i, b in enumerate(BUCKETS)}
    rows.sort(key=lambda r: (order.get(r[0], 9), r[len(key_cols) + 2]
                             if r[len(key_cols) + 2] != "" else 999))
    return head, rows


def category_table(papers: List[dict]) -> Table:
    """Compliance is one category in the tool, so it is split by chapter here
    ("Compliance · Ch2"); every other category is already a subcategory."""
    groups: Dict[tuple, List[dict]] = {}
    for p in papers:
        for r in p["rows_out"]:
            cat = r["category"]
            if cat == "Compliance":
                chapter = (r["location"] or "").split(" / ")[0]
                cat = f"Compliance · {chapter}" if chapter else cat
            groups.setdefault((r["bucket"], cat), []).append(r)
    return _group_stats(groups, ["bucket", "category"])


def check_table(papers: List[dict]) -> Table:
    groups: Dict[tuple, List[dict]] = {}
    for p in papers:
        for r in p["rows_out"]:
            key = (r["bucket"], r["category"], generic_location(r["location"]), r["check"])
            groups.setdefault(key, []).append(r)
    return _group_stats(groups, ["bucket", "category", "location", "check"])


# ---------------------------------------------------------------------------
# Quality of the run / agreement
# ---------------------------------------------------------------------------

def accounting_table(papers: List[dict]) -> Table:
    head = ["paper", "variant", "set", "model_id", "effort", "calls", "errors", "refusals",
            "truncated", "retries", "input tokens", "output tokens", "cost USD",
            "complete", "lost passes", "seconds", "chapter split problems"]
    rows, tot = [], [0] * 7
    for p in papers:
        info = p.get("run_info") or {}
        c = info.get("calls") or {}
        vals = [c.get(k, 0) or 0 for k in ("calls", "errors", "refusals", "truncated",
                                          "retries", "input_tokens", "output_tokens")]
        tot = [a + b for a, b in zip(tot, vals)]
        rows.append([p["paper"], p.get("variant", ""), p.get("set", ""),
                     info.get("model_id", ""), info.get("effort") or "", *vals,
                     c.get("cost_usd", ""), "" if not c else ("yes" if c.get("complete") else "NO"),
                     "; ".join(c.get("failed_passes", [])),
                     (p.get("summary") or {}).get("duration_seconds", ""),
                     "; ".join((info.get("chapter_split") or {}).get("problems", []))])
    costs = [_num(r[12]) for r in rows]
    known = [c for c in costs if c is not None]
    rows.append(["TOTAL", "", "", "", "", *tot,
                 round(sum(known), 4) if known else "",
                 f"{sum(r[13] == 'NO' for r in rows)} incomplete", "", "",
                 f"{sum(bool(r[16]) for r in rows)} with split problems"])
    return head, rows


def anchor_table(papers: List[dict]) -> Table:
    """Tool scores vs the human anchor grades, plus pairwise ordering agreement
    (does the tool rank each pair of anchored papers the way the human did?)."""
    anchored = [p for p in papers if p.get("human") is not None]
    head = ["paper", "human grade"] + list(BUCKETS) + ["deep - human"]
    rows = []
    for p in sorted(anchored, key=lambda p: -p["human"]):
        deep = score(p, "deep")
        rows.append([p["paper"], p["human"]] + [_r(score(p, b)) for b in BUCKETS]
                    + [_r(deep - p["human"]) if deep is not None else ""])
    if len(anchored) >= 2:
        rows.append([])
        for b in BUCKETS:
            agree = total = 0
            for i in range(len(anchored)):
                for j in range(i + 1, len(anchored)):
                    a, c = anchored[i], anchored[j]
                    sa, sc = score(a, b), score(c, b)
                    if sa is None or sc is None or a["human"] == c["human"]:
                        continue
                    total += 1
                    agree += (sa - sc) * (a["human"] - c["human"]) > 0
            rho, n = spearman([p["human"] for p in anchored], [score(p, b) for p in anchored])
            diffs = [abs(score(p, b) - p["human"]) for p in anchored if score(p, b) is not None]
            rows.append([f"{b}: pairs ordered like human", f"{agree}/{total}",
                         "Spearman", "" if rho is None else round(rho, 2),
                         "MAE", _r(statistics.mean(diffs)) if diffs else ""])
    return head, rows
