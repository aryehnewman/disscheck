"""
Inline-HTML results dashboard (for notebooks).

``render_dashboard_html`` turns an EvaluationResult + its CheckResults into a
self-contained HTML fragment — a test-runner-style report: three score tiles,
one row per area with a strip of status squares (one per check, hover for
detail, expand for the failures), and a "focus first" list. Inline styles
only, no external assets, no scripts — renders in Colab, Jupyter, and VS Code.

Status colors are the validated status palette (good/warning/critical) and are
always paired with a glyph + label, never color alone. The dashboard pins its
own light surface so it stays readable on dark notebook themes.
"""

from __future__ import annotations

import html
import re
from typing import Dict, List, Tuple

from ..checkers.base import CheckResult, Status

# Validated status palette (icon + label always accompany the color).
_C = {
    "PASS": "#0ca30c", "WARNING": "#fab219", "FAIL": "#d03b3b", "N/A": "#c7c7c5",
    "ink": "#1a1a19", "muted": "#61615f", "line": "#e3e3e1", "track": "#efefed",
    "surface": "#ffffff", "card": "#fafaf9",
}
_GLYPH = {"PASS": "✓", "WARNING": "!", "FAIL": "✗", "N/A": "–"}
_BAND = [(70, "PASS"), (60, "WARNING"), (0, "FAIL")]


def _band(grade) -> str:
    if grade is None:
        return "N/A"
    for cut, name in _BAND:
        if grade >= cut:
            return name
    return "FAIL"


def _area_of(r: CheckResult) -> Tuple[int, str]:
    """(sort_key, area label) for one check."""
    if r.category != "Quality":                       # compliance: category is the chapter
        m = re.search(r"Chapter\s*(\d+)", r.category)
        n = int(m.group(1)) if m else 0
        return (n, r.category.title() if r.category.islower() else r.category)
    if r.rule.startswith("Defense Readiness:"):
        return (90, "Whole document — defense readiness")
    if r.rule.startswith("Research Rigor:"):
        return (91, "Whole document — research rigor")
    m = re.match(r"(Chapter\s*(\d+)[^:]*)", r.rule)   # per-chapter quality/committee
    if m:
        return (int(m.group(2)), m.group(1).strip())
    return (80, "Other checks")


def _check_name(r: CheckResult) -> str:
    return r.rule.rsplit(":", 1)[-1].split(" - ")[-1].strip()


def _grade(r: CheckResult):
    return (r.details or {}).get("grade")


def _tile(label: str, grade, status: str) -> str:
    color = _C.get(status, _C["muted"])
    g = f"{grade:.0f}" if grade is not None else "–"
    band = {"PASS": "PASS", "WARNING": "WARN", "FAIL": "FAIL"}.get(status, "N/A")
    return (
        f'<div style="flex:1;min-width:130px;background:{_C["card"]};'
        f'border:1px solid {_C["line"]};border-radius:8px;padding:14px 16px;">'
        f'<div style="font-size:12px;color:{_C["muted"]};text-transform:uppercase;'
        f'letter-spacing:.04em;">{html.escape(label)}</div>'
        f'<div style="font-size:34px;font-weight:700;color:{_C["ink"]};'
        f'line-height:1.2;">{g}<span style="font-size:14px;font-weight:400;'
        f'color:{_C["muted"]};"> /100</span></div>'
        f'<div style="display:inline-block;margin-top:4px;padding:1px 8px;'
        f'border-radius:10px;font-size:12px;font-weight:600;color:#fff;'
        f'background:{color};">{_GLYPH.get(status, "")} {band}</div></div>'
    )


def render_dashboard_html(result, check_results: List[CheckResult]) -> str:
    """Return the dashboard as one self-contained HTML fragment."""
    scores = result.scores or {}

    # ---- group checks into areas, preserving encounter order within each
    areas: Dict[Tuple[int, str], List[CheckResult]] = {}
    for r in check_results:
        areas.setdefault(_area_of(r), []).append(r)

    # ---- score tiles
    tiles = []
    for key, label in (("compliance", "Compliance"), ("quality", "Writing quality"),
                       ("deep", "Deep review")):
        s = scores.get(key, {})
        g = s.get("grade")
        tiles.append(_tile(label, g, _band(g)))
    tiles_html = ('<div style="display:flex;gap:10px;flex-wrap:wrap;">'
                  + "".join(tiles) + "</div>")

    # ---- legend (icon + label, never color alone)
    legend = "".join(
        f'<span style="margin-right:14px;"><span style="display:inline-block;'
        f'width:10px;height:10px;border-radius:2px;background:{_C[s]};'
        f'margin-right:5px;"></span>{_GLYPH[s]} {lbl}</span>'
        for s, lbl in (("PASS", "pass"), ("WARNING", "needs attention"),
                       ("FAIL", "fix required"), ("N/A", "not applicable")))
    legend_html = (f'<div style="font-size:12px;color:{_C["muted"]};'
                   f'margin:10px 0 4px;">{legend}</div>')

    # ---- one row per area: counts, mean-grade bar, square strip, failures
    rows = []
    for (order, label), checks in sorted(areas.items(), key=lambda kv: kv[0]):
        graded = [_grade(r) for r in checks if _grade(r) is not None]
        mean = sum(graded) / len(graded) if graded else None
        band = _band(mean)
        n = {s: sum(1 for r in checks if r.status == st)
             for s, st in (("PASS", Status.PASS), ("WARNING", Status.WARNING),
                           ("FAIL", Status.FAIL))}

        squares = "".join(
            f'<span title="{html.escape(_check_name(r))} — '
            f'{(str(int(_grade(r))) + "/100") if _grade(r) is not None else r.status.value}'
            f'{": " + html.escape((r.message or "")[:160]) if r.message else ""}" '
            f'style="display:inline-block;width:11px;height:11px;margin:0 2px 2px 0;'
            f'border-radius:2px;background:{_C.get(r.status.value, _C["N/A"])};'
            f'opacity:{"0.45" if r.status == Status.NA else "1"};"></span>'
            for r in checks)

        mean_str = f"{mean:.0f}" if mean is not None else "–"
        bar = (
            f'<div style="background:{_C["track"]};border-radius:4px;height:8px;'
            f'width:120px;display:inline-block;vertical-align:middle;">'
            f'<div style="width:{(mean or 0):.0f}%;max-width:100%;height:8px;'
            f'border-radius:4px;background:{_C.get(band, _C["N/A"])};"></div></div>'
            f'<span style="font-size:12px;color:{_C["ink"]};font-weight:600;'
            f'margin-left:8px;">{mean_str}</span>')

        fails = [r for r in checks if r.status in (Status.FAIL, Status.WARNING)]
        fail_items = "".join(
            f'<li style="margin:4px 0;color:{_C["ink"]};">'
            f'<span style="color:{_C.get(r.status.value)};font-weight:700;">'
            f'{_GLYPH.get(r.status.value)}</span> '
            f'<b>{html.escape(_check_name(r))}</b>'
            f'{f" [{int(_grade(r))}]" if _grade(r) is not None else ""}'
            f' — {html.escape(((r.details or {}).get("action") or r.message or "")[:220])}</li>'
            for r in sorted(fails, key=lambda r: _grade(r) if _grade(r) is not None else 0))
        details = (
            f'<details style="margin-top:4px;"><summary style="cursor:pointer;'
            f'font-size:12px;color:{_C["muted"]};">show {len(fails)} item(s) to fix</summary>'
            f'<ul style="margin:6px 0 2px;padding-left:18px;font-size:13px;">'
            f'{fail_items}</ul></details>' if fails else "")

        counts = (f'<span style="font-size:12px;color:{_C["muted"]};">'
                  f'✓ {n["PASS"]} · ! {n["WARNING"]} · ✗ {n["FAIL"]}</span>')
        rows.append(
            f'<div style="padding:10px 0;border-bottom:1px solid {_C["line"]};">'
            f'<div style="display:flex;justify-content:space-between;gap:12px;'
            f'flex-wrap:wrap;align-items:center;">'
            f'<div style="min-width:220px;font-weight:600;color:{_C["ink"]};">'
            f'{html.escape(label)}</div><div>{bar}</div><div>{counts}</div></div>'
            f'<div style="margin-top:6px;line-height:1;">{squares}</div>{details}</div>')

    # ---- focus-first: lowest-graded failing checks with their action
    focus = sorted((r for r in check_results
                    if r.status == Status.FAIL and _grade(r) is not None),
                   key=_grade)[:6]
    focus_html = "".join(
        f'<li style="margin:6px 0;"><b>{html.escape(_check_name(r))}</b> '
        f'<span style="color:{_C["muted"]};">({html.escape(_area_of(r)[1])}, '
        f'{int(_grade(r))}/100)</span><br>'
        f'<span style="color:{_C["ink"]};">'
        f'{html.escape(((r.details or {}).get("action") or r.message or "")[:260])}</span></li>'
        for r in focus)
    strengths = sorted((r for r in check_results
                        if r.status == Status.PASS and _grade(r) is not None),
                       key=_grade, reverse=True)[:5]
    strengths_html = ", ".join(
        f'{html.escape(_check_name(r))} ({int(_grade(r))})' for r in strengths)

    verdict = ""
    if getattr(result, "verdict", None):
        verdict = (f'<div style="margin-top:8px;font-size:13px;color:{_C["muted"]};">'
                   f'{html.escape(result.verdict.summary or "")}</div>')

    return (
        f'<div style="background:{_C["surface"]};color:{_C["ink"]};'
        f'border:1px solid {_C["line"]};border-radius:10px;padding:18px 20px;'
        f'max-width:880px;font-family:system-ui,-apple-system,Segoe UI,sans-serif;">'
        f'<div style="font-size:17px;font-weight:700;">📄 Dissertation review report</div>'
        f'{verdict}<div style="margin-top:12px;">{tiles_html}</div>{legend_html}'
        f'<div style="margin-top:6px;">{"".join(rows)}</div>'
        f'<div style="margin-top:14px;"><div style="font-weight:700;">'
        f'🎯 Where to focus first</div><ol style="margin:6px 0;padding-left:20px;'
        f'font-size:13px;">{focus_html or "<li>No failing checks — nice.</li>"}</ol></div>'
        f'<div style="margin-top:8px;font-size:13px;"><b>💪 Strongest areas:</b> '
        f'<span style="color:{_C["muted"]};">{strengths_html or "—"}</span></div>'
        f'</div>')


def render_trends_html(result, check_results: List[CheckResult]) -> str:
    """Trend panels: per-chapter profile by check type, and the grade
    distribution. Same inline-HTML approach as the dashboard."""
    from ..checkers.scoring import bucket_of

    def bar(mean, width=140):
        band = _band(mean)
        val = f"{mean:.0f}" if mean is not None else "-"
        fill = f'<div style="width:{(mean or 0):.0f}%;max-width:100%;height:8px;border-radius:4px;background:{_C.get(band, _C["N/A"])};"></div>'
        return (f'<span style="display:inline-block;vertical-align:middle;width:{width}px;'
                f'background:{_C["track"]};border-radius:4px;height:8px;">{fill}</span>'
                f'<span style="font-size:12px;font-weight:600;color:{_C["ink"]};margin-left:6px;">{val}</span>')

    # ---- per-chapter profile: compliance / writing / deep dims ----
    areas: Dict[Tuple[int, str], Dict[str, List[float]]] = {}
    for r in check_results:
        g = _grade(r)
        if g is None:
            continue
        key = _area_of(r)
        areas.setdefault(key, {}).setdefault(bucket_of(r), []).append(g)

    kind_label = {"compliance": "📋 Handbook", "quality": "✍️ Writing", "deep": "🔬 Deep"}
    rows = []
    for (order, label), kinds in sorted(areas.items(), key=lambda kv: kv[0]):
        cells = []
        for kind in ("compliance", "quality", "deep"):
            gs = kinds.get(kind)
            if not gs:
                continue
            mean = sum(gs) / len(gs)
            cells.append(
                f'<div style="margin:2px 0;"><span style="display:inline-block;width:92px;'
                f'font-size:12px;color:{_C["muted"]};">{kind_label[kind]} ({len(gs)})</span>'
                f'{bar(mean)}</div>')
        rows.append(
            f'<div style="padding:8px 0;border-bottom:1px solid {_C["line"]};">'
            f'<div style="font-weight:600;color:{_C["ink"]};margin-bottom:2px;">'
            f'{html.escape(label)}</div>{"".join(cells)}</div>')

    # ---- grade distribution ----
    graded = [_grade(r) for r in check_results if _grade(r) is not None]
    bins = [(90, "90-100"), (80, "80-89"), (70, "70-79"), (60, "60-69"),
            (50, "50-59"), (0, "0-49")]
    counts = []
    for lo, lbl in bins:
        hi = 101 if lo == 90 else lo + 10
        counts.append((lbl, sum(1 for g in graded if lo <= g < hi),
                       "PASS" if lo >= 70 else "WARNING" if lo >= 60 else "FAIL"))
    peak = max((n for _, n, _ in counts), default=1) or 1
    dist = "".join(
        f'<div style="margin:3px 0;"><span style="display:inline-block;width:56px;'
        f'font-size:12px;color:{_C["muted"]};">{lbl}</span>'
        f'<span style="display:inline-block;vertical-align:middle;height:10px;'
        f'width:{max(4, int(180 * n / peak))}px;border-radius:4px;'
        f'background:{_C[st]};"></span>'
        f'<span style="font-size:12px;color:{_C["ink"]};margin-left:6px;">{n}</span></div>'
        for lbl, n, st in counts)

    return (
        f'<div style="background:{_C["surface"]};color:{_C["ink"]};'
        f'border:1px solid {_C["line"]};border-radius:10px;padding:18px 20px;'
        f'max-width:880px;font-family:system-ui,-apple-system,Segoe UI,sans-serif;'
        f'margin-top:10px;">'
        f'<div style="font-size:15px;font-weight:700;">📈 Trends across the study</div>'
        f'<div style="display:flex;gap:28px;flex-wrap:wrap;margin-top:10px;">'
        f'<div style="flex:2;min-width:320px;"><div style="font-size:13px;'
        f'font-weight:600;color:{_C["muted"]};margin-bottom:4px;">Where the paper is '
        f'strong vs weak, by chapter and check type</div>{"".join(rows)}</div>'
        f'<div style="flex:1;min-width:220px;"><div style="font-size:13px;'
        f'font-weight:600;color:{_C["muted"]};margin-bottom:4px;">How the '
        f'{len(graded)} check grades are distributed</div>{dist}</div>'
        f'</div></div>')


def render_report_page(result, check_results: List[CheckResult], title: str = "") -> str:
    """The notebook's report card + trend views as one standalone HTML page,
    for the CLI (``disscheck draft.pdf --report-dir out/``)."""
    from html import escape
    heading = escape(title or "disscheck report")
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{heading}</title></head>"
            "<body style=\"margin:0;padding:24px 16px;background:#ffffff;"
            "font-family:system-ui,-apple-system,'Segoe UI',sans-serif;\">"
            "<div style=\"max-width:1100px;margin:0 auto;\">"
            f"<h1 style=\"font-size:20px;margin:0 0 16px;\">{heading}</h1>"
            + render_dashboard_html(result, check_results)
            + "<div style=\"height:24px\"></div>"
            + render_trends_html(result, check_results)
            + "</div></body></html>")
