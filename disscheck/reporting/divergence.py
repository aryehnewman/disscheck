"""
Cross-variant divergence report.

Compares several evaluation runs of the SAME paper produced by different
VARIANTS -- different models (Gemini, Claude, ChatGPT, Grok, DeepSeek, ...)
and/or thinking-effort levels (fable:high vs fable:low).

For each paper it lays out a metric x variant matrix -- overall grade,
compliance, verdict, per-chapter grades, and every quality/committee/defense
dimension score -- plus a ``spread`` column (max - min across variants, or
agree/DIFFER for the verdict). That answers the core question directly: do the
models score the paper the same, and if not, on which dimensions do they
diverge most?
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Dict

_LEADING = ["Overall grade", "Verdict", "Compliance %",
            "Compliance (bucket)", "Quality (bucket)", "Deep (bucket)"]
_CH_RE = re.compile(r"^Ch(\d+) grade$")


def _pretty(key: str) -> str:
    return key.replace("_", " ").replace(" / ", "/").strip().capitalize()


def extract_metrics(ev: dict) -> Dict[str, object]:
    """Flatten one eval.json into comparable {metric -> value}."""
    m: Dict[str, object] = {}
    m["Overall grade"] = ev.get("overall_grade")
    m["Verdict"] = (ev.get("verdict") or {}).get("status")
    cr = ev.get("overall_compliance_rate")
    m["Compliance %"] = round(cr * 100, 1) if isinstance(cr, (int, float)) else None
    for b, label in (("compliance", "Compliance (bucket)"),
                     ("quality", "Quality (bucket)"), ("deep", "Deep (bucket)")):
        m[label] = (ev.get("buckets") or {}).get(b, {}).get("grade")
    for ch in ev.get("chapters", []) or []:
        m[f"Ch{ch.get('number')} grade"] = ch.get("grade")
    for key, d in (ev.get("quality_scores") or {}).items():
        if isinstance(d, dict):
            m[_pretty(key)] = d.get("grade")
    return m


def _metric_order(per_variant: Dict[str, dict]) -> List[str]:
    names: List[str] = []
    seen = set()

    def add(n):
        if n not in seen:
            seen.add(n)
            names.append(n)

    for n in _LEADING:
        add(n)
    chapters = {k for m in per_variant.values() for k in m if _CH_RE.match(k)}
    for n in sorted(chapters, key=lambda s: int(_CH_RE.match(s).group(1))):
        add(n)
    for m in per_variant.values():          # remaining dimensions, first-seen order
        for k in m:
            if k not in _LEADING and not _CH_RE.match(k):
                add(k)
    return names


def spread(metric: str, values: list):
    """max-min across variants for numeric metrics; agree/DIFFER for the verdict."""
    present = [v for v in values if v not in (None, "")]
    if metric == "Verdict":
        return "agree" if len(set(present)) <= 1 else "DIFFER"
    nums = [v for v in present if isinstance(v, (int, float))]
    return round(max(nums) - min(nums), 1) if len(nums) >= 2 else ""


def _spread_fill(metric: str, value) -> str:
    if metric == "Verdict":
        return "FFC7CE" if value == "DIFFER" else "C6EFCE"
    if not isinstance(value, (int, float)):
        return ""
    if value <= 10:
        return "C6EFCE"        # tight agreement
    if value <= 25:
        return "FFEB9C"        # some divergence
    return "FFC7CE"            # large divergence


def build_divergence(papers: List[Dict], out_path: str) -> str:
    """papers: [{"name", "variants": {label: eval_dict}}]. Writes an xlsx."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill
    from openpyxl.utils import get_column_letter

    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill("solid", fgColor="404040")
    top = Alignment(vertical="top")
    used: set = set()

    def sheet_name(name: str) -> str:
        clean = re.sub(r"[\[\]:*?/\\]", "-", name)[:31] or "sheet"
        base, i = clean, 1
        while clean.lower() in used:
            sfx = f"~{i}"
            clean = base[:31 - len(sfx)] + sfx
            i += 1
        used.add(clean.lower())
        return clean

    wb = Workbook()

    # --- Summary tab: how much do variants disagree per paper? ---
    ws = wb.active
    ws.title = sheet_name("Summary")
    ws.append(["paper", "variants", "overall_grade_spread", "verdict_agreement"])
    for c in range(1, 5):
        ws.cell(row=1, column=c).font = header_font
        ws.cell(row=1, column=c).fill = header_fill
    for p in papers:
        variants = p["variants"]
        metrics = {lab: extract_metrics(ev) for lab, ev in variants.items()}
        grades = [m.get("Overall grade") for m in metrics.values()]
        verdicts = [m.get("Verdict") for m in metrics.values()]
        ws.append([p["name"], ", ".join(variants.keys()),
                   spread("Overall grade", grades),
                   spread("Verdict", verdicts)])
    for col, w in zip("ABCD", [30, 40, 20, 18]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"

    # --- one tab per paper: metric x variant matrix ---
    for p in papers:
        variants = p["variants"]
        metrics = {lab: extract_metrics(ev) for lab, ev in variants.items()}
        labels = list(variants.keys())
        ws = wb.create_sheet(sheet_name(p["name"]))
        header = ["metric"] + labels + ["spread"]
        ws.append(header)
        for c in range(1, len(header) + 1):
            ws.cell(row=1, column=c).font = header_font
            ws.cell(row=1, column=c).fill = header_fill

        for metric in _metric_order(metrics):
            values = [metrics[lab].get(metric) for lab in labels]
            sp = spread(metric, values)
            ws.append([metric] + [("" if v is None else v) for v in values] + [sp])
            r = ws.max_row
            for c in range(1, len(header) + 1):
                ws.cell(row=r, column=c).alignment = top
            fill = _spread_fill(metric, sp)
            if fill:
                ws.cell(row=r, column=len(header)).fill = PatternFill("solid", fgColor=fill)

        ws.column_dimensions["A"].width = 26
        for i in range(len(labels)):
            ws.column_dimensions[get_column_letter(2 + i)].width = 14
        ws.column_dimensions[get_column_letter(len(header))].width = 10
        ws.freeze_panes = "B2"

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return out_path
