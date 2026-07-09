"""
Human-rating export.

Turns a run's feedback items into a rating sheet so faculty or students can
score each item's usefulness, accuracy, and actionability. This is the data
collection instrument for studies of whether LLM feedback is valuable.

Each feedback item gets:
  - a stable per-run id (F0001, F0002, ...)
  - a content hash (so the same finding can be matched across runs/raters)
  - the original status / grade / message / action
  - blank columns for the rater to fill in

Outputs CSV (for spreadsheets / inter-rater analysis) and/or JSON.
"""

from __future__ import annotations

import csv
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Optional

from ..checkers.base import CheckResult, Status


# Columns the human rater fills in. Kept separate so analysis code can find them.
RATER_COLUMNS = [
    "accurate_yes_no",   # is the finding factually correct?
    "actionable_yes_no", # could a student act on it as written?
    "would_address",     # would you actually make this change? (Y/N)
    "rater_notes",
]

ITEM_COLUMNS = [
    "item_id", "content_hash", "chapter", "category",
    "rule", "status", "grade", "message", "action", "evidence",
    "model", "requirements_source",
]


def _content_hash(rule: str, message: str) -> str:
    h = hashlib.sha256(f"{rule}␟{message}".encode("utf-8")).hexdigest()
    return h[:12]


def build_feedback_items(check_results: List[CheckResult],
                         include_pass: bool = False) -> List[Dict]:
    """Flatten check results into rating-sheet rows.

    By default only WARN/FAIL items are included (the actionable feedback). Set
    ``include_pass=True`` to also let raters audit PASS judgments.
    """
    items: List[Dict] = []
    seq = 0
    for r in check_results:
        if not include_pass and r.status == Status.PASS:
            continue
        seq += 1
        details = r.details or {}
        items.append({
            "item_id": f"F{seq:04d}",
            "content_hash": _content_hash(r.rule, r.message or ""),
            "chapter": _chapter_label(r),
            "category": r.category,
            "rule": r.rule,
            "status": r.status.value,
            "grade": details.get("grade", ""),
            "message": r.message or "",
            "action": details.get("action", ""),
            "evidence": details.get("evidence", ""),
            "model": details.get("model", ""),
            "requirements_source": details.get("source", ""),
        })
    return items


def _chapter_label(r: CheckResult) -> str:
    import re
    m = re.search(r"Chapter\s*(\d+)", r.category) or re.search(r"\bCh(\d+)\b", r.rule)
    return f"Chapter {m.group(1)}" if m else (r.category or "Other")


def write_rating_csv(check_results: List[CheckResult], path: str,
                     include_pass: bool = False,
                     metadata: Optional[Dict] = None) -> str:
    """Write a CSV rating sheet. Returns the path written."""
    items = build_feedback_items(check_results, include_pass=include_pass)
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # Optional metadata banner as comment rows (skipped by most parsers via '#').
        if metadata:
            for k, v in metadata.items():
                writer.writerow([f"# {k}", v])
        writer.writerow(ITEM_COLUMNS + RATER_COLUMNS)
        for item in items:
            row = [item[c] for c in ITEM_COLUMNS] + ["" for _ in RATER_COLUMNS]
            writer.writerow(row)

    print(f"  Rating sheet written: {path} ({len(items)} feedback items)")
    return path


def write_rating_json(check_results: List[CheckResult], path: str,
                      include_pass: bool = False,
                      metadata: Optional[Dict] = None) -> str:
    """Write a JSON rating form. Returns the path written."""
    items = build_feedback_items(check_results, include_pass=include_pass)
    for item in items:
        item["ratings"] = {col: None for col in RATER_COLUMNS}
    payload = {"metadata": metadata or {}, "rater_columns": RATER_COLUMNS, "items": items}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"  Rating form written: {path} ({len(items)} feedback items)")
    return path
