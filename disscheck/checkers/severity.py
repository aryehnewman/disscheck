"""
Severity classification: grade the criticism, not the paper.

The finding texts are reliable ("the feedback is right") but the numeric
grades the reviewing LLM attaches to them are not ("the grading is wrong"):
on the pilot corpus the most common check grade was a perfect 100, and 27% of
findings whose own text described a fatal defect still graded >= 60. Absolute
number-picking is where LLM judges are weakest; classification is where they
are strong.

So grading is split in two:
  1. A classifier pass reads ONLY each finding's text -- never the paper and
     never the original grade -- and labels the defect it describes:
     fatal / major / minor / cosmetic / none.
  2. A fixed, transparent table maps severity -> grade. The table's constants
     are the ONLY tunable numbers, refittable against ground-truth anchors --
     instead of a thousand opaque per-check number choices.

The gap between the reviewer's own grade and the mapped grade is itself a
measured statistic (per-model leniency bias).
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

from .base import parse_json_response

SEVERITY_LEVELS = ("fatal", "major", "minor", "cosmetic", "none")

# Severity -> grade. Placed at the center of the band each severity implies
# (per-check bands: PASS 80-100 / WARN 60-79 / FAIL < 60). Explicitly fitted
# constants -- refit against anchor ratings, do not hand-tune per paper.
SEVERITY_GRADES: Dict[str, float] = {
    "fatal":    15.0,
    "major":    40.0,
    "minor":    65.0,
    "cosmetic": 85.0,
    "none":     95.0,
}

_RUBRIC = """Classify the severity of the defect EACH finding describes. Judge ONLY what
the finding's text asserts -- you have not read the dissertation, and you must
not guess beyond the words in front of you.

SEVERITY LEVELS:
- fatal    : the finding says the subject of the check cannot stand -- a method
             that cannot work as described, a required element that is entirely
             absent, a conclusion the finding says is unsupported at its core,
             validity that does not survive. Words like "impossible",
             "invalidates", "no evidence", "fundamentally flawed" (as the
             finding's actual claim, not a hedge).
- major    : the finding describes a substantive defect that materially weakens
             the subject -- something a committee would require fixed before
             defense (missing justification for a core choice, overclaimed
             results, undefined central construct, misused statistical method).
- minor    : a real but limited defect -- fixable with modest, local edits and
             not threatening any conclusion (a missing citation for a
             peripheral claim, a locally unclear passage, a small structural
             omission).
- cosmetic : polish only -- wording, formatting, style, redundancy. No
             substantive impact.
- none     : the finding describes NO defect: it is a clean pass, praise, or a
             neutral observation.

DECISION RULES:
- Classify the WORST defect the text describes, if it describes several.
- A finding that praises first and then raises a substantive defect is judged
  by the defect, not the praise.
- Hedged possibilities ("could be clearer", "might benefit") without an
  asserted defect are cosmetic.
- Do not infer defects the text does not state; do not soften defects it does.
"""


def classification_prompt(items: List[Dict]) -> str:
    """items: [{"id": ..., "check": ..., "text": ...}] -> user prompt."""
    lines = [_RUBRIC, "## FINDINGS TO CLASSIFY\n"]
    for it in items:
        lines.append(f"[{it['id']}] ({it['check']}) {it['text']}\n")
    lines.append(
        '## RESPOND WITH ONLY THIS JSON:\n'
        '[{"id": "<id exactly as given>", "severity": "fatal|major|minor|cosmetic|none"}, ...]\n'
        "One entry per finding, in the same order."
    )
    return "\n".join(lines)


SYSTEM_PROMPT = (
    "You are a severity classifier for dissertation-review findings. You see "
    "ONLY the reviewer's finding text -- never the dissertation itself and "
    "never the reviewer's numeric grade. Classify what each finding asserts. "
    "Return ONLY a valid JSON array."
)


def classify_findings(items: List[Dict], llm, batch_size: int = 25,
                      max_retries: int = 3) -> Dict[str, str]:
    """Classify finding texts -> {id: severity} via batched LLM calls.

    ``llm`` is an ``LLMProvider``. Items whose ids never come back (after
    retries) are simply absent from the result -- callers keep the original
    grade for those rather than inventing one.
    """
    out: Dict[str, str] = {}
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        wanted = {str(it["id"]) for it in chunk}
        prompt = classification_prompt(chunk)
        for attempt in range(max_retries):
            text = llm.complete(SYSTEM_PROMPT, prompt, temperature=0.1,
                                max_tokens=4000)
            parsed = parse_json_response(text) if text else None
            if isinstance(parsed, dict):        # tolerate a single-object reply
                parsed = [parsed]
            if isinstance(parsed, list):
                got = 0
                for entry in parsed:
                    if not isinstance(entry, dict):
                        continue
                    fid = str(entry.get("id", "")).strip()
                    sev = str(entry.get("severity", "")).strip().lower()
                    if fid in wanted and sev in SEVERITY_LEVELS:
                        out[fid] = sev
                        got += 1
                if got >= len(chunk) * 0.8:      # good-enough batch
                    break
    return out


def mapped_grade(severity: Optional[str]) -> Optional[float]:
    """The deterministic grade for a severity label (None if unknown)."""
    return SEVERITY_GRADES.get(severity) if severity else None
