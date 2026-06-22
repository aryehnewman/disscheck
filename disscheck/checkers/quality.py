"""
General quality + committee-review checker.

Runs two LLM passes over each chapter:
  1. Quality aspects: grammar, missing citations, clarity, scholarly quality,
     contradictions, style/formatting, and paragraph structure.
  2. Committee review: an elite-institution committee-chair evaluation of
     contribution, methodology, literature, argumentation, writing, and depth,
     plus an overall verdict.

All program/field/style/year specifics come from ``Config`` so nothing here is
tied to a particular dissertation or topic.
"""

from __future__ import annotations

import os
import re
import json
import textwrap
import datetime
from pathlib import Path
from typing import List, Dict, Optional

from .base import (
    PDFContentLoader, Status, CheckResult,
    count_words, count_citations, parse_json_response,
)
from .llm_provider import LLMProvider
from ..config import Config


def wrap_text(text: str, width: int = 70, indent: str = "         ") -> str:
    return textwrap.TextWrapper(width=width, initial_indent="", subsequent_indent=indent).fill(text)


class GeneralQualityChecker:
    """LLM-based general quality + committee review checker (reads PDF text)."""

    def __init__(self, pdf_path: str, config: Optional[Config] = None,
                 chapter_titles: Optional[Dict[int, str]] = None,
                 model: Optional[str] = None, api_key: Optional[str] = None):
        self.pdf_path = Path(pdf_path)
        self.pdf_loader = PDFContentLoader(str(pdf_path))
        self.content = self.pdf_loader.get_full_text()
        self.config = config or Config()
        self.chapter_titles = chapter_titles or {}
        self.results: List[CheckResult] = []

        self.llm = LLMProvider(model or self.config.model, self.config, api_key)
        self.model = self.llm.model_key

    @property
    def client(self):
        return self.llm.client

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def add_result(self, rule: str, status: Status, message: str, details: dict = None):
        result_details = {"model": self.model}
        if details:
            result_details.update(details)
        self.results.append(CheckResult(rule=rule, category="Quality", status=status,
                                        message=message, details=result_details))

    def _parse_status(self, status_str: str):
        status_str = status_str.upper()
        if status_str == "PASS":
            return Status.PASS, "✅"
        elif status_str == "WARN":
            return Status.WARNING, "⚠️"
        else:
            return Status.FAIL, "❌"

    def _extract_chapter(self, chapter_num: int) -> str:
        return self.pdf_loader.get_chapter_text(chapter_num)

    def _pdf_artifact_note(self) -> str:
        return (
            "This is extracted text from a compiled PDF document. PDF extraction may "
            "include artifacts such as running headers (e.g., the paper's title repeated "
            "at the top of pages), page numbers, or repeated title lines. These are NOT "
            "formatting errors in the document itself -- ignore them and focus on the body text."
        )

    def _year_note(self) -> str:
        y = self.config.year()
        return (f"The current year is {y}. Citations from {y - 1}-{y} are recent "
                f"publications, NOT future-dated.")

    # ------------------------------------------------------------------
    # quality pass
    # ------------------------------------------------------------------

    def _llm_quality_check(self, chapter_name: str, content: str,
                           previous_section_name: str = "",
                           previous_section_content: str = "") -> Optional[dict]:
        if not self.llm.available:
            return None

        style = self.config.style_guide
        field = self.config.field_name

        prev_context = ""
        if previous_section_name and previous_section_content:
            prev_context = f"""
## PREVIOUS SECTIONS FOR CONTEXT: {previous_section_name}
(These sections came before the current one. A real reader would have read all of this. Key concepts, acronyms, contributions, and definitions established here should be considered as known.)
---
{previous_section_content}
---
"""

        system_prompt = ("You are a thorough academic dissertation reviewer. Return ONLY valid "
                         "JSON with quality assessments. Be constructive and specific.")

        user_prompt = f"""You are an expert dissertation reviewer evaluating a doctoral dissertation chapter for an audience of expert reviewers in {field}.

CONTEXT:
- {self._year_note()}
- {self._pdf_artifact_note()}
{prev_context}
## SECTION UNDER REVIEW: {chapter_name}

## CONTENT:
---
{content[:15000]}
---

## EVALUATE THE FOLLOWING QUALITY ASPECTS:

1. **Grammar Issues**: Are there grammar, spelling, punctuation, or sentence-structure issues?
   - PASS if writing is professional with no significant issues
   - FAIL if there are noticeable grammar problems

2. **Missing Citations**: Are there claims or statistics that should have citations but don't?
   - PASS if all claims that need citations have them
   - FAIL if there are uncited claims that need sources

3. **Clarity**: Is the content clear and understandable for an expert reviewer in {field}?
   - PASS if such a reviewer would easily understand the content
   - FAIL if there are clarity issues that would confuse the target audience

4. **Dissertation Quality**: Does this section meet doctoral dissertation standards?
   - PASS if it meets doctoral standards (appropriate tone, depth, scholarly rigor)
   - FAIL if it reads like undergraduate work or lacks scholarly depth

5. **Contradictions**: Are there contradictions or inconsistencies within the text?
   - PASS if internally consistent
   - FAIL if there are contradictions or inconsistent terminology

6. **{style} Formatting**: Does the text follow {style} style guidelines?
   - Acronyms: first use should spell out the full term followed by the acronym in
     parentheses, e.g., "open-source intelligence (OSINT)". If you see this pattern, the
     acronym is CORRECTLY introduced -- do not flag it.
   - This section may be part of a larger chapter; domain acronyms are likely defined in
     earlier sections -- do NOT flag those as missing definitions.
   - PASS if the text follows {style} conventions
   - FAIL only for significant, clear violations (not minor stylistic preferences)

7. **Paragraph Structure**: Are paragraphs appropriately sized and structured?
   - Each paragraph should develop one idea with adequate detail (typically 4-8 sentences)
   - PASS if paragraphs are well-structured with appropriate length variety
   - FAIL if there are many overly short or excessively long paragraphs

## RESPOND WITH ONLY THIS JSON FORMAT:
{{
  "grammar": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "issues": ["..."], "summary": "Brief explanation", "action": "Action if WARN/FAIL, else empty"}},
  "citations": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "missing": ["..."], "summary": "Brief explanation", "action": "Action if WARN/FAIL, else empty"}},
  "clarity": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "issues": ["..."], "summary": "Brief explanation", "action": "Action if WARN/FAIL, else empty"}},
  "quality": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "issues": ["..."], "summary": "Brief explanation", "action": "Action if WARN/FAIL, else empty"}},
  "contradictions": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "found": ["..."], "summary": "Brief explanation", "action": "Action if WARN/FAIL, else empty"}},
  "apa7": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "issues": ["..."], "summary": "Brief explanation", "action": "Action if WARN/FAIL, else empty"}},
  "paragraph_structure": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "issues": ["..."], "summary": "Brief explanation", "action": "Action if WARN/FAIL, else empty"}}
}}

Grading scale: 80-100 PASS, 60-79 WARN, below 60 FAIL. For WARN/FAIL always include a
specific actionable "action". Be thorough but fair. Return valid JSON only."""

        # Reasoning models occasionally return an empty or unparseable response;
        # retry once so a transient blip doesn't become a hard "analysis failed".
        for attempt in range(2):
            result_text = self.llm.complete(system_prompt, user_prompt, temperature=0.2,
                                            max_tokens=8000, thinking_budget=10000)
            result = parse_json_response(result_text) if result_text else None
            if isinstance(result, dict):
                return result
            if result_text and os.environ.get("DEBUG_JSON"):
                print(f"\n[DEBUG] Quality check raw response attempt {attempt + 1} "
                      f"(first 500 chars):\n{repr(result_text[:500])}")
        return None

    # ------------------------------------------------------------------
    # committee review pass
    # ------------------------------------------------------------------

    def _llm_publication_readiness(self, section_name: str, section_content: str,
                                   previous_section_name: str = "",
                                   previous_section_content: str = "") -> Dict:
        if not self.llm.available:
            return {}

        field = self.config.field_name
        word_count = count_words(section_content)
        citation_count = count_citations(section_content)

        prev_context = ""
        if previous_section_name and previous_section_content:
            prev_context = f"""
## PREVIOUS SECTIONS FOR CONTEXT: {previous_section_name}
(These came before the current section. A real reader would know the concepts, contributions, research questions, and definitions established here. Do NOT penalize the current section for not re-stating them.)
---
{previous_section_content}
---
"""

        system_prompt = f"""You are a distinguished professor in {field} serving as CHAIR of a doctoral dissertation committee at a prestigious research university (think MIT, Stanford, CMU, or Berkeley level).

You have:
- 25+ years of experience in academia
- Supervised 40+ doctoral students to completion
- Published 200+ peer-reviewed papers
- High standards befitting an elite institution, but you are also constructive

Your role is to evaluate whether this dissertation section would pass at a top-tier program.
You are direct, rigorous, and specific, but not harsh for its own sake. Return ONLY valid JSON."""

        user_prompt = f"""You are chairing a doctoral dissertation defense at a prestigious program in {field}.

CONTEXT:
- {self._year_note()}
- {self._pdf_artifact_note()}
{prev_context}
## SECTION UNDER REVIEW: {section_name}
## STATISTICS: {word_count} words | {citation_count} citations

## CANDIDATE'S SUBMISSION:
---
{section_content[:15000]}
---

## COMMITTEE CHAIR EVALUATION
As committee chair, evaluate each criterion. Think: "Would this pass at a top-tier program?"

1. **ORIGINALITY & CONTRIBUTION**: Genuine scholarly contribution? (PASS 80-100 / WARN 60-79 / FAIL 0-59)
2. **METHODOLOGICAL SOUNDNESS**: Rigorous and defensible? (PASS / WARN / FAIL / N/A if not applicable to this section)
3. **COMMAND OF LITERATURE**: Demonstrates scholarly mastery? (PASS / WARN / FAIL)
4. **INTELLECTUAL RIGOR**: Tight, logical argumentation; claims supported? (PASS / WARN / FAIL)
5. **SCHOLARLY WRITING**: Publication-ready prose? (PASS / WARN / FAIL)
6. **TECHNICAL SOPHISTICATION**: Doctoral-level depth? (PASS / WARN / FAIL)
7. **CHAIR'S VERDICT**: Would you sign off for defense? Provide an overall grade (0-100).

## RESPOND WITH THIS JSON ONLY:
{{
  "scholarly_contribution": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "chair_assessment": "...", "strengths": ["..."], "concerns": ["..."]}},
  "methodological_rigor": {{"status": "PASS or WARN or FAIL or N/A", "grade": 0-100, "chair_assessment": "...", "strengths": [], "concerns": []}},
  "literature_integration": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "chair_assessment": "...", "strengths": [], "concerns": []}},
  "argumentation": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "chair_assessment": "...", "strengths": [], "concerns": []}},
  "writing_presentation": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "chair_assessment": "...", "strengths": [], "concerns": []}},
  "technical_depth": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "chair_assessment": "...", "strengths": [], "concerns": []}},
  "committee_verdict": {{"status": "PASS or WARN or FAIL", "overall_grade": 0-100, "chair_vote": "PASS, WARN, or FAIL", "chair_statement": "Formal statement explaining your decision", "required_before_defense": ["..."], "commendations": ["..."]}}
}}

Be rigorous, specific, and constructive."""

        # Retry once on an empty/unparseable response (same rationale as above).
        result = None
        for attempt in range(2):
            result_text = self.llm.complete(system_prompt, user_prompt, temperature=0.3,
                                            max_tokens=8000, thinking_budget=10000)
            result = parse_json_response(result_text) if result_text else None
            if isinstance(result, dict):
                break
            if result_text and os.environ.get("DEBUG_JSON"):
                print(f"\n[DEBUG] Committee raw response attempt {attempt + 1} "
                      f"(first 500 chars):\n{repr(result_text[:500])}")
        if not isinstance(result, dict):
            return {"error": "Failed to parse JSON response"}
        result["word_count"] = word_count
        result["citation_count"] = citation_count
        result["section_name"] = section_name
        return result

    # ------------------------------------------------------------------
    # entry point
    # ------------------------------------------------------------------

    def run_all_checks(self, chapters: list = None):
        print("\n" + "=" * 70)
        print("GENERAL QUALITY ANALYSIS")
        print("Grammar | Citations | Clarity | Quality | Contradictions | Style | Paragraphs")
        print("=" * 70)
        print(f"\nDocument: {self.pdf_path.name}")
        print(f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        if not self.llm.available:
            print(f"\n  ERROR: {self.llm.env_key} required. Set it and retry.")
            return self.results

        print(f"\n  LLM: {self.llm.model_id} (making all PASS/WARN/FAIL decisions)")

        if chapters is None:
            chapters = sorted(self.chapter_titles) or [1, 2, 3, 4, 5]

        for ch_num in chapters:
            chapter_name = self.chapter_titles.get(ch_num) or f"Chapter {ch_num}"
            if not chapter_name.lower().startswith("chapter"):
                chapter_name = f"Chapter {ch_num}: {chapter_name}"
            chapter_content = self._extract_chapter(ch_num)

            print(f"\n{'-' * 70}")
            print(f"  {chapter_name.upper()}")
            print(f"{'-' * 70}")

            if not chapter_content:
                print("  ⚠️  Chapter not found in document")
                continue

            word_count = count_words(chapter_content)
            print(f"  {word_count} words (~{word_count / self.config.words_per_page:.1f} pages)")
            print("  Analyzing quality (7 checks)...")

            quality_results = self._llm_quality_check(chapter_name, chapter_content)
            if quality_results:
                self._emit_quality_results(chapter_name, quality_results)
            else:
                print("  ⚠️  LLM analysis failed")
                self.add_result(f"{chapter_name}: Analysis Error", Status.WARNING, "LLM analysis failed")

            if self.config.enable_committee:
                print("\n  Running committee review (6 checks)...")
                pub_results = self._llm_publication_readiness(chapter_name, chapter_content)
                if pub_results and "error" not in pub_results:
                    self._emit_committee_results(chapter_name, pub_results)
                else:
                    print("  ⚠️  Committee review failed")

        self._print_summary()
        return self.results

    # --- result emission split out for readability ---

    _QUALITY_ASPECTS = [
        ("grammar", "Grammar", "issues"),
        ("citations", "Missing Citations", "missing"),
        ("clarity", "Clarity", "issues"),
        ("quality", "Dissertation Quality", "issues"),
        ("contradictions", "Contradictions", "found"),
        ("apa7", "Style / Formatting", "issues"),
        ("paragraph_structure", "Paragraph Structure", "issues"),
    ]

    def _emit_quality_results(self, chapter_name: str, quality_results: dict):
        print()
        for key, label, list_field in self._QUALITY_ASPECTS:
            data = quality_results.get(key, {})
            if not data:
                continue
            status_str = data.get("status", "UNKNOWN").upper()
            status, icon = self._parse_status(status_str)
            grade = data.get("grade")
            grade_str = f" [{grade}]" if grade is not None else ""
            print(f"  {icon}{grade_str} {label}")
            print(f"      > {data.get('summary', 'No details')}")
            items = data.get(list_field, [])
            if items and status != Status.PASS:
                for item in items[:3]:
                    print(f"        - {wrap_text(item, indent='          ')}")
            action = data.get("action", "")
            if action and status != Status.PASS:
                print(f"      Action: {action}")
            details = {"action": action} if action else None
            if grade is not None:
                details = {**(details or {}), "grade": grade}
            self.add_result(f"{chapter_name}: {label}", status, data.get("summary", ""), details)

    _COMMITTEE_ASPECTS = [
        ("scholarly_contribution", "Originality & Contribution"),
        ("methodological_rigor", "Methodological Soundness"),
        ("literature_integration", "Command of Literature"),
        ("argumentation", "Intellectual Rigor"),
        ("writing_presentation", "Scholarly Writing"),
        ("technical_depth", "Technical Sophistication"),
    ]

    def _emit_committee_results(self, chapter_name: str, pub_results: dict):
        for key, label in self._COMMITTEE_ASPECTS:
            if key not in pub_results:
                continue
            data = pub_results[key]
            status_str = data.get("status", "UNKNOWN").upper()
            grade = data.get("grade")
            assessment = data.get("chair_assessment", data.get("assessment", "No assessment"))
            concerns = data.get("concerns", [])

            if status_str == "N/A":
                # Not applicable to this section type; record nothing.
                print(f"  ➖ {label}")
                continue
            status, icon = self._parse_status(status_str)
            grade_str = f" [{grade}]" if grade is not None else ""
            print(f"  {icon}{grade_str} {label}")
            print(f"      > {wrap_text(assessment, indent='        ')}")
            if concerns and status == Status.FAIL:
                for concern in concerns[:2]:
                    print(f"        - {wrap_text(concern, indent='          ')}")
            action = "; ".join(concerns[:2]) if concerns else ""
            details = {"action": action} if action else None
            if grade is not None:
                details = {**(details or {}), "grade": grade}
            self.add_result(f"{chapter_name}: {label}", status, assessment, details)

        verdict = pub_results.get("committee_verdict")
        if isinstance(verdict, dict):
            verdict_status = verdict.get("status", "UNKNOWN").upper()
            overall_grade = verdict.get("overall_grade")
            chair_statement = verdict.get("chair_statement", "No statement")
            grade_str = f" [{overall_grade}]" if overall_grade else ""
            print(f"\n  🎓 CHAIR'S VERDICT:{grade_str} {verdict_status}")
            print(f"      > {wrap_text(chair_statement, indent='        ')}")

    def _print_summary(self):
        print("\n" + "=" * 70)
        print("QUALITY RESULTS")
        print("=" * 70)
        pass_count = sum(1 for r in self.results if r.status == Status.PASS)
        fail_count = sum(1 for r in self.results if r.status == Status.FAIL)
        warning_count = sum(1 for r in self.results if r.status == Status.WARNING)
        total = len(self.results)
        print(f"\n  ✅ PASSED:   {pass_count}")
        print(f"  ❌ FAILED:   {fail_count}")
        print(f"  ⚠️  WARNINGS: {warning_count}")
        print(f"\n  Total Checks: {total}")
        if total > 0:
            print(f"  Quality Rate: {(pass_count / total) * 100:.1f}%")
        if fail_count > 0:
            print("\n" + "-" * 70)
            print("QUALITY ISSUES TO ADDRESS:")
            print("-" * 70)
            for r in self.results:
                if r.status == Status.FAIL:
                    print(f"  ❌ {r.rule}")
                    print(f"     → {r.message}")
