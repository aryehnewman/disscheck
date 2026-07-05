"""
General quality + committee-review checker.

Runs two LLM passes over each chapter, plus one whole-document pass:
  1. Quality aspects: grammar, missing citations, clarity, scholarly quality,
     contradictions, style/formatting, and paragraph structure.
  2. Committee review: a committee-chair evaluation (calibrated to a typical
     doctoral program, not an elite one) of contribution, methodology,
     literature, argumentation, writing, and depth, plus an overall verdict.
  3. Defense-readiness review (once, over a bounded skeleton of the whole
     document): the gap/contribution bargain (is the gap clear, do the stated
     contributions answer the research questions, does filling it matter), the
     problem->questions->method->results->contribution thread, whether the
     conclusions are supported by the evidence, and whether limitations and
     validity are addressed -- ending in a holistic "would a committee pass
     this?" verdict. These are document-level relationships the per-chapter
     committee pass structurally cannot see.

All program/field/style/year specifics come from ``Config`` so nothing here is
tied to a particular dissertation or topic.
"""

from __future__ import annotations

import os
import re
import time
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

1. **Grammar Issues**: Scan the text THOROUGHLY for grammar, spelling, punctuation, and
   sentence-structure errors -- missing or wrong words, missing verbs, subject-verb
   disagreement, run-on sentences, comma errors in complex sentences, and typos. This is an
   objective mechanics check: grade it strictly at full doctoral standards, and do not
   overlook errors. List the specific errors you find.
   - PASS (80-100) ONLY if the writing is clean and professional, with at most a rare trivial slip.
   - WARN (60-79) if there are a few minor errors that do not impede meaning.
   - FAIL (below 60) if there are MULTIPLE noticeable errors, or ANY error that impedes meaning
     (e.g., missing words/verbs, several typos, repeated punctuation errors). Noticeable,
     repeated errors are a FAIL, not a WARN -- do not inflate the grade.

2. **Missing Citations**: Scan the text THOROUGHLY for factual claims, statistics, historical
   assertions, and attributions of others' findings or positions that lack a citation. In a
   doctoral dissertation, motivating claims and statistics MUST be cited. This is an objective
   check: grade it strictly at full doctoral standards. List each uncited claim that needs a source.
   - PASS (80-100) ONLY if every claim that needs a citation has one.
   - WARN (60-79) if a small number of claims lack needed citations.
   - FAIL (below 60) if there are MANY uncited claims/statistics, or if key motivating claims are
     unsupported. Judge by what is MISSING, not what is present -- "most claims are cited" is NOT a
     PASS when several still lack sources.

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
        # retry a few times (with more room on later attempts) so a transient blip
        # doesn't drop a whole chapter's quality data.
        for attempt in range(4):
            max_tok = 8000 if attempt < 2 else 12000
            result_text = self.llm.complete(system_prompt, user_prompt, temperature=0.2,
                                            max_tokens=max_tok, thinking_budget=self.config.thinking_tokens(10000))
            result = parse_json_response(result_text) if result_text else None
            if isinstance(result, dict):
                return result
            if result_text and os.environ.get("DEBUG_JSON"):
                print(f"\n[DEBUG] Quality check raw response attempt {attempt + 1} "
                      f"(first 500 chars):\n{repr(result_text[:500])}")
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))  # let a transient blip clear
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

        system_prompt = f"""You are an experienced professor in {field} serving as CHAIR of a doctoral dissertation committee at a typical (mid-tier / regional) doctoral program -- NOT an elite top-10 program.

You have:
- Years of experience supervising doctoral students to completion and serving on dissertation committees
- Standards appropriate to a sound, defensible PhD dissertation -- the level expected in a doctoral (PhD) course, not a top-tier stretch bar

Calibrate to that moderate bar. PASS work that meets normal doctoral expectations for competent, original, and rigorous scholarship. Do NOT withhold a PASS just because the work is not publishable in a top venue or would not clear an elite program; flag only genuine doctoral-level deficiencies. You are direct, rigorous, and specific, but not harsh for its own sake. Return ONLY valid JSON."""

        user_prompt = f"""You are chairing a doctoral dissertation defense at a typical (mid-tier) doctoral program in {field}.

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
As committee chair, evaluate each criterion against normal doctoral-dissertation standards. Think: "Would this meet the bar for a sound PhD at a typical university?" -- NOT "Would this pass at a top-tier program?"

1. **ORIGINALITY & CONTRIBUTION**: Genuine scholarly contribution? (PASS 80-100 / WARN 60-79 / FAIL 0-59)
2. **METHODOLOGICAL SOUNDNESS**: Rigorous and defensible? (PASS / WARN / FAIL / N/A if not applicable to this section)
3. **COMMAND OF LITERATURE**: Engages adequately with relevant scholarly literature? (PASS / WARN / FAIL)
4. **INTELLECTUAL RIGOR**: Tight, logical argumentation; claims supported? (PASS / WARN / FAIL)
5. **SCHOLARLY WRITING**: Clear, formal scholarly prose suitable for a doctoral dissertation (it need NOT be publication-ready)? (PASS / WARN / FAIL)
6. **TECHNICAL SOPHISTICATION**: Doctoral-level depth appropriate to the topic? (PASS / WARN / FAIL)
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

Judge against a typical doctoral dissertation, not an elite program. In every assessment and concern, state issues plainly and specifically, grounded in the text -- do NOT compare the work to elite/top-tier institutions and do NOT use hyperbole (e.g., "shocking", "unacceptable", "entirely unsuitable", "unbefitting an elite institution"). Be rigorous, specific, and constructive."""

        # Retry on an empty/unparseable response (same rationale as above).
        result = None
        for attempt in range(4):
            max_tok = 8000 if attempt < 2 else 12000
            result_text = self.llm.complete(system_prompt, user_prompt, temperature=0.3,
                                            max_tokens=max_tok, thinking_budget=self.config.thinking_tokens(10000))
            result = parse_json_response(result_text) if result_text else None
            if isinstance(result, dict):
                break
            if result_text and os.environ.get("DEBUG_JSON"):
                print(f"\n[DEBUG] Committee raw response attempt {attempt + 1} "
                      f"(first 500 chars):\n{repr(result_text[:500])}")
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))  # let a transient blip clear
        if not isinstance(result, dict):
            return {"error": "Failed to parse JSON response"}
        result["word_count"] = word_count
        result["citation_count"] = citation_count
        result["section_name"] = section_name
        return result

    # ------------------------------------------------------------------
    # defense-readiness pass (whole document, one call)
    # ------------------------------------------------------------------

    def _defense_source_text(self, total_cap: int = 42000) -> str:
        """Assemble a bounded skeleton of the WHOLE document for the defense
        review.

        A committee's pass/fail call rests on relationships across chapters --
        the research questions (intro), the method that answers them, the results
        that bear on them, and the contributions/limitations (conclusion) -- so
        this pass needs a slice of every chapter, not just the ends. The
        introduction and conclusion get the largest budgets (they carry the gap,
        the questions, the claimed contributions, and the limitations); middle
        chapters get a smaller slice, enough to judge whether the method fits the
        questions and the claims are backed by the results.

        Budget is allocated intro/conclusion-first so a long middle chapter can
        never starve them, then blocks are emitted in chapter order. Falls back
        to the head and tail of the raw text if chapter detection finds nothing.
        """
        nums = sorted(self.chapter_titles) or [1, 2, 3, 4, 5]
        first, last = nums[0], nums[-1]

        def _note_and_budget(n: int):
            if n == first:
                return ("the problem, research gap, research questions, and the "
                        "contributions the work claims to make", 12000)
            if n == last:
                return ("findings restated, contributions claimed as delivered, "
                        "limitations, and conclusions", 10000)
            return ("design/execution and the results that bear on the research "
                    "questions", 5000)

        # Priority order for budget allocation: intro, then conclusion, then the
        # middle chapters in order.
        priority = [first] + ([last] if last != first else [])
        priority += [n for n in nums if n not in (first, last)]

        collected: Dict[int, tuple] = {}
        used = 0
        for n in priority:
            if used >= total_cap:
                break
            text = self._extract_chapter(n)
            if not text:
                continue
            note, budget = _note_and_budget(n)
            budget = min(budget, total_cap - used)
            snippet = text[:budget]
            used += len(snippet)
            title = self.chapter_titles.get(n) or f"Chapter {n}"
            collected[n] = (f"Chapter {n}: {title} -- {note}", snippet)

        if not collected:
            full = self.content or ""
            blocks = [("DOCUMENT OPENING", full[:14000])]
            if len(full) > 24000:
                blocks.append(("DOCUMENT CLOSING", full[-12000:]))
        else:
            blocks = [collected[n] for n in sorted(collected)]

        return "\n\n".join(f"## {label}\n---\n{text}\n---" for label, text in blocks)

    def _llm_defense_review(self, source_text: str) -> Dict:
        if not self.llm.available:
            return {}

        field = self.config.field_name

        system_prompt = f"""You are an experienced professor in {field} serving as CHAIR of a doctoral dissertation committee at a typical (mid-tier / regional) doctoral program -- NOT an elite top-10 program. Judge against normal doctoral-dissertation standards: the bar for a sound, defensible PhD, the level expected in a doctoral (PhD) course -- not a top-tier stretch bar.

This is the WHOLE-DOCUMENT pass. The per-chapter reviews already covered writing, citations, and local rigor. Your job here is the question a committee actually decides at a defense: taken as a whole, would this dissertation PASS at a typical doctoral program?

Committees at such programs fail candidates for a small set of document-level reasons, and those are what you judge:
- There is no clear research gap, or filling it does not matter.
- The stated contributions do not actually answer the research questions.
- The thread is broken: the method does not fit the questions, or the results do not address them, or the discussion does not connect back.
- The conclusions over-claim -- they reach past what the results support.
- Limitations and threats to validity are ignored or hand-waved.

Calibrate to that moderate bar: PASS a dissertation that is a competent, original, defensible PhD even if it would not clear an elite program or is not publishable in a top venue. Reserve FAIL for genuine doctoral-level deficiencies on the points above. Judge the substance, not the prose. Be rigorous, specific, and constructive. Return ONLY valid JSON."""

        user_prompt = f"""You are deciding whether this doctoral dissertation in {field} would pass its committee defense at a typical (mid-tier) doctoral program. The excerpts below are a skeleton of the whole document -- a slice of every chapter, with the introduction and conclusion given the most room.

CONTEXT:
- {self._year_note()}
- {self._pdf_artifact_note()}
- Excerpts are bounded slices, so do NOT penalize the work for content that has simply been cut for length; judge what is present.

## DISSERTATION EXCERPTS
{source_text}

## STEP 1 -- EXTRACT (do not judge yet)
- The RESEARCH QUESTIONS (or hypotheses / objectives) as the candidate states them. If none are stated explicitly, say so -- a doctoral work with no discernible research questions is a serious flaw that must drive the grades below down.
- The CLAIMED CONTRIBUTIONS the candidate says the work makes.
- An ALIGNMENT MAP: for EACH research question, which contribution or finding answers it, and whether it is fully answered, partially answered, or left unanswered.

## STEP 2 -- JUDGE these six dimensions (PASS 80-100 / WARN 60-79 / FAIL 0-59)

1. **RESEARCH GAP** -- Is the gap identified clearly and specifically, and positioned against existing literature? A vague "little research exists on X" is NOT enough.
2. **CONTRIBUTION FILLS THE GAP** -- Do the stated contributions and findings actually answer the research questions and close that gap? There should be a contribution for every question, and every contribution should trace back to a question and to evidence. Penalize unanswered questions, contributions that drifted from the questions, and contributions asserted but not evidenced.
3. **SIGNIFICANCE** -- Does filling this gap matter? Would answering these questions meaningfully advance theory, practice, or the field? Is the contribution non-trivial and doctoral in ambition?
4. **COHERENCE (GOLDEN THREAD)** -- Do problem -> research questions -> method -> results -> discussion -> contribution connect into one line of argument? Is the methodology appropriate for answering the questions, and do the results actually address them?
5. **CLAIMS SUPPORTED BY EVIDENCE** -- Are the conclusions backed by the results as presented, without over-claiming or generalizing past the data/scope?
6. **LIMITATIONS & VALIDITY** -- Are threats to validity and the study's limitations honestly identified and addressed, rather than ignored or hand-waved?

## STEP 3 -- OVERALL DEFENSE CALL
- Give a holistic verdict: would a committee pass this at defense as-is? (PASS = defensible now / REVISE = defensible after revisions / FAIL = not defensible).
- List the toughest questions this committee would likely ask at the defense -- the ones the candidate must be ready for.

## RESPOND WITH THIS JSON ONLY:
{{
  "research_questions": ["Verbatim or closely paraphrased research question", "..."],
  "stated_contributions": ["A contribution the candidate claims", "..."],
  "alignment_map": [
    {{"research_question": "The question", "addressed_by": "The contribution/finding that answers it, or 'NONE'", "status": "answered or partial or unanswered"}}
  ],
  "research_gap": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "...", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty"}},
  "contribution_fills_gap": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "...", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty"}},
  "contribution_significance": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "...", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty"}},
  "coherence": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "...", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty"}},
  "evidence_support": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "...", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty"}},
  "limitations_validity": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "...", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty"}},
  "defense_verdict": {{"status": "PASS or REVISE or FAIL", "overall_grade": 0-100, "chair_statement": "2-4 sentences on whether this passes a defense and why", "likely_committee_questions": ["A hard question the committee would ask", "..."]}}
}}

Judge against a typical doctoral dissertation, not an elite program. In every assessment, concern, and statement, state issues plainly and specifically, grounded in the text -- do NOT compare the work to elite/top-tier institutions and do NOT use hyperbole (e.g., "shocking", "unacceptable", "entirely unsuitable"). Be rigorous, specific, and constructive."""

        # Retry on an empty/unparseable response (same rationale as the
        # quality and committee passes above).
        result = None
        for attempt in range(4):
            max_tok = 8000 if attempt < 2 else 12000
            result_text = self.llm.complete(system_prompt, user_prompt, temperature=0.3,
                                            max_tokens=max_tok, thinking_budget=self.config.thinking_tokens(10000))
            result = parse_json_response(result_text) if result_text else None
            if isinstance(result, dict):
                break
            if result_text and os.environ.get("DEBUG_JSON"):
                print(f"\n[DEBUG] Defense review raw response attempt {attempt + 1} "
                      f"(first 500 chars):\n{repr(result_text[:500])}")
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))  # let a transient blip clear
        if not isinstance(result, dict):
            return {"error": "Failed to parse JSON response"}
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

        # Whole-document pass: would this pass a committee defense? Run once (not
        # per chapter) because it judges relationships across the whole document
        # -- gap vs contribution, the golden thread, evidence vs claims -- not a
        # property of any single chapter.
        if self.config.enable_defense_review:
            print(f"\n{'-' * 70}")
            print("  DEFENSE READINESS (whole-document review)")
            print(f"{'-' * 70}")
            print("  Gap | Contribution answers the questions | Significance | "
                  "Coherence | Evidence | Limitations")
            source_text = self._defense_source_text()
            if source_text.strip():
                defense_results = self._llm_defense_review(source_text)
                if defense_results and "error" not in defense_results:
                    self._emit_defense_results(defense_results)
                else:
                    print("  ⚠️  Defense-readiness review failed")
            else:
                print("  ⚠️  Could not locate document text to review")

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

    # The six scored dimensions of the whole-document defense-readiness review.
    # Rules are prefixed with this heading so scoring and the dev report group
    # them together (and apart from the per-chapter committee dimensions).
    _DEFENSE_HEADING = "Defense Readiness"
    _DEFENSE_ASPECTS = [
        ("research_gap", "Research Gap"),
        ("contribution_fills_gap", "Contribution Fills Gap"),
        ("contribution_significance", "Contribution Significance"),
        ("coherence", "Coherence (Golden Thread)"),
        ("evidence_support", "Claims Supported by Evidence"),
        ("limitations_validity", "Limitations & Validity"),
    ]

    def _emit_defense_results(self, results: dict):
        # First surface what the model extracted, so the judgment below is
        # auditable: the questions it found, the contributions claimed, and how
        # they line up.
        rqs = results.get("research_questions") or []
        contribs = results.get("stated_contributions") or []
        amap = results.get("alignment_map") or []

        if rqs:
            print("\n  Research questions found:")
            for q in rqs[:6]:
                print(f"    - {wrap_text(str(q), indent='      ')}")
        else:
            print("\n  ⚠️  No explicit research questions found in the text.")

        if contribs:
            print("\n  Claimed contributions:")
            for c in contribs[:6]:
                print(f"    - {wrap_text(str(c), indent='      ')}")

        if amap:
            print("\n  Question → contribution alignment:")
            amap_icon = {"answered": "✅", "partial": "⚠️", "unanswered": "❌"}
            for m in amap[:8]:
                if not isinstance(m, dict):
                    continue
                st = str(m.get("status", "")).lower()
                icon = amap_icon.get(st, "•")
                print(f"    {icon} {wrap_text(str(m.get('research_question', '?')), indent='      ')}")
                print(f"         → {wrap_text(str(m.get('addressed_by', '?')), indent='           ')}")

        print()
        for key, label in self._DEFENSE_ASPECTS:
            data = results.get(key)
            if not isinstance(data, dict):
                continue
            status_str = data.get("status", "UNKNOWN").upper()
            status, icon = self._parse_status(status_str)
            grade = data.get("grade")
            assessment = data.get("assessment", "No assessment")
            concerns = data.get("concerns", []) or []
            action = data.get("action", "") or ("; ".join(concerns[:2]) if concerns else "")

            grade_str = f" [{grade}]" if grade is not None else ""
            print(f"  {icon}{grade_str} {label}")
            print(f"      > {wrap_text(assessment, indent='        ')}")
            if concerns and status != Status.PASS:
                for concern in concerns[:2]:
                    print(f"        - {wrap_text(concern, indent='          ')}")
            if action and status != Status.PASS:
                print(f"      Action: {wrap_text(action, indent='        ')}")

            details = {"action": action} if action else None
            if grade is not None:
                details = {**(details or {}), "grade": grade}
            self.add_result(f"{self._DEFENSE_HEADING}: {label}",
                            status, assessment, details)

        # The holistic "would a committee pass this?" call plus the questions the
        # candidate should be ready to defend. Printed, not scored -- the six
        # dimensions above already feed the grade; this is the synthesis.
        verdict = results.get("defense_verdict")
        if isinstance(verdict, dict):
            vstatus = str(verdict.get("status", "UNKNOWN")).upper()
            vgrade = verdict.get("overall_grade")
            statement = verdict.get("chair_statement", "No statement")
            grade_str = f" [{vgrade}]" if vgrade is not None else ""
            print(f"\n  🎓 DEFENSE VERDICT:{grade_str} {vstatus}")
            print(f"      > {wrap_text(str(statement), indent='        ')}")
            questions = verdict.get("likely_committee_questions") or []
            if questions:
                print("\n  Likely committee questions to prepare for:")
                for q in questions[:6]:
                    print(f"    - {wrap_text(str(q), indent='      ')}")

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
