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


# Explicit score anchors shared by every grading prompt. Without them the
# grades cluster on a handful of round values ({0, 50, 65, 75, 85, 95, 100} in
# the pilot corpus) -- classic LLM anchor bias -- which flattens exactly the
# floor/peak aggregates the scoring depends on.
SCORE_ANCHORS = """## SCORE ANCHORS (apply to every "grade" you output)
Use the FULL 0-100 range and interpolate between anchors; do NOT cluster on
round favorites like 50/65/75/85/95:
  0   = absent -- the aspect is missing entirely or fundamentally broken
  25  = severely deficient -- pervasive problems; this aspect needs a rewrite
  50  = deficient -- real substance attempted, but not defensible as it stands
  75  = sound -- genuine weaknesses remain, but all are clearly repairable
  90  = strong -- minor polish would fix everything you noted
  100 = exemplary -- you have no substantive improvement to suggest
Status bands: PASS 80-100 / WARN 60-79 / FAIL below 60."""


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

    _TRUNCATION_MARKER = (
        "\n\n[... MIDDLE OF THIS CHAPTER OMITTED FOR LENGTH by the evaluation tool "
        "-- this cut is NOT an error by the author. The text resumes near the END "
        "of the chapter below. Do NOT report cut-off or incomplete sentences at "
        "this boundary, and judge only the text you can actually see ...]\n\n")

    def _bounded_excerpt(self, text: str, cap: int = 15000) -> str:
        """Head+tail sample of a long chapter with an explicit omission marker.

        A bare ``text[:cap]`` slice caused two audit-confirmed error classes:
        the model blamed the AUTHOR for the mid-sentence cut the tool made, and
        it never saw late-chapter content (results tables, the summary), then
        reported it missing. Keeping the head AND the tail with a loud marker
        fixes both; cuts land on line boundaries so nothing dangles.
        """
        if len(text) <= cap:
            return text
        head_len = int(cap * 0.65)
        head = text[:head_len]
        tail = text[-(cap - head_len):]
        nl = head.rfind("\n")
        if nl > head_len * 0.5:
            head = head[:nl]
        nl = tail.find("\n")
        if 0 <= nl < len(tail) * 0.5:
            tail = tail[nl + 1:]
        return head + self._TRUNCATION_MARKER + tail

    def _pdf_artifact_note(self) -> str:
        return (
            "This is extracted text from a compiled PDF document. PDF extraction may "
            "include artifacts such as running headers (e.g., the paper's title repeated "
            "at the top of pages), page numbers, or repeated title lines. These are NOT "
            "formatting errors in the document itself -- ignore them and focus on the body text."
        )

    def _year_note(self) -> str:
        # Judge recency relative to when the paper was SUBMITTED, not to when
        # this evaluation happens to run: a 2023 dissertation citing 2021
        # sources was citing recent work. Priority: explicit config pin ->
        # detected publication year -> today's year.
        pub = self.config.current_year or self._publication_year()
        if pub:
            return (f"This dissertation was submitted in {pub}. Judge recency "
                    f"relative to {pub}, NOT today's date: sources from about "
                    f"{pub - 5}-{pub} were recent when this was written, and "
                    f"citations up to {pub} are NOT future-dated.")
        y = self.config.year()
        return (f"The current year is {y}. Citations from {y - 1}-{y} are recent "
                f"publications, NOT future-dated.")

    def _publication_year(self):
        if not hasattr(self, "_pub_year"):
            try:
                self._pub_year = self.pdf_loader.get_publication_year()
            except Exception:  # noqa: BLE001 - detection is best-effort
                self._pub_year = None
        return self._pub_year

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
{self._bounded_excerpt(content)}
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

8. **Terminological Precision**: Are technical terms and quantities used precisely, the way
   the field uses them?
   - Flag non-standard or redundant coinages where a standard term exists, invented
     compound terms, and jargon deployed for its own sake.
   - Flag METRICS AND NUMBERS WITH NO REFERENT: a figure like "86% predictability" is
     meaningless unless the text says predictability OF WHAT, measured HOW. Every reported
     quantity needs a defined metric and a measurement procedure it traces to.
   - PASS if terms are standard and every quantity has a defined referent.
   - FAIL if imprecise or invented terminology recurs, or key claims rest on undefined metrics.

## RESPOND WITH ONLY THIS JSON FORMAT:
(each "evidence" is a SHORT verbatim quote, at most 25 words, from the content above
that the judgment rests on -- or "absent: <where you looked>" when judging a gap)
{{
  "grammar": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "issues": ["..."], "summary": "Brief explanation", "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "citations": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "missing": ["..."], "summary": "Brief explanation", "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "clarity": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "issues": ["..."], "summary": "Brief explanation", "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "quality": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "issues": ["..."], "summary": "Brief explanation", "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "contradictions": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "found": ["..."], "summary": "Brief explanation", "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "apa7": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "issues": ["..."], "summary": "Brief explanation", "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "paragraph_structure": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "issues": ["..."], "summary": "Brief explanation", "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "terminology": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "issues": ["..."], "summary": "Brief explanation", "action": "Action if WARN/FAIL, else empty", "evidence": "..."}}
}}

{SCORE_ANCHORS}

For WARN/FAIL always include a specific actionable "action". Be thorough but fair.
Return valid JSON only."""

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

        system_prompt = f"""You are an experienced professor in {field} serving as CHAIR of a doctoral dissertation committee.

You have:
- Years of experience supervising doctoral students to completion and serving on dissertation committees
- Standards appropriate to a sound, defensible PhD dissertation

Your job is an ACCURATE assessment of the work's actual soundness and quality at genuine doctoral standards -- the assessment a fair, knowledgeable expert would sign off as correct. Grade what the work merits: PASS a criterion only when it is genuinely sound and defensible, and FAIL it when there are fundamental methodological, analytical, or scholarly flaws -- do not credit work that has not earned it. Equally, do NOT fail a criterion merely for lacking elite polish or top-venue publishability; the bar is soundness, not prestige. Be fair, direct, and specific; state issues plainly and grounded in the text, without hyperbole or harshness for its own sake. Return ONLY valid JSON."""

        user_prompt = f"""You are chairing a doctoral dissertation defense in {field}, assessing the work's actual soundness at genuine doctoral standards.

CONTEXT:
- {self._year_note()}
- {self._pdf_artifact_note()}
{prev_context}
## SECTION UNDER REVIEW: {section_name}
## STATISTICS: {word_count} words | {citation_count} citations

## CANDIDATE'S SUBMISSION:
---
{self._bounded_excerpt(section_content)}
---

## COMMITTEE CHAIR EVALUATION
As committee chair, evaluate each criterion by its ACTUAL soundness against genuine doctoral standards. The question is "Is this criterion genuinely sound and defensible as doctoral work?" -- do not credit work that has not earned it, and do not withhold credit merely because the work is not elite. Aim for the accurate call a fair expert would confirm.

1. **ORIGINALITY & CONTRIBUTION**: Genuine scholarly contribution? Judge originality
   against the literature AS OF THE SUBMISSION DATE given in the context above --
   work published after submission neither strengthens nor weakens it. (PASS 80-100 / WARN 60-79 / FAIL 0-59)
2. **METHODOLOGICAL SOUNDNESS**: Rigorous and defensible? (PASS / WARN / FAIL / N/A if not applicable to this section)
3. **COMMAND OF LITERATURE**: Engages adequately with relevant scholarly literature? (PASS / WARN / FAIL)
4. **INTELLECTUAL RIGOR**: Tight, logical argumentation; claims supported? (PASS / WARN / FAIL)
5. **SCHOLARLY WRITING**: Clear, formal scholarly prose suitable for a doctoral dissertation (it need NOT be publication-ready)? (PASS / WARN / FAIL)
6. **TECHNICAL SOPHISTICATION**: Doctoral-level depth appropriate to the topic? (PASS / WARN / FAIL)
7. **CHAIR'S VERDICT**: Would you sign off for defense? Provide an overall grade (0-100).

## RESPOND WITH THIS JSON ONLY:
(each "evidence" is a SHORT verbatim quote, at most 25 words, from the submission
that the judgment rests on -- or "absent: <where you looked>" when judging a gap)
{{
  "scholarly_contribution": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "chair_assessment": "...", "strengths": ["..."], "concerns": ["..."], "evidence": "..."}},
  "methodological_rigor": {{"status": "PASS or WARN or FAIL or N/A", "grade": 0-100, "chair_assessment": "...", "strengths": [], "concerns": [], "evidence": "..."}},
  "literature_integration": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "chair_assessment": "...", "strengths": [], "concerns": [], "evidence": "..."}},
  "argumentation": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "chair_assessment": "...", "strengths": [], "concerns": [], "evidence": "..."}},
  "writing_presentation": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "chair_assessment": "...", "strengths": [], "concerns": [], "evidence": "..."}},
  "technical_depth": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "chair_assessment": "...", "strengths": [], "concerns": [], "evidence": "..."}},
  "committee_verdict": {{"status": "PASS or WARN or FAIL", "overall_grade": 0-100, "chair_vote": "PASS, WARN, or FAIL", "chair_statement": "Formal statement explaining your decision", "required_before_defense": ["..."], "commendations": ["..."]}}
}}

{SCORE_ANCHORS}

Judge the work's actual soundness at genuine doctoral standards. In every assessment and concern, state issues plainly and specifically, grounded in the text -- do NOT inflate grades to be generous, and do NOT use hyperbole (e.g., "shocking", "unacceptable", "entirely unsuitable"). Be rigorous, fair, specific, and constructive."""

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

        system_prompt = f"""You are an experienced professor in {field} serving as CHAIR of a doctoral dissertation committee. Judge against genuine doctoral standards: the bar for a sound, defensible PhD.

This is the WHOLE-DOCUMENT pass. The per-chapter reviews already covered writing, citations, and local rigor. Your job here is the question a committee actually decides at a defense: taken as a whole, is this dissertation genuinely sound and defensible as doctoral work?

A dissertation fails on a small set of document-level reasons, and those are what you judge:
- There is no clear research gap, or filling it does not matter.
- The stated contributions do not actually answer the research questions.
- The thread is broken: the method does not fit the questions, or the results do not address them, or the discussion does not connect back.
- The conclusions over-claim -- they reach past what the results support.
- The study's validity does not survive its limitations -- whether those threats
  are confessed in a limitations section or ignored entirely.

Grade what the work merits: PASS only a dissertation that is genuinely sound and defensible; FAIL on fundamental deficiencies on the points above -- do not credit work that has not earned it. Do NOT fail merely for lacking elite polish or top-venue publishability; the bar is soundness, not prestige. Judge the substance, not the prose. Be rigorous, fair, and constructive. Return ONLY valid JSON."""

        user_prompt = f"""You are assessing whether this doctoral dissertation in {field} is genuinely sound and defensible at genuine doctoral standards. The excerpts below are a skeleton of the whole document -- a slice of every chapter, with the introduction and conclusion given the most room.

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

## STEP 2 -- JUDGE these dimensions (PASS 80-100 / WARN 60-79 / FAIL 0-59)

1. **RESEARCH GAP** -- Is the gap identified clearly and specifically, and positioned against existing literature? A vague "little research exists on X" is NOT enough. Judge the gap against the literature AS OF THE SUBMISSION DATE given in the context above, not against work published since. A gap is not real merely because the AUTHOR'S bibliography omits it: consider whether ADJACENT DISCIPLINES (statistics, operations research, actuarial/risk modeling, economics, engineering, etc.) have well-established work on the same problem under different vocabulary -- if the candidate's "gap" is routine practice in a neighboring field they failed to review, say so and name that line of work.
2. **CONTRIBUTION FILLS THE GAP** -- Do the stated contributions and findings actually answer the research questions and close that gap? There should be a contribution for every question, and every contribution should trace back to a question and to evidence. Penalize unanswered questions, contributions that drifted from the questions, and contributions asserted but not evidenced.
3. **SIGNIFICANCE** -- Does filling this gap matter? Would answering these questions meaningfully advance theory, practice, or the field? Is the contribution non-trivial and doctoral in ambition? Assess significance as of the SUBMISSION DATE: what the field knew then is the baseline, and later developments neither add to nor subtract from it.
4. **COHERENCE (GOLDEN THREAD)** -- Do problem -> research questions -> method -> results -> discussion -> contribution connect into one line of argument? Is the methodology appropriate for answering the questions, and do the results actually address them?
5. **CLAIMS SUPPORTED BY EVIDENCE** -- Are the conclusions backed by the results as presented, without over-claiming or generalizing past the data/scope? QUOTE the specific statements that are not defensible as written, if any -- name the claim, not just the tendency.
6. **LIMITATIONS & VALIDITY** -- Does the study's validity SURVIVE its own limitations? Score the RESIDUAL validity of the findings once the stated limitations and any unstated threats are taken into account -- NOT the candor of the disclosure. Honestly confessing a flaw earns no points: a study whose stated limitations undermine its core claims scores LOW here even if the limitations section is thorough and frank; a study whose limitations are real but peripheral to the claims scores high.
7. **OBJECT OF STUDY** -- Is it unambiguous WHAT is being studied? After reading the opening chapter a reader should be able to state, in one sentence: the phenomenon under study, the population or unit of analysis, and the variables or constructs examined. Write that one-sentence statement yourself in the assessment; if you cannot -- because the object shifts between sections, is never operationalized, or is buried under motivation -- score this LOW and say what is missing.
8. **FOCUS & RELEVANCE** -- How much of the document actually bears on the research questions? Estimate the share of material (especially in the literature review and background) that does NOT advance the study -- topics reviewed at length that no research question, method choice, or interpretation ever uses. Name the padded sections concretely. A document that is mostly filler around a thin core scores LOW even if each padded section is competently written.
9. **FIELD ALIGNMENT** -- Is the core contribution actually within {field}, including its genuine interdisciplinary edges? Identify which discipline the research question and method really belong to. Score LOW only when the core contribution belongs to another discipline entirely and the connection to {field} is nominal (e.g., a generic risk-modeling or forecasting study relabeled with the field's vocabulary); do not penalize genuinely interdisciplinary work whose question is native to {field}.
10. **PROBLEM PRIORITIZATION** -- Of the problems {field} faced AS OF THE SUBMISSION DATE, is this among the ones the field most needed solved, or a peripheral one? This is an opportunity-cost judgment, separate from whether the gap is real: a gap can be genuine and still not be worth a dissertation-year of effort. Would working researchers in the field have recognized this problem as a priority? Say what made it urgent then -- or name the more pressing neighboring problem the work passed over.
11. **PRACTICAL UTILITY** -- Name the specific beneficiary: WHO does WHAT differently if these findings are adopted, and is there a plausible path from the results to that use? Utility must be earned by the results, not merely claimed in a significance section: score LOW when no concrete beneficiary and action can be named, or when the path from finding to use is speculative.
12. **DURABILITY** -- Will this contribution still matter in 5-10 years, or is it coupled to a transient artifact -- a specific product version, API capability, dataset quirk, or vendor behavior that was already changing at submission? Separate the lasting part from the perishable part: a durable method demonstrated on a transient artifact can still score well IF the method transfers; score LOW when the claims are inseparable from the artifact.
13. **BUILDABILITY** -- Does the work leave successors something to stand on: artifacts or data made available, a method described precisely enough for others to apply, open questions framed concretely enough to pick up? State what a follow-on study could actually take from this work. Score LOW for a dead end: results that cannot be extended, artifacts promised but withheld, or a future-work section that is a generic wish list.
14. **ANALYTICAL DEPTH** -- Does the candidate investigate WHY the results occurred -- mechanism, error analysis, failure cases, patterns in what worked versus what did not -- or only report THAT they occurred? Name the analysis actually performed beyond the headline outcomes. Descriptive tallies with no interrogation of surprising, contrary, or borderline cases score LOW.
15. **RIVAL EXPLANATIONS** -- For the main findings, does the candidate identify the plausible alternative explanations (confounds, measurement artifacts, selection effects, chance) and test or argue them away? Construct the strongest rival explanation YOU can from the excerpts and judge whether the candidate confronted it: a finding whose most plausible rival is never addressed scores LOW even if the finding may be real.

## STEP 3 -- OVERALL DEFENSE CALL
- Give a holistic verdict on the work's actual soundness: is it genuinely defensible as-is? (PASS = sound and defensible now / REVISE = defensible after revisions / FAIL = not defensible).
- PUBLISHABLE MERIT (a litmus, separate from the verdict): could a condensed version of this work plausibly survive peer review at a reputable venue in {field}? This asks whether the dissertation is evidence the candidate can do publishable research -- answer yes / borderline / no with a one-sentence rationale. Do NOT let this call change the dimension grades above.
- INDEPENDENT RESEARCH CAPABILITY (verdict-level, separate from the dimension grades): the question the committee ultimately decides -- does this document demonstrate that the CANDIDATE can conceive, design, and execute research independently and extend the field's knowledge? Judge only on observable evidence in the text: design decisions made and justified rather than inherited from a template, judgment calls documented, adaptation when something failed, limitations the candidate identified unprompted. Answer ready / borderline / not_ready with a 0-100 grade and the evidence you relied on.
- CANDOR (a litmus): does the document report what went wrong -- negative results, surprises, dead ends -- or does everything conveniently work? A dissertation where nothing failed is a red flag, not a strength. Answer yes / partial / no with one sentence.
- INFORMATIVENESS (a litmus): before seeing the results, would an expert in {field} have confidently predicted them? Did the field learn something non-obvious? Answer yes / borderline / no with one sentence.
- List the toughest questions this committee would likely ask at the defense -- the ones the candidate must be ready for.

## RESPOND WITH THIS JSON ONLY:
{{
  "research_questions": ["Verbatim or closely paraphrased research question", "..."],
  "stated_contributions": ["A contribution the candidate claims", "..."],
  "alignment_map": [
    {{"research_question": "The question", "addressed_by": "The contribution/finding that answers it, or 'NONE'", "status": "answered or partial or unanswered"}}
  ],
  "research_gap": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "...", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty", "evidence": "short verbatim quote grounding the judgment"}},
  "contribution_fills_gap": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "...", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "contribution_significance": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "...", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "coherence": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "...", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "evidence_support": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "...", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "limitations_validity": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "...", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "object_of_study": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "One sentence stating what is being studied, then the judgment", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "focus_relevance": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "Include your estimated share of material that does not bear on the RQs", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "field_alignment": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "Name the discipline the core contribution belongs to", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "problem_prioritization": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "Say whether this problem was a field priority at submission and why", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "practical_utility": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "Name the beneficiary and the action they take differently", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "durability": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "Name the lasting part and the perishable part", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "buildability": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "State what a follow-on study could take from this work", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "analytical_depth": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "Name the analysis performed beyond headline outcomes", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "rival_explanations": {{"status": "PASS or WARN or FAIL", "grade": 0-100, "assessment": "State the strongest rival explanation and whether the candidate confronted it", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty", "evidence": "..."}},
  "independent_capability": {{"call": "ready or borderline or not_ready", "grade": 0-100, "evidence": "The observable evidence in the text this rests on", "rationale": "2-3 sentences on whether the candidate can do independent research"}},
  "candor": {{"call": "yes or partial or no", "rationale": "one sentence"}},
  "informativeness": {{"call": "yes or borderline or no", "rationale": "one sentence"}},
  "defense_verdict": {{"status": "PASS or REVISE or FAIL", "overall_grade": 0-100, "chair_statement": "2-4 sentences on whether this passes a defense and why", "publishable_merit": {{"call": "yes or borderline or no", "rationale": "one sentence"}}, "likely_committee_questions": ["A hard question the committee would ask", "..."]}}
}}

{SCORE_ANCHORS}

Judge the work's actual soundness at genuine doctoral standards. In every assessment, concern, and statement, state issues plainly and specifically, grounded in the text -- do NOT inflate grades to be generous, and do NOT use hyperbole (e.g., "shocking", "unacceptable", "entirely unsuitable"). Be rigorous, fair, and constructive."""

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
    # research-rigor pass (whole document, one call)
    # ------------------------------------------------------------------

    def _rigor_source_text(self, total_cap: int = 42000) -> str:
        """Assemble a bounded skeleton of the document for the rigor review.

        Unlike the defense skeleton (intro/conclusion-first), rigor judgments
        live in the middle chapters -- the methodology and the results are
        where statistical soundness, validation, and generalizability are won
        or lost -- so the middle chapters get the largest budgets, with the
        first and last chapters kept for the questions and the claims.
        """
        nums = sorted(self.chapter_titles) or [1, 2, 3, 4, 5]
        first, last = nums[0], nums[-1]
        middles = [n for n in nums if n not in (first, last)]

        def _note_and_budget(n: int):
            if n == first:
                return ("research questions/hypotheses and claimed scope", 6000)
            if n == last:
                return ("conclusions and claims made from the results", 6000)
            return ("design, methods, analysis, and results -- the core "
                    "material for judging rigor", 10000)

        # Budget middles first so a long intro/conclusion can never starve the
        # methodology/results chapters this pass exists to judge.
        priority = middles + [first] + ([last] if last != first else [])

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

    def _llm_rigor_review(self, source_text: str) -> Dict:
        if not self.llm.available:
            return {}

        field = self.config.field_name

        system_prompt = f"""You are a research methodologist and statistician reviewing a doctoral dissertation in {field}. Your specialty is research validity: you are the committee member who checks whether the study's methods can actually support its claims.

The per-chapter reviews already covered writing and compliance, and a separate pass judges the gap/contribution story. Your job is ONLY the methodological machinery: is the study design, analysis, and evidence actually SOUND?

Your assessment must be ACCURATE -- the call a fair, knowledgeable methodologist would sign off as correct. Do not credit work that has not earned it: a method that is inappropriate for the data, a sample too small for the claims made, an unvalidated model, or a conclusion that does not generalize is a genuine deficiency even if the committee liked the writing. Equally, do not manufacture problems: judge only what the text supports, do not fail work for lacking elite polish, and use N/A where a dimension genuinely does not apply to the study type. Be fair, specific, and grounded in the text; no hyperbole. Return ONLY valid JSON."""

        user_prompt = f"""Assess the research rigor of this doctoral dissertation in {field}. The excerpts below are a skeleton of the document, weighted toward the methodology and results chapters.

CONTEXT:
- {self._year_note()}
- {self._pdf_artifact_note()}
- Excerpts are bounded slices, so do NOT penalize the work for content that has simply been cut for length; judge what is present.

## DISSERTATION EXCERPTS
{source_text}

## STEP 1 -- EXTRACT the study's methodological facts (do not judge yet)
- STUDY TYPE: experiment / survey / qualitative / simulation / design-science / theoretical / mixed.
- RESEARCH QUESTIONS: as the candidate states them (or hypotheses/objectives).
- SAMPLE / DATA: what data or participants, and what size (N)?
- METHODS & TESTS: the analytical methods, models, and statistical tests actually used.
- VALIDATION STRATEGY: how results were validated (holdout/test set, cross-validation, triangulation, member checking, replication) -- or "none stated".
- KEY CLAIMS: the main empirical claims the conclusions rest on.
- RQ RESOLUTION MAP: for EACH research question -- can the method AS EXECUTED actually answer it; what answer do the results give; and is that answer conclusive, suggestive, inconclusive, or unanswered?

## STEP 2 -- JUDGE these eight dimensions (PASS 80-100 / WARN 60-79 / FAIL 0-59 / N/A)
Use "N/A" (grade null) ONLY when a dimension genuinely does not apply to this study type (e.g. statistical soundness for a purely qualitative or theoretical work). When in doubt, grade it.

1. **STATISTICAL SOUNDNESS** -- Are the statistical methods and tests APPROPRIATE for the data and the questions -- not merely present? Probe: is each test suited to the data type it is applied to; are claims of "significance" actually backed by suitable tests; are the analytical choices justified? A standard technique applied to the wrong kind of data is a deficiency even if it is reported cleanly.
2. **SAMPLE ADEQUACY** -- Is the sample/data big enough and representative enough to support the specific claims made? Probe: N versus the strength of the conclusions; any power or saturation justification; whether the sampling could bias the result. Penalize strong claims built on small or convenience samples.
3. **INTERNAL VALIDITY** -- Can the observed results be attributed to what the author says they show? Probe: train/test separation and data leakage (for ML), confounds, selection bias, overfitting, instrumentation error, and whether the analysis pipeline could have manufactured the result.
4. **CONSTRUCT VALIDITY** -- Are the study's key constructs and variables clearly DEFINED and validly MEASURED? Probe: are the central concepts (e.g. the feature sets, categories, or measures the questions hinge on) explicitly defined and operationalized, or left vague? A study comparing X vs Y features must say precisely what makes something X or Y.
5. **GENERALIZABILITY** -- Would the findings hold beyond this exact setup? Probe: single environment/machine/dataset dependence, artificial conditions versus the real setting the claims speak to, and whether the conclusions are scoped to what was actually tested. "It worked in my environment" is not evidence it works elsewhere unless argued.
6. **NOVELTY VS PRIOR WORK** -- Is the contribution genuinely new relative to the literature the author cites (and the well-known state of the field)? Assess novelty AS OF THE SUBMISSION DATE given in the context above -- what was known then is the baseline; work published after submission neither strengthens nor weakens the claim. Probe: whether the "findings" merely re-confirm established results; whether the author positions the claims against what is already known; and whether ADJACENT DISCIPLINES (statistics, operations research, actuarial/risk modeling, economics, engineering) already do this routinely under different vocabulary -- an author's thin bibliography does not make routine cross-disciplinary practice novel. Replication has value but must be claimed as replication, not novelty.
7. **RESEARCH QUESTIONS ANSWERED** -- Does the method AS EXECUTED, with the results AS REPORTED, actually answer each research question -- and how conclusively? Probe your RQ resolution map: penalize questions the chosen method cannot answer as executed, answers asserted in the conclusions but not delivered by the results, and suggestive or inconclusive results presented as if conclusive. A question honestly reported as partially answered is better than one over-claimed.
8. **FEASIBILITY & REPRODUCIBILITY** -- Is the method EXECUTABLE as described on the stated platform, APIs, tools, and data? Probe: steps the named platform or API cannot actually perform (access, permissions, rate limits, capabilities that did not exist at the submission date), data the author could not have obtained as described, resources the pipeline would require but never states, and whether a competent peer could re-run the pipeline from the text alone. Flag concretely WHICH step is infeasible and why; if you cannot verify a platform constraint, say so rather than guessing. Use N/A only for purely theoretical work with nothing to execute.

## STEP 3 -- OVERALL RIGOR CALL
- A holistic verdict: is the methodological machinery of this dissertation sound? (SOUND / QUESTIONABLE / UNSOUND) with an overall grade (0-100).
- List the specific rigor questions a methodologist would press the candidate on.

## RESPOND WITH THIS JSON ONLY:
{{
  "study_type": "...",
  "research_questions": ["As stated by the candidate", "..."],
  "sample_summary": "...",
  "methods_used": ["..."],
  "validation_strategy": "...",
  "rq_resolution_map": [
    {{"research_question": "The question", "method_addresses_it": "yes or partly or no", "answer_given": "What the results say, or 'NONE'", "conclusiveness": "conclusive or suggestive or inconclusive or unanswered"}}
  ],
  "statistical_soundness": {{"status": "PASS or WARN or FAIL or N/A", "grade": 0-100 or null, "assessment": "...", "concerns": ["..."], "action": "Action if WARN/FAIL, else empty", "evidence": "short verbatim quote grounding the judgment"}},
  "sample_adequacy": {{"status": "PASS or WARN or FAIL or N/A", "grade": 0-100 or null, "assessment": "...", "concerns": ["..."], "action": "...", "evidence": "..."}},
  "internal_validity": {{"status": "PASS or WARN or FAIL or N/A", "grade": 0-100 or null, "assessment": "...", "concerns": ["..."], "action": "...", "evidence": "..."}},
  "construct_validity": {{"status": "PASS or WARN or FAIL or N/A", "grade": 0-100 or null, "assessment": "...", "concerns": ["..."], "action": "...", "evidence": "..."}},
  "generalizability": {{"status": "PASS or WARN or FAIL or N/A", "grade": 0-100 or null, "assessment": "...", "concerns": ["..."], "action": "...", "evidence": "..."}},
  "novelty": {{"status": "PASS or WARN or FAIL or N/A", "grade": 0-100 or null, "assessment": "...", "concerns": ["..."], "action": "...", "evidence": "..."}},
  "rq_resolution": {{"status": "PASS or WARN or FAIL or N/A", "grade": 0-100 or null, "assessment": "...", "concerns": ["..."], "action": "...", "evidence": "..."}},
  "feasibility": {{"status": "PASS or WARN or FAIL or N/A", "grade": 0-100 or null, "assessment": "...", "concerns": ["..."], "action": "...", "evidence": "..."}},
  "rigor_verdict": {{"status": "SOUND or QUESTIONABLE or UNSOUND", "overall_grade": 0-100, "statement": "2-4 sentences on whether the methodology actually supports the claims", "methodologist_questions": ["A hard rigor question the candidate must answer", "..."]}}
}}

{SCORE_ANCHORS}

Judge the work's actual soundness. State issues plainly and specifically, grounded in the text -- do NOT inflate grades to be generous, and do NOT use hyperbole. Be rigorous, fair, and constructive."""

        # Retry on an empty/unparseable response (same rationale as the other
        # whole-document passes).
        result = None
        for attempt in range(4):
            max_tok = 8000 if attempt < 2 else 12000
            result_text = self.llm.complete(system_prompt, user_prompt, temperature=0.3,
                                            max_tokens=max_tok, thinking_budget=self.config.thinking_tokens(10000))
            result = parse_json_response(result_text) if result_text else None
            if isinstance(result, dict):
                break
            if result_text and os.environ.get("DEBUG_JSON"):
                print(f"\n[DEBUG] Rigor review raw response attempt {attempt + 1} "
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
        print("Grammar | Citations | Clarity | Quality | Contradictions | Style | Paragraphs | Terminology")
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
            print("  Analyzing quality (8 checks)...")

            quality_results = self._llm_quality_check(chapter_name, chapter_content)
            if quality_results:
                self._emit_quality_results(chapter_name, quality_results)
            else:
                print("  ⚠️  LLM analysis failed")
                self.llm.stats.failed_pass(f"{chapter_name}: quality checks")
                self.add_result(f"{chapter_name}: Analysis Error", Status.WARNING, "LLM analysis failed")

            if self.config.enable_committee:
                print("\n  Running committee review (6 checks)...")
                pub_results = self._llm_publication_readiness(chapter_name, chapter_content)
                if pub_results and "error" not in pub_results:
                    self._emit_committee_results(chapter_name, pub_results)
                else:
                    print("  ⚠️  Committee review failed")
                    self.llm.stats.failed_pass(f"{chapter_name}: committee review")

        # Whole-document pass: would this pass a committee defense? Run once (not
        # per chapter) because it judges relationships across the whole document
        # -- gap vs contribution, the golden thread, evidence vs claims -- not a
        # property of any single chapter.
        if self.config.enable_defense_review:
            print(f"\n{'-' * 70}")
            print("  DEFENSE READINESS (whole-document review)")
            print(f"{'-' * 70}")
            print("  Gap | Contribution answers the questions | Significance | "
                  "Coherence | Evidence | Limitations | Object | Relevance | Field")
            source_text = self._defense_source_text()
            if source_text.strip():
                defense_results = self._llm_defense_review(source_text)
                if defense_results and "error" not in defense_results:
                    self._emit_defense_results(defense_results)
                else:
                    print("  ⚠️  Defense-readiness review failed")
                    self.llm.stats.failed_pass("Defense readiness (whole document)")
            else:
                print("  ⚠️  Could not locate document text to review")

        # Whole-document pass: is the methodological machinery actually sound?
        # Statistical appropriateness, sample adequacy, internal/construct/
        # external validity, and novelty -- judged across the methodology and
        # results together (which is also where plan-vs-execution mismatches
        # live), not per chapter.
        if self.config.enable_rigor_review:
            print(f"\n{'-' * 70}")
            print("  RESEARCH RIGOR (whole-document review)")
            print(f"{'-' * 70}")
            print("  Statistics | Sample | Internal validity | Constructs | "
                  "Generalizability | Novelty | Feasibility")
            source_text = self._rigor_source_text()
            if source_text.strip():
                rigor_results = self._llm_rigor_review(source_text)
                if rigor_results and "error" not in rigor_results:
                    self._emit_rigor_results(rigor_results)
                else:
                    print("  ⚠️  Research-rigor review failed")
                    self.llm.stats.failed_pass("Research rigor (whole document)")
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
        ("terminology", "Terminological Precision", "issues"),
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
            if data.get("evidence"):
                details = {**(details or {}), "evidence": data["evidence"]}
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
            data = pub_results.get(key)
            if not isinstance(data, dict):
                # Missing, or null (DeepSeek V4 Pro once returned a dimension as
                # null): nothing to record, and indexing it would crash the paper.
                continue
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
            if data.get("evidence"):
                details = {**(details or {}), "evidence": data["evidence"]}
            self.add_result(f"{chapter_name}: {label}", status, assessment, details)

        verdict = pub_results.get("committee_verdict")
        if isinstance(verdict, dict):
            verdict_status = verdict.get("status", "UNKNOWN").upper()
            overall_grade = verdict.get("overall_grade")
            chair_statement = verdict.get("chair_statement", "No statement")
            grade_str = f" [{overall_grade}]" if overall_grade else ""
            print(f"\n  🎓 CHAIR'S VERDICT:{grade_str} {verdict_status}")
            print(f"      > {wrap_text(chair_statement, indent='        ')}")

    # The scored dimensions of the whole-document defense-readiness review.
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
        ("object_of_study", "Object of Study"),
        ("focus_relevance", "Focus & Relevance"),
        ("field_alignment", "Field Alignment"),
        # "Asking the right questions" dimensions: was the problem worth a
        # dissertation (prioritization/utility/durability), and does the work
        # give the field something to build on (buildability)?
        ("problem_prioritization", "Problem Prioritization"),
        ("practical_utility", "Practical Utility"),
        ("durability", "Durability"),
        ("buildability", "Buildability"),
        # "Can the candidate do research" dimensions: depth of analysis beyond
        # headline outcomes, and whether rival explanations were confronted.
        ("analytical_depth", "Analytical Depth"),
        ("rival_explanations", "Rival Explanations"),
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
            if data.get("evidence"):
                details = {**(details or {}), "evidence": data["evidence"]}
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
            # Publishable-merit litmus: printed, never scored -- it is the
            # external "could this survive peer review?" signal, adjudicated
            # for real by the GroundTruth downstream-outcome columns.
            merit = verdict.get("publishable_merit")
            if isinstance(merit, dict) and merit.get("call"):
                mi = {"yes": "✅", "borderline": "⚠️", "no": "❌"}
                call = str(merit["call"]).lower()
                print(f"\n  📄 PUBLISHABLE MERIT: {mi.get(call, '•')} {call.upper()}")
                if merit.get("rationale"):
                    print(f"      > {wrap_text(str(merit['rationale']), indent='        ')}")
            questions = verdict.get("likely_committee_questions") or []
            if questions:
                print("\n  Likely committee questions to prepare for:")
                for q in questions[:6]:
                    print(f"    - {wrap_text(str(q), indent='      ')}")

        # Candidate-capability call plus the candor/informativeness litmuses:
        # printed, never scored -- like publishable merit, these are verdict-
        # level syntheses (the Lovitts question and its tells), adjudicated for
        # real by the GroundTruth sheet, not inputs to any axis average.
        cap = results.get("independent_capability")
        if isinstance(cap, dict) and cap.get("call"):
            ci = {"ready": "✅", "borderline": "⚠️", "not_ready": "❌"}
            call = str(cap["call"]).lower()
            grade = cap.get("grade")
            grade_str = f" [{grade}]" if grade is not None else ""
            print(f"\n  🔬 INDEPENDENT RESEARCH CAPABILITY:{grade_str} "
                  f"{ci.get(call, '•')} {call.upper()}")
            if cap.get("rationale"):
                print(f"      > {wrap_text(str(cap['rationale']), indent='        ')}")
            if cap.get("evidence"):
                print(f"      Evidence: {wrap_text(str(cap['evidence']), indent='        ')}")
        for key, label, icons in (
            ("candor", "CANDOR", {"yes": "✅", "partial": "⚠️", "no": "❌"}),
            ("informativeness", "INFORMATIVENESS",
             {"yes": "✅", "borderline": "⚠️", "no": "❌"}),
        ):
            litmus = results.get(key)
            if isinstance(litmus, dict) and litmus.get("call"):
                call = str(litmus["call"]).lower()
                print(f"\n  📄 {label}: {icons.get(call, '•')} {call.upper()}")
                if litmus.get("rationale"):
                    print(f"      > {wrap_text(str(litmus['rationale']), indent='        ')}")

    # The eight scored dimensions of the whole-document research-rigor review.
    _RIGOR_HEADING = "Research Rigor"
    _RIGOR_ASPECTS = [
        ("statistical_soundness", "Statistical Soundness"),
        ("sample_adequacy", "Sample Adequacy"),
        ("internal_validity", "Internal Validity"),
        ("construct_validity", "Construct Validity"),
        ("generalizability", "Generalizability"),
        ("novelty", "Novelty vs Prior Work"),
        ("rq_resolution", "Research Questions Answered"),
        ("feasibility", "Feasibility & Reproducibility"),
    ]

    def _emit_rigor_results(self, results: dict):
        # Surface what the model extracted first, so the judgments below are
        # auditable against the study facts it worked from.
        facts = [
            ("Study type", results.get("study_type")),
            ("Sample", results.get("sample_summary")),
            ("Validation", results.get("validation_strategy")),
        ]
        methods = results.get("methods_used") or []
        print()
        for label, val in facts:
            if val:
                print(f"  {label}: {wrap_text(str(val), indent='      ')}")
        if methods:
            print(f"  Methods: {wrap_text(', '.join(str(m) for m in methods), indent='      ')}")

        # Per-question resolution: does the method as executed, with the results
        # as reported, actually answer each RQ -- and how conclusively?
        rq_map = results.get("rq_resolution_map") or []
        if rq_map:
            print("\n  Question → answer conclusiveness:")
            rq_icon = {"conclusive": "✅", "suggestive": "⚠️",
                       "inconclusive": "❌", "unanswered": "❌"}
            for m in rq_map[:8]:
                if not isinstance(m, dict):
                    continue
                conc = str(m.get("conclusiveness", "")).lower()
                icon = rq_icon.get(conc, "•")
                print(f"    {icon} [{conc or '?'}] "
                      f"{wrap_text(str(m.get('research_question', '?')), indent='      ')}")
                print(f"         → {wrap_text(str(m.get('answer_given', '?')), indent='           ')}")

        print()
        for key, label in self._RIGOR_ASPECTS:
            data = results.get(key)
            if not isinstance(data, dict):
                continue
            status_str = str(data.get("status", "UNKNOWN")).upper()
            assessment = data.get("assessment", "No assessment")
            concerns = data.get("concerns", []) or []
            action = data.get("action", "") or ("; ".join(concerns[:2]) if concerns else "")
            grade = data.get("grade")

            if status_str in ("N/A", "NA", "N-A", "NOT APPLICABLE"):
                # Dimension does not apply to this study type: record it as N/A
                # (visible in the review sheet, excluded from every grade).
                print(f"  ➖ {label}")
                print(f"      > {wrap_text(assessment, indent='        ')}")
                na_details = {"evidence": data["evidence"]} if data.get("evidence") else None
                self.add_result(f"{self._RIGOR_HEADING}: {label}", Status.NA, assessment, na_details)
                continue

            status, icon = self._parse_status(status_str)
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
            if data.get("evidence"):
                details = {**(details or {}), "evidence": data["evidence"]}
            self.add_result(f"{self._RIGOR_HEADING}: {label}", status, assessment, details)

        # Holistic soundness call: printed, not scored -- the dimensions above
        # already feed the deep bucket; this is the synthesis.
        verdict = results.get("rigor_verdict")
        if isinstance(verdict, dict):
            vstatus = str(verdict.get("status", "UNKNOWN")).upper()
            vgrade = verdict.get("overall_grade")
            statement = verdict.get("statement", "No statement")
            grade_str = f" [{vgrade}]" if vgrade is not None else ""
            print(f"\n  🔬 RIGOR VERDICT:{grade_str} {vstatus}")
            print(f"      > {wrap_text(str(statement), indent='        ')}")
            questions = verdict.get("methodologist_questions") or []
            if questions:
                print("\n  Rigor questions to prepare for:")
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
