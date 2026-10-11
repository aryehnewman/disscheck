"""
Dynamic chapter checker.

Evaluates one dissertation chapter against requirements supplied as a
``ChapterSpec`` (from a parsed handbook or the bundled defaults). This is the
single check engine - there are no per-chapter hardcoded classes.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import List, Dict, Optional

from .base import (
    PDFContentLoader, Status, CheckResult,
    count_words, count_citations, estimate_pages, parse_json_response,
    section_heading_pattern,
)
from .llm_provider import LLMProvider
from .handbook_parser import ChapterSpec, SectionSpec, HandbookRequirements
from ..config import Config


# Reasons that say an (optional) section simply does not exist. Used to convert
# a FAIL on an absent optional section into N/A: the audit found the model
# hard-failing omitted pilot studies on every paper ("FAIL 0 -- the chapter does
# not contain a pilot study") despite the prompt permitting N/A, and an absent
# optional section is a legitimate omission, not a zero.
_OPTIONAL_ABSENT_RE = re.compile(
    r"(?i)"
    r"(?:\b(?:does|do|did) not\b|\bdoesn't\b|\bdidn't\b|\bno\b|\bnot\b|\bnever\b|\bwithout\b)"
    r"[^.]{0,80}?\b(?:conducted?|includ\w*|contain\w*|present\w*|mention\w*|exist\w*|perform\w*|undertak\w*|report\w*|provid\w*|discuss\w*)\b"
    r"|\b(?:absent|omitted|not included)\b[^.]{0,60}?\b(?:section|study|pilot|chapter|passage|component)\b"
    r"|\b(?:section|study|pilot|chapter|passage|component)\b[^.]{0,60}?\b(?:absent|omitted|not included|does not exist|was not conducted)\b")


def optional_section_absent(section_name: str, reason: str) -> bool:
    """True when a FAIL reason says a conditional section simply isn't there.

    Conditional = the rubric marks it "(optional)", or it is a pilot-study
    section (the rubric's Ch4 "Pilot Study" carries no "(optional)" suffix,
    but reporting pilot results is only required when a pilot was conducted --
    grading its absence FAIL 0 punishes a legitimate omission twice).
    """
    low = (section_name or "").lower()
    if "optional" not in low and "pilot" not in low:
        return False
    return bool(_OPTIONAL_ABSENT_RE.search(reason or ""))


class DynamicChapterChecker:
    """Evaluate a chapter against dynamically-loaded requirements."""

    def __init__(self, pdf_path: str, chapter_spec: ChapterSpec,
                 handbook_requirements: HandbookRequirements,
                 config: Optional[Config] = None,
                 model: Optional[str] = None, api_key: Optional[str] = None):
        self.pdf_path = Path(pdf_path)
        self.pdf_loader = PDFContentLoader(str(self.pdf_path))
        self.chapter_spec = chapter_spec
        self.handbook = handbook_requirements
        self.config = config or Config()
        self.results: List[CheckResult] = []

        self.llm = LLMProvider(model or self.config.model, self.config, api_key)
        self.model = self.llm.model_key

        self.chapter_content = self.pdf_loader.get_chapter_text(chapter_spec.number)
        self.sections = self._extract_sections()

    @property
    def client(self):
        # Back-compat shim: truthiness mirrors LLM availability.
        return self.llm.client

    # ------------------------------------------------------------------
    # Section extraction (driven by the ChapterSpec, not hardcoded)
    # ------------------------------------------------------------------

    def _extract_sections(self) -> Dict[str, str]:
        if not self.chapter_content:
            return {}
        sections = {}
        for section_spec in self.chapter_spec.sections:
            for name in [section_spec.name] + section_spec.alternative_names:
                content = self._extract_section_by_heading(name, section_spec)
                if content and len(content.strip()) > 50:
                    sections[section_spec.key] = content
                    break
            else:
                sections[section_spec.key] = ""
        return sections

    def _extract_section_by_heading(self, heading: str, section_spec=None) -> str:
        # Match the heading at the start of a line, allowing a short trailing
        # remainder so combined headings (e.g. "Research Questions and
        # Theoretical Foundation") still match the rubric's "Research Questions".
        # Forbidding a period in that remainder avoids latching onto a prose
        # sentence that merely begins with the heading text. The pattern is
        # stopword-tolerant ("Limitations of Study" anchors "Limitations of the
        # Study") so variant-named sections don't fall to the whole-chapter
        # fallback, where truncation can hide the very section being judged.
        match = section_heading_pattern(heading).search(self.chapter_content)
        if not match:
            return ""
        start_pos = match.end()

        all_section_names = []
        for s in self.chapter_spec.sections:
            all_section_names.append(s.name)
            all_section_names.extend(s.alternative_names)
        all_section_names.append("Chapter")
        # Also treat the document's real outline/bookmark headings as section
        # boundaries. Without this, a section runs until the next *rubric-named*
        # heading -- so when the rubric's wording doesn't match the document's
        # (common when checking against a generic handbook), one section absorbs
        # several later ones (e.g. a 2-page "Rationale" reported as 25 pages).
        #
        # Use the outline's nesting level: only headings at the SAME level or
        # higher than this section terminate it, so the section keeps its own
        # (deeper) subsections. If the heading isn't in the outline, fall back to
        # treating every outline heading as a boundary.
        outline = self.pdf_loader.get_outline()  # list of (level, title)

        def _norm(t: str) -> str:
            return re.sub(r"[^a-z0-9]", "", t.lower())

        heading_norm = _norm(heading)
        heading_level = next((lvl for lvl, title in outline if _norm(title) == heading_norm), None)
        if heading_level is not None:
            all_section_names.extend(t for lvl, t in outline if lvl <= heading_level)
        else:
            all_section_names.extend(t for _lvl, t in outline)

        # A section must not be terminated by its OWN name or aliases. The rubric
        # can list validity sub-headings (e.g. "Internal Validity") as alternate
        # names of a "Trustworthiness" section; without this, that section would
        # cut off at its own subsection and be judged as missing its content.
        own_norms = {heading_norm}
        if section_spec is not None:
            own_norms.add(_norm(section_spec.name))
            own_norms.update(_norm(a) for a in section_spec.alternative_names)
        other_headings = [s for s in all_section_names if _norm(s) not in own_norms]
        if not other_headings:
            return self.chapter_content[start_pos:]

        # De-duplicate (case-insensitive) and drop empties for a tidy pattern.
        seen = set()
        unique_headings = []
        for s in other_headings:
            k = s.lower().strip()
            if k and k not in seen:
                seen.add(k)
                unique_headings.append(s)

        major_pattern = "|".join(re.escape(s) for s in unique_headings)
        # Allow an optional section number prefix (e.g. "3.3 ") on the heading line.
        next_heading = re.compile(
            rf'\n\s*(?:\d+\.\d+(?:\.\d+)?\s+)?(?:{major_pattern})\s*\n', re.IGNORECASE)
        remaining = self.chapter_content[start_pos:]
        next_match = next_heading.search(remaining)
        return remaining[: next_match.start()] if next_match else remaining

    # ------------------------------------------------------------------
    # LLM evaluation
    # ------------------------------------------------------------------

    def _build_system_prompt(self) -> str:
        parts = ["You are a dissertation compliance checker"]
        if self.handbook.program_name:
            parts.append(f"for a {self.handbook.program_name} program")
        if self.handbook.university_name:
            parts.append(f"at {self.handbook.university_name}")
        if self.handbook.style_guide:
            parts.append(f"using {self.handbook.style_guide} style")
        return (
            " ".join(parts) + ". "
            "Evaluate sections against specific requirements. "
            "Return ONLY valid JSON."
        )

    def _llm_evaluate_section(self, section_spec: SectionSpec, section_content: str,
                              words: int, pages: float, citations: int,
                              fallback: bool = False,
                              length_unreliable: bool = False) -> List[Dict]:
        if not self.llm.available or not section_spec.requirements:
            return []

        # Under the whole-chapter fallback the text is the entire chapter, not the
        # named subsection, so "section length" requirements are meaningless and
        # score as noise (false fails for a missing section, false passes for one
        # that does not exist). Skip them rather than evaluate them.
        requirements = section_spec.requirements
        if fallback:
            requirements = [r for r in requirements
                            if getattr(r, "category", "content") != "length"]
        if not requirements:
            return []

        max_chars = self.config.max_section_chars
        if len(section_content) > max_chars:
            # Keep the head AND the tail so end-of-section/chapter content (a
            # summary, a transition, results tables) stays visible, and mark the
            # cut loudly: the audit showed a silent slice makes the model blame
            # the AUTHOR for a "cut-off sentence" the tool created.
            head = section_content[: int(max_chars * 0.7)]
            tail = section_content[-int(max_chars * 0.3):]
            section_content = (
                head
                + "\n\n[... MIDDLE OMITTED FOR LENGTH by the evaluation tool -- this "
                  "cut is NOT an error by the author; the text resumes near the end "
                  "below. Do NOT report cut-off or incomplete sentences at this "
                  "boundary ...]\n\n"
                + tail)

        checks_list = "\n".join(
            f"- {r.name}: {r.requirement}" for r in requirements
        )
        if length_unreliable:
            stats_str = (
                f"\nSECTION STATISTICS:\n"
                f"- Citations: {citations}\n"
                f"- LENGTH COULD NOT BE MEASURED RELIABLY for this section (its "
                f"content appears to be spread under differently-named headings). "
                f"For any LENGTH requirement, respond \"N/A\" with the reason "
                f"'section length could not be measured reliably' -- do NOT guess "
                f"a length and do NOT fail or warn a length requirement here.\n"
            )
        else:
            stats_str = (
                f"\nSECTION STATISTICS (pre-calculated, use these for length checks):\n"
                f"- Word count: {words} words\n"
                f"- Estimated pages: {pages:.1f} pages\n"
                f"- Citations: {citations}\n"
            )
        if fallback:
            header = (
                f'The chapter has no heading that exactly matches '
                f'"{section_spec.name}", so the FULL CHAPTER is provided below. '
                f'FIRST, locate the part of the chapter that plays the role of '
                f'"{section_spec.name}" -- it may sit under a different heading, or '
                f'be an untitled passage such as the chapter\'s opening. Evaluate '
                f'each requirement ONLY against that part. Do NOT pass a requirement '
                f'just because the content appears elsewhere in a section that serves '
                f'a different purpose (e.g. do not credit an overview/introduction '
                f'for material that actually lives in the Problem Statement or '
                f'Significance). If the "{section_spec.name}" role is genuinely '
                f'absent from the chapter, FAIL the requirement. The statistics are '
                f'for the whole chapter, so do not fail length requirements for being long.'
            )
            content_label = f"FULL CHAPTER CONTENT (focus on the '{section_spec.name}' portion)"
        else:
            header = f"SECTION: {section_spec.name}"
            content_label = "SECTION CONTENT"

        system_prompt = self._build_system_prompt()

        # Anchor recency requirements ("recent research", "current literature")
        # to the paper's own submission year -- a 2023 dissertation citing 2021
        # sources was citing recent work, however long ago it was evaluated.
        pub = self.config.current_year or self._publication_year()
        year_note = ""
        if pub:
            year_note = (f"- This dissertation was submitted in {pub}. Judge any "
                         f"recency requirement ('recent research', 'current "
                         f"literature', 'last 5 years') relative to {pub}, NOT "
                         f"today's date: sources from about {pub - 5}-{pub} were "
                         f"recent when this was written.")

        user_prompt = f"""Evaluate this dissertation against the following requirements.
For each check, respond with PASS, WARN, or FAIL, a numeric grade (0-100), and a brief reason.

{header}
{stats_str}

REQUIREMENTS TO CHECK:
{checks_list}

{content_label}:
{section_content}

IMPORTANT:
- This is extracted text from a compiled PDF document.
- PDF extraction may include running headers, page numbers, or repeated titles.
  These are NOT errors -- ignore them when evaluating.
{year_note}
- For length checks, use the pre-calculated page estimate above, and treat it as
  APPROXIMATE. Page counts recovered from a PDF are rough, so apply a generous
  tolerance of about one page: do NOT fail or warn on a length requirement when the
  section is within roughly a page of the target. Only flag length when it is off
  by a wide margin -- e.g., a section meant to be about one page that runs to three,
  or one meant to span several pages that is only a few lines. Being off by about a
  page in either direction is fine.

GRADING SCALE:
- 90-100: Excellent
- 80-89: Good
- 70-79: Acceptable (PASS threshold)
- 60-69: Below expectations (WARN)
- 0-59: Fail

For EACH requirement, provide:
1. "check" - the requirement name
2. "status" - "PASS" (grade >= 70), "WARN" (60-69), "FAIL" (< 60), or "N/A"
3. "grade" - numeric score 0-100 (use null when status is "N/A")
4. "reason" - brief explanation
5. "action" - specific action item if WARN or FAIL, empty string if PASS or N/A
6. "evidence" - a SHORT verbatim quote (at most 25 words) from the content above
   that your judgment rests on, prefixed with the section/heading it sits under
   when identifiable (e.g. "Sampling: 'In total, 66 malicious...'"). When the
   judgment is about something MISSING, write "absent: " plus where you looked.

USE "N/A" ONLY when a requirement is WHOLLY INAPPLICABLE to this study's design --
e.g. human-subjects requirements (informed consent, recruitment, participant
demographics, IRB) for a study with NO human participants, or an OPTIONAL section
that is legitimately not included. Do NOT use "N/A" to excuse a requirement that
partly applies: if any part of it applies, grade that part strictly as
PASS/WARN/FAIL. When in doubt, do NOT use N/A.

HARD RULE for sections marked "(optional)": if the document simply does not
include that section (e.g. no pilot study was conducted), respond "N/A" for
EVERY requirement of that section -- NEVER FAIL a requirement solely because
an optional section was omitted. Grade an optional section's requirements
only when its content actually exists in the document.

RESPOND WITH ONLY THIS JSON:
[
  {{"check": "Requirement Name", "status": "PASS", "grade": 85, "reason": "Explanation", "action": "", "evidence": "Heading: 'short verbatim quote'"}},
  {{"check": "Inapplicable Requirement", "status": "N/A", "grade": null, "reason": "Why it wholly does not apply", "action": "", "evidence": "Methodology: 'quote showing study type'"}}
]"""

        # Retry several times on an empty/unparseable response so a transient LLM
        # blip doesn't drop the whole section to "evaluation failed". Give later
        # attempts a bit more room in case truncation was the cause.
        parsed = None
        for attempt in range(4):
            max_tokens = 3000 if attempt < 2 else 5000
            result_text = self.llm.complete(system_prompt, user_prompt,
                                            temperature=0.1, max_tokens=max_tokens)
            parsed = parse_json_response(result_text)
            if parsed is not None:
                break
            if attempt < 3:
                # Space out retries so a brief API blip (empty/error response)
                # can clear, instead of all four attempts hitting one bad window
                # and dropping the whole section to "evaluation failed".
                time.sleep(1.5 * (attempt + 1))
        if parsed is None:
            return []
        if isinstance(parsed, dict):
            return [parsed]
        return parsed

    def _publication_year(self):
        if not hasattr(self, "_pub_year"):
            try:
                self._pub_year = self.pdf_loader.get_publication_year()
            except Exception:  # noqa: BLE001 - detection is best-effort
                self._pub_year = None
        return self._pub_year

    def _section_heading_offset(self, name: str, start: int = 0) -> Optional[int]:
        """Offset of ``name`` as a heading line in the chapter text (or None).

        Uses the stopword-tolerant pattern so a paper's "Limitations of Study"
        still anchors the rubric's "Limitations of the Study".
        """
        m = section_heading_pattern(name).search(self.chapter_content, start)
        return m.start() if m else None

    def _section_span_text(self, section_spec) -> Optional[str]:
        """The section's text measured to the NEXT rubric section's heading.

        The audit showed length checks mis-measured badly in both directions
        when bounded by layout-detected headings (a 40-page analysis measured
        as 0.9 pages; a mini-summary measured instead of the chapter summary).
        The rubric's own section list is the graded unit, so the span from this
        section's heading to the first later rubric heading is the right
        yardstick. Returns None when this section's heading can't be located.
        """
        start = self._section_heading_offset(section_spec.name)
        if start is None:
            # Tolerate "(optional)"-suffixed rubric names vs. plain headings.
            plain = re.sub(r"\s*\(.*?\)\s*$", "", section_spec.name).strip()
            if plain and plain != section_spec.name:
                start = self._section_heading_offset(plain)
        if start is None:
            return None
        later = []
        for other in self.chapter_spec.sections:
            if other is section_spec:
                continue
            name = re.sub(r"\s*\(.*?\)\s*$", "", other.name).strip()
            off = self._section_heading_offset(name or other.name, start + 1)
            if off is not None and off > start:
                later.append(off)
        end = min(later) if later else len(self.chapter_content)

        # A paper may title a rubric section differently ("Literature Review"
        # for the rubric's "Review of the Literature"), in which case the exact
        # match above never fires and this span absorbs that whole section
        # (the audit's original 22-page Conceptual Framework bug). Trim at the
        # earliest layout-detected heading that fuzzy-matches a DIFFERENT
        # rubric section of this chapter.
        for title in self.pdf_loader.get_text_heading_titles():
            title = (title or "").strip()
            if not title or not self._is_variant_of_other_section(title, section_spec):
                continue
            m = re.search(r'(?m)^[ \t]*' + re.escape(title) + r'[ \t]*$',
                          self.chapter_content[start + 1:end])
            if m:
                end = start + 1 + m.start()
        return self.chapter_content[start:end]

    _HEADING_STOPWORDS = {"of", "the", "a", "an", "and", "to", "for", "in", "on"}

    def _is_variant_of_other_section(self, title: str, current_spec) -> bool:
        """Does ``title`` look like another rubric section under a variant name?

        Token-set comparison with stopwords removed: "Literature Review" is a
        variant of "Review of the Literature"; "Synthesis of Literature" of
        "Synthesis of Literature Findings". A paper's own subsection headings
        ("Workstation Specifications") share no tokens with rubric names and
        are left alone, so a section is never trimmed at its own subsections.
        """
        def toks(s: str) -> set:
            return {w for w in re.findall(r"[a-z]+", s.lower())
                    if w not in self._HEADING_STOPWORDS}
        t = toks(title)
        if not t:
            return False
        for other in self.chapter_spec.sections:
            if other is current_spec:
                continue
            o = toks(re.sub(r"\s*\(.*?\)\s*$", "", other.name))
            if not o:
                continue
            if t <= o or o <= t or len(t & o) / len(t | o) >= 0.75:
                return True
        return False

    def _length_text(self, section_content: str) -> str:
        """A matched section's text truncated at the next real heading.

        Uses the centered/bold headings detected from the PDF layout so length
        is measured over the section itself, not everything the heading-regex
        extract may have over-run into. Falls back to the full text if no
        heading follows (or none were detected).
        """
        titles = self.pdf_loader.get_text_heading_titles()
        if not titles:
            return section_content
        cut = None
        for title in titles:
            title = (title or "").strip()
            if not title:
                continue
            m = re.search(r'(?m)^[ \t]*' + re.escape(title) + r'[ \t]*$', section_content)
            if m and (cut is None or m.start() < cut):
                cut = m.start()
        return section_content[:cut] if cut is not None else section_content

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run_all_checks(self) -> List[CheckResult]:
        ch_num = self.chapter_spec.number
        ch_title = self.chapter_spec.title
        category = f"Chapter {ch_num}"

        print(f"\n{'=' * 70}")
        print(f"CHAPTER {ch_num}: {ch_title.upper()} - COMPLIANCE ANALYSIS")
        print(f"{'=' * 70}")
        print(f"\nDocument: {self.pdf_path.name}")

        if not self.chapter_content:
            print(f"\n  ⚠️  Chapter {ch_num} not found in document")
            self.results.append(CheckResult(
                rule=f"Chapter {ch_num}: {ch_title}",
                status=Status.WARNING,
                message="Chapter not found in document",
                category=category,
            ))
            return self.results

        if not self.llm.available:
            print("\n  ⚠️  LLM not available - skipping checks")
            return self.results

        print(f"\n  LLM: {self.llm.model_id}")

        for section_spec in self.chapter_spec.sections:
            section_content = self.sections.get(section_spec.key, "")
            fallback = False
            if not section_content:
                # Heading not found. Rather than scoring a false "not found",
                # evaluate the requirements against the whole chapter and let the
                # LLM decide whether the content appears anywhere in it.
                section_content = self.chapter_content
                fallback = True

            print(f"\n{'-' * 70}")
            print(f"  {section_spec.name.upper()}")
            print(f"{'-' * 70}")
            if fallback:
                print("  (heading not found; evaluating against the full chapter)")

            words = count_words(section_content)
            pages = estimate_pages(section_content, self.config.words_per_page)
            cites = count_citations(section_content)

            # For a matched section, measure length over the span from this
            # rubric section's heading to the next rubric section's heading --
            # the unit a human would measure. Fall back to the layout-heading
            # cut only when the rubric heading can't be located. The text handed
            # to the LLM is unchanged -- only the length statistic changes.
            length_unreliable = False
            if not fallback:
                span = self._section_span_text(section_spec)
                length_text = span if span is not None else self._length_text(section_content)
                words = count_words(length_text)
                pages = estimate_pages(length_text, self.config.words_per_page)
                # A tiny measured span under a heading whose real content is much
                # larger means the section's material lives under other headings
                # (e.g. per-question analysis sections). No textual method can
                # measure that; grading length on the stub produced audit-confirmed
                # false FAILs, so mark the measurement unreliable instead.
                content_words = count_words(section_content)
                if words < 120 and content_words > 4 * words:
                    length_unreliable = True

            print(f"  {words} words (~{pages:.1f} pages)")
            print(f"  {cites} citations")
            print(f"  Evaluating {len(section_spec.requirements)} requirements...")

            llm_results = self._llm_evaluate_section(section_spec, section_content, words, pages,
                                                     cites, fallback, length_unreliable)
            if llm_results:
                print()
                for r in llm_results:
                    check_name = r.get("check", "Unknown")
                    status_str = r.get("status", "UNKNOWN").upper()
                    reason = r.get("reason", "No reason provided")
                    action = r.get("action", "")
                    grade = r.get("grade", None)

                    if status_str == "PASS":
                        status, icon = Status.PASS, "✅"
                    elif status_str == "WARN":
                        status, icon = Status.WARNING, "⚠️"
                    elif status_str in ("N/A", "NA", "N-A", "NOT APPLICABLE"):
                        status, icon = Status.NA, "➖"
                    else:
                        status, icon = Status.FAIL, "❌"

                    # Deterministic guard: an absent OPTIONAL section is a
                    # legitimate omission -- N/A, never FAIL. (Only in fallback
                    # mode, i.e. the section's heading was never found, so a
                    # present-but-deficient optional section is unaffected.)
                    if (fallback and status == Status.FAIL
                            and optional_section_absent(section_spec.name, reason)):
                        status, icon = Status.NA, "➖"
                        action = ""

                    # An N/A requirement is not graded (it is excluded from the
                    # bucket average), regardless of any number the model returned.
                    if status == Status.NA:
                        grade = None

                    grade_str = f" [{grade}]" if grade is not None else ""
                    print(f"  {icon}{grade_str} {check_name}")
                    print(f"      > {reason}")
                    if action and status not in (Status.PASS, Status.NA):
                        print(f"      Action: {action}")

                    details = {"model": self.model, "source": self.handbook.source}
                    if grade is not None:
                        details["grade"] = grade
                    if action:
                        details["action"] = action
                    evidence = r.get("evidence")
                    if evidence:
                        details["evidence"] = evidence
                    if fallback:
                        details["fallback"] = True

                    self.results.append(CheckResult(
                        rule=f"Ch{ch_num}: {section_spec.name} - {check_name}",
                        status=status,
                        message=reason,
                        category=category,
                        details=details,
                    ))
            else:
                print("  ⚠️  LLM evaluation failed")
                self.llm.stats.failed_pass(f"Ch{ch_num}: {section_spec.name}")
                self.results.append(CheckResult(
                    rule=f"Ch{ch_num}: {section_spec.name}",
                    status=Status.WARNING,
                    message="LLM evaluation failed",
                    category=category,
                ))

        self._print_summary()
        return self.results

    def _print_summary(self):
        print(f"\n{'=' * 70}")
        print(f"CHAPTER {self.chapter_spec.number} SUMMARY")
        print(f"{'=' * 70}")
        passed = sum(1 for r in self.results if r.status == Status.PASS)
        failed = sum(1 for r in self.results if r.status == Status.FAIL)
        warned = sum(1 for r in self.results if r.status == Status.WARNING)
        na = sum(1 for r in self.results if r.status == Status.NA)
        scored = passed + failed + warned
        print(f"\n  ✅ PASSED:   {passed}")
        print(f"  ❌ FAILED:   {failed}")
        print(f"  ⚠️  WARNINGS: {warned}")
        if na:
            print(f"  ➖ N/A:      {na}")
        na_note = f" ({na} N/A excluded)" if na else ""
        print(f"\n  Scored: {scored}{na_note}")
        if scored > 0:
            print(f"  Compliance: {(passed / scored) * 100:.1f}%")
