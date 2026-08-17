"""
Core primitives shared by every checker.

  - ``Status`` / ``CheckResult``   : the result types
  - text metrics                   : word / citation / page counting
  - ``parse_json_response``        : tolerant JSON extraction from LLM output
  - ``PDFContentLoader``           : chapter/section-aware PDF text extraction
"""

from __future__ import annotations

import re
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

class Status(Enum):
    """Status of a compliance check."""
    PASS = "PASS"
    FAIL = "FAIL"
    WARNING = "WARNING"
    NA = "N/A"          # requirement wholly inapplicable to this study; not graded


@dataclass
class CheckResult:
    """Result of a single compliance check."""
    rule: str
    status: Status
    message: str
    category: str = ""
    details: Dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Text metrics (PDF text is already clean, so these operate on plain text)
# ---------------------------------------------------------------------------

def count_words(text: str) -> int:
    """Count words in already-clean text."""
    return len(text.split())


def estimate_pages(text: str, words_per_page: int = 250) -> float:
    """Estimate page count from word count."""
    return count_words(text) / words_per_page if words_per_page else 0.0


def count_citations(text: str) -> int:
    """Count citations in text, handling common APA-7 and numbered formats.

    - Parenthetical: (Author, 2024), (Author et al., 2024), (Author & Author, 2024)
    - Multiple in one paren group: (Author, 2024; Other, 2023) counts as 2
    - Narrative: Author (2024), Author et al. (2024)
    - Numbered: [1], [2,3], [1-5]
    """
    count = 0

    paren_groups = re.findall(r'\([^)]*\d{4}[^)]*\)', text)
    for group in paren_groups:
        citations_in_group = re.findall(
            r'[A-Z][a-zA-Z]+(?:\s+(?:et\s+al\.?|&\s+[A-Z][a-zA-Z]+))?,\s*\d{4}',
            group,
        )
        count += len(citations_in_group) if citations_in_group else 1

    narrative = re.findall(r'[A-Z][a-zA-Z]+(?:\s+et\s+al\.?)?\s*\(\d{4}\)', text)
    count += len(narrative)

    numbered = re.findall(r'\[\d+(?:[-,]\d+)*\]', text)
    count += len(numbered)

    return count


# ---------------------------------------------------------------------------
# Tolerant JSON parsing for LLM responses
# ---------------------------------------------------------------------------

def _sanitize_json(text: str) -> str:
    """Best-effort repair of common LLM JSON issues (unescaped newlines, etc.)."""
    if not text:
        return text

    text = text.strip()
    if text.startswith("```"):
        first_newline = text.find("\n")
        if first_newline != -1:
            text = text[first_newline + 1:]
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3].rstrip()
    text = re.sub(r"```json?\s*", "", text)
    text = re.sub(r"```\s*", "", text)

    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass

    # Escape literal control chars that appear inside string values.
    result = []
    in_string = False
    escape_next = False
    for char in text:
        if escape_next:
            result.append(char)
            escape_next = False
            continue
        if char == "\\":
            result.append(char)
            escape_next = True
            continue
        if char == '"':
            in_string = not in_string
            result.append(char)
            continue
        if in_string and char == "\n":
            result.append("\\n")
            continue
        if in_string and char == "\r":
            result.append("\\r")
            continue
        if in_string and char == "\t":
            result.append("\\t")
            continue
        result.append(char)
    text = "".join(result)

    # Remove trailing commas before } or ]
    text = re.sub(r",(\s*[}\]])", r"\1", text)
    return text


def parse_json_response(text: str):
    """Parse JSON (object or array) from an LLM response, with fallbacks.

    Returns the parsed value (dict or list) or None if nothing parses.
    """
    if not text:
        return None

    text = text.strip()
    if text.startswith("```"):
        first_newline = text.find("\n")
        if first_newline != -1:
            text = text[first_newline + 1:]
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3].rstrip()

    # 1) direct
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2) sanitized
    try:
        return json.loads(_sanitize_json(text))
    except json.JSONDecodeError:
        pass

    # 3) extract first array
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end > start:
        try:
            return json.loads(_sanitize_json(text[start:end + 1]))
        except json.JSONDecodeError:
            pass

    # 4) extract first object
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(_sanitize_json(text[start:end + 1]))
        except json.JSONDecodeError:
            pass

    return None


# Stopwords a paper's heading may drop relative to the rubric's section name
# ("Limitations of Study" for the rubric's "Limitations of the Study"). An
# exact-only match sent such sections down the whole-chapter fallback, where
# middle-truncation could hide the very section being judged and produce a
# false "does not contain" FAIL.
_SECTION_STOPWORDS = {"of", "the", "a", "an", "and", "to", "for", "in", "on"}


def section_heading_pattern(section_name: str) -> re.Pattern:
    """Heading-line regex for a rubric section name, tolerant of the paper
    omitting stopwords. Non-stopword tokens must all appear, in order."""
    tokens = section_name.split()
    parts = []
    for i, tok in enumerate(tokens):
        esc = re.escape(tok)
        if i == 0:
            parts.append(esc)
        elif tok.lower() in _SECTION_STOPWORDS:
            parts.append(rf"(?:[ \t]+{esc})?")
        else:
            parts.append(rf"[ \t]+{esc}")
    body = "".join(parts)
    return re.compile(
        rf'(?:^|\n)[ \t]*(?:\d+(?:\.\d+)*[ \t.]+)?{body}\b[^\n.]{{0,55}}\n',
        re.IGNORECASE,
    )


# ---------------------------------------------------------------------------
# PDF content loading
# ---------------------------------------------------------------------------

# Primary heading pattern: "Chapter N" followed by a DASH separator (en/em/hyphen).
# Real chapter headings in LaTeX-compiled PDFs read "Chapter 1 - Introduction"
# (dash), whereas the table of contents lists them as "Chapter 1: Introduction"
# (colon). Matching the dash but NOT the colon is what skips the TOC and locks
# onto the real chapter bodies. Including ':' here is a known footgun: it makes
# detection latch onto the first TOC entry instead, so every chapter resolves to
# the first few pages of the document.
_CHAPTER_PATTERN_STRICT = re.compile(r'Chapter\s*(\d+)\s*[–—\-]', re.IGNORECASE)
# Fallback: bare "Chapter N" (used only if the strict form finds nothing).
_CHAPTER_PATTERN_LOOSE = re.compile(r'\bChapter\s*(\d+)\b', re.IGNORECASE)

# A real chapter *heading* at the start of a line: "Chapter N" followed by a
# separator, a capitalised title word, or the end of the line. This is what
# distinguishes a heading ("Chapter 2: Literature Review", "Chapter 2\nLiterature
# Review") from a prose cross-reference ("Chapter 3 introduces the methodology"),
# so the split lands on the real heading -- not on an "Organization of the
# Remaining Chapters" sentence that names the next chapter.
_CHAPTER_HEADING = re.compile(
    r'(?m)^[ \t]*Chapter[ \t]+(\d+)\b'
    r'(?:[ \t]*[:.–—-]|[ \t]*$|[ \t]+[A-Z])'
)

# Standalone back-matter headings. The last chapter has no following "Chapter N"
# boundary, so it would otherwise run to EOF and absorb the reference list and
# appendices -- inflating its length and citation count. Trimming at the first
# of these headings keeps back matter out of the final chapter's text.
_BACK_MATTER_PATTERN = re.compile(
    r'\n[ \t]*(?:References|Bibliography|Works\s+Cited|Appendices|Appendix(?:\s+[A-Z0-9]+)?)[ \t]*\n',
    re.IGNORECASE,
)


class PDFContentLoader:
    """Load and extract chapter/section-aware text from a PDF using PyMuPDF.

    Chapter boundaries are detected by scanning for "Chapter N" headings. The
    strict pattern (requiring a trailing separator) is tried first; if it finds
    nothing, a looser bare-"Chapter N" pattern is used so non-LaTeX PDFs still
    work. A custom pattern can be supplied for unusual documents.
    """

    def __init__(self, pdf_path: str, chapter_pattern: Optional[re.Pattern] = None):
        self.pdf_path = Path(pdf_path)
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {self.pdf_path}")
        self._custom_pattern = chapter_pattern
        self._full_text: Optional[str] = None
        self._pages: Optional[List[str]] = None
        self._chapter_boundaries: Optional[Dict[int, int]] = None
        self._outline: Optional[List] = None       # list of (level, title)
        self._outline_full: Optional[List] = None  # list of (level, title, page0)
        self._page_offsets: Optional[List[int]] = None  # char offset of each page
        self._text_headings: Optional[List[str]] = None  # font-detected headings

    def _load_pdf(self):
        if self._pages is not None:
            return
        try:
            import pymupdf as fitz  # >=1.24 name; `import fitz` warns deprecated
        except ImportError:
            try:
                import fitz  # older PyMuPDF
            except ImportError:
                raise ImportError("PyMuPDF is required. Install with: pip install pymupdf")

        self._pages = []
        doc = fitz.open(self.pdf_path)
        for page in doc:
            self._pages.append(page.get_text() or "")
        # Capture the PDF outline/bookmarks (LaTeX/Word emit these) with their
        # nesting level. These are the document's real headings, used -- with
        # level awareness -- as section boundaries so a section stops at the next
        # heading of the same or higher level (and thus keeps its own subsections).
        try:
            self._outline = []
            self._outline_full = []
            for (level, title, page) in doc.get_toc():
                t = (title or "").strip()
                if not t:
                    continue
                self._outline.append((level, t))
                # PyMuPDF outline pages are 1-based; store a 0-based index.
                self._outline_full.append((level, t, max(0, page - 1)))
        except Exception:  # noqa: BLE001 - no/malformed outline is fine
            self._outline = []
            self._outline_full = []
        # Real (centered, bold) section headings from the page layout. Used only
        # to bound *length* measurements when the PDF has no usable outline, so a
        # section that over-runs into later sections isn't measured as too long.
        self._text_headings = self._detect_centered_headings(doc)
        doc.close()
        self._full_text = "\n\n".join(self._pages)
        # Character offset where each page's text starts within _full_text
        # (pages are joined with a two-character "\n\n" separator).
        self._page_offsets = []
        acc = 0
        for p in self._pages:
            self._page_offsets.append(acc)
            acc += len(p) + 2

    def get_publication_year(self) -> Optional[int]:
        """The year the document was submitted/published, from the front matter.

        Dissertations date their title page ("April 2023"); recency judgments
        ("recent research", "last 5 years") must be made relative to that year,
        not to whenever the evaluation happens to run. Scans the first few pages
        for a month+year (preferred) or a plausible standalone year.
        """
        self._load_pdf()
        from datetime import datetime
        cap = datetime.now().year + 1
        month_year = re.compile(
            r'(?i)\b(?:January|February|March|April|May|June|July|August|'
            r'September|October|November|December)\s*,?\s+((?:19|20)\d{2})\b')
        bare_year = re.compile(r'\b((?:19|20)\d{2})\b')
        head_pages = self._pages[:4]
        for page in head_pages:
            for m in month_year.finditer(page):
                y = int(m.group(1))
                if 1980 <= y <= cap:
                    return y
        # Fallback: the most common plausible year in the front matter (title
        # pages repeat the year; citation years are scattered).
        from collections import Counter
        counts = Counter(int(y) for page in head_pages
                         for y in bare_year.findall(page)
                         if 1980 <= int(y) <= cap)
        if counts:
            return counts.most_common(1)[0][0]
        return None

    def get_outline(self) -> List:
        """The PDF outline as a list of ``(level, title)`` (empty if none)."""
        self._load_pdf()
        return self._outline or []

    def get_outline_titles(self) -> List[str]:
        """Heading titles from the PDF outline/bookmarks (empty if none)."""
        return [title for _level, title in self.get_outline()]

    def _detect_centered_headings(self, doc) -> List[str]:
        """Real section-heading titles inferred from the page layout.

        APA-style dissertations set major (Level 1) headings centered and bold,
        and second-level headings flush-left and bold. We collect both, dropping
        running headers (repeated on many pages), figure/table captions, page
        numbers, and table-of-contents leaders. The result bounds *length*
        measurements only -- never the text sent to the LLM -- so a section whose
        heading wording differs from the rubric isn't measured as absurdly long
        by absorbing every following section.

        Flush-left headings must be fully bold and non-italic: APA sets Level 3/4
        headings (and definition-list terms) bold *italic*, and body prose can
        carry a stray bold word, so requiring the whole line be bold-but-not-
        italic keeps those out of the heading list.
        """
        from collections import Counter
        try:
            cap_re = re.compile(r'(?i)^\s*(?:figure|table)\s+\d')
            freq: Counter = Counter()
            per_page = []  # (page, [(text, is_heading, center_y)])
            for page in doc:
                pw = (page.rect.width or 612.0)
                lines = []
                for block in page.get_text("dict").get("blocks", []):
                    for line in block.get("lines", []):
                        spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
                        if not spans:
                            continue
                        text = "".join(s["text"] for s in spans).strip()
                        # Fraction of characters set bold. Real APA headings are
                        # fully bold (ratio ~1.0); a run-in subheading such as
                        # "Recommendation 1: <full sentence...>" bolds only its
                        # short label (ratio ~0.2) and must NOT count as a section
                        # boundary, or it truncates its parent section's length.
                        nchars = sum(len(s.get("text", "")) for s in spans) or 1
                        bold_chars = sum(len(s.get("text", "")) for s in spans
                                         if int(s.get("flags", 0)) & 16)
                        strongly_bold = (bold_chars / nchars) >= 0.6
                        italic = any(int(s.get("flags", 0)) & 2 for s in spans)
                        x0, y0, x1, y1 = line.get("bbox", (0, 0, 0, 0))
                        centered = abs((x0 + x1) / 2.0 - pw / 2.0) < 30
                        flush_left = x0 <= pw * 0.20
                        # Level 1 headings are centered+bold; Level 2 are flush-
                        # left+bold. Level 3/4 headings and definition-list terms
                        # are bold *italic*, so excluding italic on the flush-left
                        # branch keeps subsection headings out of the boundary set.
                        is_heading = ((strongly_bold and centered) or
                                      (strongly_bold and not italic and flush_left))
                        lines.append((text, is_heading, (y0 + y1) / 2.0))
                        freq[text] += 1
                per_page.append((page, lines))
            repeat_cut = max(3, int(max(1, len(per_page)) * 0.25))

            def is_candidate(text: str) -> bool:
                if not (1 <= len(text.split()) <= 12):
                    return False
                if text[-1] in ".,;:":
                    return False
                if text.isdigit() or re.search(r'\.{3,}', text):
                    return False
                return not (cap_re.match(text) or freq[text] >= repeat_cut)

            titles: List[str] = []
            for page, lines in per_page:
                cands = [(t, cy) for (t, is_heading, cy) in lines
                         if is_heading and is_candidate(t)]
                if not cands:
                    continue
                # Drop candidates inside a detected table -- APA centers a table's
                # column headers (e.g. "Definition"), which would otherwise look
                # like a heading and cut a section short.
                try:
                    import io
                    import contextlib
                    # find_tables prints a one-time notice to stdout; mute it so
                    # it can't corrupt piped/redirected report output.
                    with contextlib.redirect_stdout(io.StringIO()), \
                            contextlib.redirect_stderr(io.StringIO()):
                        rects = [t.bbox for t in page.find_tables().tables]
                except Exception:  # noqa: BLE001 - table finder is best-effort
                    rects = []
                for text, cy in cands:
                    if any(r[1] <= cy <= r[3] for r in rects):
                        continue
                    titles.append(text)
            return titles
        except Exception:  # noqa: BLE001 - layout analysis is best-effort
            return []

    def get_text_heading_titles(self) -> List[str]:
        """Centered/bold section headings detected from the PDF layout."""
        self._load_pdf()
        return self._text_headings or []

    def get_full_text(self) -> str:
        self._load_pdf()
        return self._full_text

    def get_page_count(self) -> int:
        self._load_pdf()
        return len(self._pages)

    def get_page_range_text(self, start_page: int, end_page: int) -> str:
        self._load_pdf()
        return "\n\n".join(self._pages[start_page:end_page])

    def _chapter_heading_offset(self, page_idx: int, num: int) -> Optional[int]:
        """Character offset (in ``_full_text``) of the 'Chapter <num>' heading
        on ``page_idx``, or None if it isn't found on that page."""
        page_text = self._pages[page_idx]
        for m in _CHAPTER_HEADING.finditer(page_text):
            if int(m.group(1)) == num:
                return self._page_offsets[page_idx] + m.start()
        for m in _CHAPTER_PATTERN_LOOSE.finditer(page_text):
            if int(m.group(1)) == num:
                return self._page_offsets[page_idx] + m.start()
        return None

    def _detect_chapter_boundaries(self) -> Dict[int, int]:
        """Map chapter number -> character offset in ``_full_text`` where it
        begins. Character offsets (not page indices) let a chapter keep the tail
        that shares a page with the next chapter's heading, and vice-versa."""
        if self._chapter_boundaries is not None:
            return self._chapter_boundaries

        self._load_pdf()
        offsets = self._page_offsets

        # An explicit custom pattern overrides everything (simple scan).
        if self._custom_pattern is not None:
            found: Dict[int, int] = {}
            for page_idx, page_text in enumerate(self._pages):
                for m in self._custom_pattern.finditer(page_text):
                    found.setdefault(int(m.group(1)), offsets[page_idx] + m.start())
            self._chapter_boundaries = found
            return self._chapter_boundaries

        # 1) Prefer a real PDF outline/bookmarks: they list the real chapter
        # headings with correct pages, skipping the table of contents. Resolve
        # each to the heading's character offset on its page.
        outline_bounds: Dict[int, int] = {}
        for _level, title, page0 in (self._outline_full or []):
            m = _CHAPTER_PATTERN_LOOSE.search(title)
            if m and 0 <= page0 < len(self._pages):
                num = int(m.group(1))
                if num in outline_bounds:
                    continue
                off = self._chapter_heading_offset(page0, num)
                outline_bounds[num] = off if off is not None else offsets[page0]
        if outline_bounds:
            self._chapter_boundaries = outline_bounds
            return self._chapter_boundaries

        # 2) No usable outline: scan page text (skipping the table of contents)
        # for a real "Chapter N" *heading* -- one followed by a title, separator
        # or line end. This excludes both the TOC and prose cross-references such
        # as "Chapter 2 provides a literature review" (a lowercase continuation).
        def looks_like_toc(text: str) -> bool:
            if "table of contents" in text.lower():
                return True
            return len(re.findall(r"\.{4,}\s*\d+", text)) >= 5

        matches: List[tuple] = []
        for page_idx, page_text in enumerate(self._pages):
            if looks_like_toc(page_text):
                continue
            for m in _CHAPTER_HEADING.finditer(page_text):
                matches.append((int(m.group(1)), offsets[page_idx] + m.start()))
        boundaries = self._choose_boundaries(matches, len(self._full_text))

        # 3) Last resort: the original loose scan.
        if not boundaries:
            matches = []
            for page_idx, page_text in enumerate(self._pages):
                for m in _CHAPTER_PATTERN_LOOSE.finditer(page_text):
                    matches.append((int(m.group(1)), offsets[page_idx] + m.start()))
            boundaries = self._choose_boundaries(matches, len(self._full_text))

        self._chapter_boundaries = boundaries
        return self._chapter_boundaries

    @staticmethod
    def _choose_boundaries(matches: List[tuple], text_len: int) -> Dict[int, int]:
        """Pick one offset per chapter from all candidate heading matches.

        A real chapter heading is followed by pages of prose before the next
        "Chapter N" heading appears; table-of-contents entries sit within a few
        dozen characters of each other (and a TOC without dot leaders evades the
        TOC-page check entirely). For each chapter, prefer the earliest candidate
        whose gap to the next candidate (of ANY chapter) is chapter-sized; if no
        candidate qualifies, fall back to the one with the largest gap. This
        stops a dash-separated TOC line ("Chapter 4 - Data Analysis ... 50") from
        beating the real heading and poisoning every boundary around it.
        """
        if not matches:
            return {}
        ordered = sorted(matches, key=lambda t: t[1])
        by_num: Dict[int, List[tuple]] = {}
        for i, (num, off) in enumerate(ordered):
            next_off = ordered[i + 1][1] if i + 1 < len(ordered) else text_len
            by_num.setdefault(num, []).append((off, next_off - off))
        min_gap = 300  # TOC entries cluster far tighter than real chapters
        chosen: Dict[int, int] = {}
        for num, cands in by_num.items():
            real = [off for off, gap in cands if gap >= min_gap]
            chosen[num] = min(real) if real else max(cands, key=lambda c: c[1])[0]
        return chosen

    def get_chapter_text(self, chapter_num: int) -> str:
        """Text from the start of ``chapter_num`` to the next chapter (or EOF)."""
        boundaries = self._detect_chapter_boundaries()
        if chapter_num not in boundaries:
            return ""

        # Bound by the next boundary in DOCUMENT order (not chapter-number
        # order): if a stray boundary was detected out of order -- e.g. a TOC
        # line for a later chapter sitting before this chapter's real heading --
        # numeric ordering would produce an end before the start and silently
        # yield an empty chapter.
        start = boundaries[chapter_num]
        later = [off for off in boundaries.values() if off > start]
        end = min(later) if later else len(self._full_text)
        text = self._full_text[start:end]

        # The last chapter runs to EOF; drop any trailing References/Appendices
        # so back matter isn't counted as part of the chapter's content.
        if not later:
            m = _BACK_MATTER_PATTERN.search(text)
            if m:
                text = text[: m.start()]
        return text

    def get_section_text(self, section_name: str, chapter_num: int = None) -> str:
        """Extract a named section's text (optionally scoped to one chapter)."""
        text = self.get_chapter_text(chapter_num) if chapter_num else self.get_full_text()

        # Match the section name at the start of a heading line, allowing a
        # short trailing remainder so combined headings such as "Research
        # Questions and Theoretical Foundation" still match the rubric's
        # "Research Questions". Forbidding a period in that remainder keeps the
        # pattern from latching onto a prose sentence that merely begins with
        # the section name.
        section_pattern = section_heading_pattern(section_name)
        match = section_pattern.search(text)
        if not match:
            return ""

        start_pos = match.start()
        next_heading = re.compile(
            r'\n\s*(?:Chapter\s+\d+|(?:\d+\.\d+\s+)?[A-Z][a-zA-Z\s]+)\s*\n',
            re.IGNORECASE,
        )
        remaining = text[match.end():]
        next_match = next_heading.search(remaining)
        end_pos = (match.end() + next_match.start()) if next_match else len(text)
        return text[start_pos:end_pos]
