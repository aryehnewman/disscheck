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

    def _load_pdf(self):
        if self._pages is not None:
            return
        try:
            import fitz  # PyMuPDF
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
        doc.close()
        self._full_text = "\n\n".join(self._pages)

    def get_outline(self) -> List:
        """The PDF outline as a list of ``(level, title)`` (empty if none)."""
        self._load_pdf()
        return self._outline or []

    def get_outline_titles(self) -> List[str]:
        """Heading titles from the PDF outline/bookmarks (empty if none)."""
        return [title for _level, title in self.get_outline()]

    def get_full_text(self) -> str:
        self._load_pdf()
        return self._full_text

    def get_page_count(self) -> int:
        self._load_pdf()
        return len(self._pages)

    def get_page_range_text(self, start_page: int, end_page: int) -> str:
        self._load_pdf()
        return "\n\n".join(self._pages[start_page:end_page])

    def _detect_chapter_boundaries(self) -> Dict[int, int]:
        """Map chapter number -> first page index where it begins."""
        if self._chapter_boundaries is not None:
            return self._chapter_boundaries

        self._load_pdf()

        # An explicit custom pattern overrides everything (simple page scan).
        if self._custom_pattern is not None:
            found: Dict[int, int] = {}
            for page_idx, page_text in enumerate(self._pages):
                for match in self._custom_pattern.findall(page_text):
                    found.setdefault(int(match), page_idx)
            self._chapter_boundaries = found
            return self._chapter_boundaries

        # 1) Prefer the PDF outline/bookmarks: they list the real chapter
        # headings with correct page numbers, skipping the table of contents.
        outline_bounds: Dict[int, int] = {}
        for _level, title, page0 in (self._outline_full or []):
            m = _CHAPTER_PATTERN_LOOSE.search(title)
            if m:
                outline_bounds.setdefault(int(m.group(1)), page0)
        if outline_bounds:
            self._chapter_boundaries = outline_bounds
            return self._chapter_boundaries

        # 2) No usable outline: scan page text, but skip the table of contents
        # and match only a "Chapter N" that begins a line. This avoids the TOC
        # (whose pages list every chapter at once, with dotted leaders and page
        # numbers) and inline mentions such as "see Chapter 3".
        def looks_like_toc(text: str) -> bool:
            if "table of contents" in text.lower():
                return True
            return len(re.findall(r"\.{4,}\s*\d+", text)) >= 5

        heading_line = re.compile(r"^\s*Chapter\s+(\d+)\b", re.IGNORECASE)
        boundaries: Dict[int, int] = {}
        for page_idx, page_text in enumerate(self._pages):
            if looks_like_toc(page_text):
                continue
            for line in page_text.splitlines():
                if re.search(r"\.{4,}", line):   # residual dotted-leader line
                    continue
                m = heading_line.match(line)
                if m:
                    boundaries.setdefault(int(m.group(1)), page_idx)

        # 3) Last resort: the original loose page-level scan.
        if not boundaries:
            for page_idx, page_text in enumerate(self._pages):
                for match in _CHAPTER_PATTERN_LOOSE.findall(page_text):
                    boundaries.setdefault(int(match), page_idx)

        self._chapter_boundaries = boundaries
        return self._chapter_boundaries

    def get_chapter_text(self, chapter_num: int) -> str:
        """Text from the start of ``chapter_num`` to the next chapter (or EOF)."""
        boundaries = self._detect_chapter_boundaries()
        if chapter_num not in boundaries:
            return ""

        start_page = boundaries[chapter_num]
        later = [c for c in boundaries if c > chapter_num]
        end_page = boundaries[min(later)] if later else len(self._pages)
        text = self.get_page_range_text(start_page, end_page)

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
        section_pattern = re.compile(
            rf'(?:^|\n)[ \t]*(?:\d+(?:\.\d+)*[ \t.]+)?'
            rf'{re.escape(section_name)}\b[^\n.]{{0,55}}\n',
            re.IGNORECASE,
        )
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
