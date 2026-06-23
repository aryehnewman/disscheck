"""
Handbook parser - extract dissertation requirements from any handbook PDF.

Uses an LLM to read a handbook PDF and produce a structured representation of
its requirements (chapters, sections, formatting rules).

Two-pass strategy:
  Pass 1  Structure discovery: identify the chapter structure from TOC/intro.
  Pass 2  Detail extraction:   for each chapter, extract section requirements.

Results are cached as JSON (validated by a SHA-256 hash of the source PDF) so
re-runs don't re-parse the handbook. The same data model is used to express the
bundled handbook-free defaults, so the checker has a single code path.
"""

from __future__ import annotations

import re
import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional

from .base import PDFContentLoader, parse_json_response
from .llm_provider import LLMProvider
from ..config import Config

# Bump when the cached-JSON shape changes so stale caches can be detected.
REQUIREMENTS_FORMAT_VERSION = 1


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class RequirementSpec:
    """A single checkable requirement for a section."""
    id: str
    name: str
    requirement: str
    category: str = "content"  # content, length, citations, structure


@dataclass
class SectionSpec:
    """Specification for one section within a chapter."""
    key: str
    name: str
    alternative_names: List[str] = field(default_factory=list)
    min_pages: Optional[float] = None
    min_words: Optional[int] = None
    requirements: List[RequirementSpec] = field(default_factory=list)

    def __post_init__(self):
        if self.min_words is None and self.min_pages is not None:
            self.min_words = int(self.min_pages * 250)
        self.requirements = [
            RequirementSpec(**r) if isinstance(r, dict) else r
            for r in self.requirements
        ]


@dataclass
class ChapterSpec:
    """Specification for one chapter from the handbook."""
    number: int
    title: str
    alternative_titles: List[str] = field(default_factory=list)
    sections: List[SectionSpec] = field(default_factory=list)
    min_pages: Optional[int] = None
    description: str = ""

    def __post_init__(self):
        self.sections = [
            SectionSpec(**s) if isinstance(s, dict) else s
            for s in self.sections
        ]


@dataclass
class FormattingSpec:
    """Formatting rules from the handbook."""
    style_guide: str = "APA 7"
    font: Optional[str] = None
    font_size: Optional[str] = None
    margins: Optional[str] = None
    spacing: Optional[str] = None
    citation_style: Optional[str] = None
    required_front_matter: List[str] = field(default_factory=list)
    required_back_matter: List[str] = field(default_factory=list)


@dataclass
class HandbookRequirements:
    """Complete parsed requirements from a handbook (or the bundled defaults)."""
    university_name: str = ""
    program_name: str = ""
    style_guide: str = ""
    degree_level: str = "doctoral"
    chapters: List[ChapterSpec] = field(default_factory=list)
    formatting: FormattingSpec = field(default_factory=FormattingSpec)
    general_requirements: List[str] = field(default_factory=list)
    source: str = "handbook"          # "handbook" | "generic_defaults" | "merged"
    format_version: int = REQUIREMENTS_FORMAT_VERSION
    _source_hash: str = ""

    def __post_init__(self):
        self.chapters = [
            ChapterSpec(**c) if isinstance(c, dict) else c
            for c in self.chapters
        ]
        if isinstance(self.formatting, dict):
            self.formatting = FormattingSpec(**self.formatting)

    def to_json(self) -> dict:
        return asdict(self)

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "HandbookRequirements":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Tolerate older caches lacking newer fields.
        data.pop("format_version", None)
        return cls(**data, format_version=REQUIREMENTS_FORMAT_VERSION)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class HandbookParser:
    """Parses a handbook PDF into structured requirements using an LLM."""

    def __init__(self, handbook_pdf_path: str, config: Optional[Config] = None,
                 model: Optional[str] = None, api_key: Optional[str] = None):
        self.pdf_path = Path(handbook_pdf_path)
        self.pdf_loader = PDFContentLoader(str(self.pdf_path))
        self.config = config or Config()
        self.llm = LLMProvider(model or self.config.model, self.config, api_key)
        self._requirements: Optional[HandbookRequirements] = None

    def _call_llm(self, system_prompt: str, user_prompt: str,
                  temperature: float = 0.1, max_tokens: int = 4000) -> Optional[str]:
        return self.llm.complete(system_prompt, user_prompt,
                                 temperature=temperature, max_tokens=max_tokens)

    def _file_hash(self) -> str:
        h = hashlib.sha256()
        with open(self.pdf_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    # ------------------------------------------------------------------

    def parse(self) -> HandbookRequirements:
        """Extract requirements from the handbook PDF (two passes)."""
        if not self.llm.available:
            raise RuntimeError(
                f"No LLM client available. Set {self.llm.env_key} "
                f"or pass an API key."
            )

        full_text = self.pdf_loader.get_full_text()
        source_hash = self._file_hash()

        print("  Pass 1: Discovering dissertation structure...")
        structure = self._discover_structure(full_text[:15000])
        if not structure:
            raise RuntimeError("Failed to extract structure from handbook.")

        chapters = []
        chapter_infos = structure.get("chapters", [])
        print(f"  Found {len(chapter_infos)} chapters. Extracting requirements...")
        for ch_info in chapter_infos:
            ch_num = ch_info.get("number", len(chapters) + 1)
            ch_title = ch_info.get("title", f"Chapter {ch_num}")
            print(f"    Chapter {ch_num}: {ch_title}...")
            chapter_text = self._find_chapter_handbook_text(full_text, ch_info)
            chapter_spec = self._extract_chapter_requirements(ch_info, chapter_text)
            if chapter_spec:
                chapters.append(chapter_spec)

        print("  Extracting formatting rules...")
        formatting = self._extract_formatting_rules(full_text[:20000])

        # Guard against the structure pass silently dropping a standard chapter
        # (e.g. Chapter 1): backfill any missing doctoral chapter from the bundled
        # generic rubric so no chapter goes unevaluated.
        n_parsed = len(chapters)
        chapters = self._backfill_missing_chapters(chapters)
        source = "merged" if len(chapters) > n_parsed else "handbook"

        self._requirements = HandbookRequirements(
            university_name=structure.get("university_name", "Unknown University"),
            program_name=structure.get("program_name", "Unknown Program"),
            style_guide=structure.get("style_guide", "APA 7"),
            degree_level=structure.get("degree_level", "doctoral"),
            chapters=chapters,
            formatting=formatting or FormattingSpec(),
            general_requirements=structure.get("general_requirements", []),
            source=source,
            _source_hash=source_hash,
        )
        return self._requirements

    def _backfill_missing_chapters(self, chapters: List[ChapterSpec]) -> List[ChapterSpec]:
        """Ensure the standard doctoral chapters 1-5 are present.

        The structure-discovery pass occasionally omits a chapter (observed:
        Chapter 1), which would otherwise leave that chapter silently
        unevaluated. Any missing chapter is filled from the bundled generic
        rubric and the chapters are returned in order.
        """
        present = {c.number for c in chapters}
        missing = [n for n in (1, 2, 3, 4, 5) if n not in present]
        if not missing:
            return chapters

        defaults_path = (Path(__file__).resolve().parent.parent /
                         "defaults" / "generic_dissertation.requirements.json")
        try:
            generic = HandbookRequirements.load(str(defaults_path))
        except Exception:  # noqa: BLE001 - defaults missing/unreadable is non-fatal
            return chapters

        by_num = {c.number: c for c in generic.chapters}
        for n in missing:
            if n in by_num:
                print(f"  Backfilling missing Chapter {n} "
                      f"({by_num[n].title}) from the generic rubric")
                chapters.append(by_num[n])
        chapters.sort(key=lambda c: c.number)
        return chapters

    def _find_chapter_handbook_text(self, full_text: str, ch_info: dict) -> str:
        """Find handbook text relevant to a chapter (last match = real requirements)."""
        ch_num = ch_info.get("number", "")
        ch_title = ch_info.get("title", "")

        pattern = rf"Chapter\s*{ch_num}\s*[:\-–—]?\s*{re.escape(ch_title)}"
        matches = list(re.finditer(pattern, full_text, re.IGNORECASE))
        if not matches:
            matches = list(re.finditer(rf"Chapter\s*{ch_num}\b", full_text, re.IGNORECASE))
        if matches:
            best_start = matches[-1].start()
            return full_text[max(0, best_start - 200): best_start + 10000]
        return full_text[:20000]

    def _discover_structure(self, intro_text: str) -> Optional[dict]:
        system_prompt = (
            "You are an expert academic document analyst. "
            "Extract structured information from university handbooks. "
            "Return ONLY valid JSON."
        )
        user_prompt = f"""Analyze this university handbook text and extract the dissertation structure.

HANDBOOK TEXT:
---
{intro_text}
---

Extract the following information and return as JSON:

{{
  "university_name": "Name of the university",
  "program_name": "Name of the degree program (e.g., 'Doctor of Philosophy in Computer Science')",
  "style_guide": "Required citation/formatting style (e.g., 'APA 7th Edition')",
  "degree_level": "doctoral or masters",
  "chapters": [
    {{
      "number": 1,
      "title": "Chapter title (e.g., 'Introduction')",
      "alternative_titles": ["Other acceptable names for this chapter"],
      "description": "Brief description of what this chapter should contain",
      "min_pages": null
    }}
  ],
  "general_requirements": [
    "Any overall dissertation requirements (e.g., 'minimum 50 scholarly sources')"
  ]
}}

IMPORTANT:
- List ALL chapters the handbook requires for the dissertation
- Include chapter numbers and their exact titles as specified in the handbook
- If page minimums are mentioned, include them
- If the handbook doesn't specify something, use null
- Return valid JSON only"""
        return parse_json_response(self._call_llm(system_prompt, user_prompt, max_tokens=4000))

    def _extract_chapter_requirements(self, ch_info: dict, chapter_text: str) -> Optional[ChapterSpec]:
        ch_num = ch_info.get("number", 0)
        ch_title = ch_info.get("title", f"Chapter {ch_num}")
        system_prompt = (
            "You are an expert academic document analyst specializing in "
            "dissertation requirements. Extract detailed section-level "
            "requirements from handbook text. Return ONLY valid JSON."
        )
        user_prompt = f"""Analyze this handbook text and extract the detailed requirements for Chapter {ch_num}: {ch_title}.

HANDBOOK TEXT ABOUT THIS CHAPTER:
---
{chapter_text[:12000]}
---

For this chapter, identify:
1. All required sections/subsections
2. What each section must contain
3. Any minimum page/word requirements
4. Specific content requirements (e.g., "must include 10+ citations")

Return this JSON structure:

{{
  "number": {ch_num},
  "title": "{ch_title}",
  "alternative_titles": [],
  "min_pages": null,
  "description": "What the handbook says this chapter should accomplish",
  "sections": [
    {{
      "key": "machine_friendly_name",
      "name": "Display Name (e.g., 'Background of the Study')",
      "alternative_names": ["Other acceptable section names"],
      "min_pages": 1.0,
      "requirements": [
        {{
          "id": "short_id",
          "name": "Human-Readable Check Name",
          "requirement": "Detailed description of what to check for",
          "category": "content"
        }}
      ]
    }}
  ]
}}

GUIDELINES:
- Each section should have 2-7 requirements
- Requirements should be specific and evaluable (not vague)
- Category should be one of: content, length, citations, structure
- Always include a length requirement if the handbook specifies page minimums
- The "requirement" field should be detailed enough for an LLM to evaluate against
- Use snake_case for the "key" and "id" fields
- If the handbook doesn't mention a section, don't invent one
- Return valid JSON only"""
        parsed = parse_json_response(self._call_llm(system_prompt, user_prompt, max_tokens=6000))
        if isinstance(parsed, dict):
            return ChapterSpec(**parsed)
        return None

    def _extract_formatting_rules(self, text: str) -> Optional[FormattingSpec]:
        system_prompt = (
            "You are an expert academic document analyst. "
            "Extract formatting rules from university handbooks. "
            "Return ONLY valid JSON."
        )
        user_prompt = f"""Analyze this handbook text and extract all dissertation formatting rules.

HANDBOOK TEXT:
---
{text}
---

Return this JSON structure:

{{
  "style_guide": "APA 7th Edition",
  "font": "Times New Roman",
  "font_size": "12pt",
  "margins": "1 inch all sides",
  "spacing": "double",
  "citation_style": "APA 7",
  "required_front_matter": ["title page", "abstract", "table of contents"],
  "required_back_matter": ["references", "appendices"]
}}

If the handbook doesn't specify a field, use null.
Return valid JSON only."""
        parsed = parse_json_response(self._call_llm(system_prompt, user_prompt, max_tokens=2000))
        if isinstance(parsed, dict):
            return FormattingSpec(**parsed)
        return None

    # ------------------------------------------------------------------
    # Caching
    # ------------------------------------------------------------------

    def save_cached(self, output_path: str = None) -> str:
        if self._requirements is None:
            raise RuntimeError("No requirements to save. Call parse() first.")
        path = output_path or (str(self.pdf_path.with_suffix("")) + ".requirements.json")
        self._requirements.save(path)
        print(f"  Cached requirements to: {path}")
        return path

    @staticmethod
    def load_cached(json_path: str, handbook_pdf_path: str = None) -> HandbookRequirements:
        reqs = HandbookRequirements.load(json_path)
        if handbook_pdf_path and reqs._source_hash:
            h = hashlib.sha256()
            with open(handbook_pdf_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    h.update(chunk)
            if h.hexdigest() != reqs._source_hash:
                print(
                    "  Warning: Handbook PDF has changed since requirements "
                    "were cached. Consider re-parsing with --no-cache."
                )
        return reqs
