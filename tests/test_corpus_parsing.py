"""
Chapter-split regression over a real corpus (opt-in, deterministic, no API).

The dissertation PDFs are not part of the repository. Point the test at a
folder of them to check that every readable paper splits into its chapters
with no split problems (see disscheck.checkers.base.chapter_split_warnings)
and that every chapter starts on a "Chapter N" heading:

    DISSCHECK_CORPUS="path/to/pdfs" pytest tests/test_corpus_parsing.py -q

Several folders can be given, separated by os.pathsep (";" on Windows).
PDFs whose text layer is unreadable (garbled fonts, letter-by-letter
extraction, scans) are reported as xfail -- the tool refuses them before any
API call. Papers known to defeat automatic splitting (e.g. no "Chapter"
labels at all) can be listed one file stem per line in a file named by
DISSCHECK_CORPUS_EXPECTED_ISSUES; they are xfail too.
"""

import os
from pathlib import Path

import pytest

from disscheck.checkers.base import PDFContentLoader, chapter_split_warnings

_DIRS = [Path(d) for d in os.environ.get("DISSCHECK_CORPUS", "").split(os.pathsep) if d]
_PDFS = sorted(p for d in _DIRS for p in d.glob("*.pdf")
               if not p.name.startswith("ProQuestDocuments"))
_KNOWN = set()
if os.environ.get("DISSCHECK_CORPUS_EXPECTED_ISSUES"):
    _KNOWN = {ln.strip() for ln in Path(os.environ["DISSCHECK_CORPUS_EXPECTED_ISSUES"])
              .read_text(encoding="utf-8").splitlines()
              if ln.strip() and not ln.startswith("#")}

pytestmark = pytest.mark.skipif(not _PDFS, reason="set DISSCHECK_CORPUS to a folder of PDFs")


@pytest.mark.parametrize("pdf", _PDFS, ids=[p.stem for p in _PDFS])
def test_paper_splits_into_chapters_cleanly(pdf):
    loader = PDFContentLoader(str(pdf))
    unreadable = loader.text_layer_problem()
    if unreadable:
        pytest.xfail(f"unreadable text layer: {unreadable}")
    if pdf.stem in _KNOWN:
        pytest.xfail("listed in DISSCHECK_CORPUS_EXPECTED_ISSUES")
    cmap = loader.chapter_map()
    problems, _ = chapter_split_warnings(cmap)
    bounds = loader._detect_chapter_boundaries()
    for num in sorted(bounds, key=bounds.get):
        head = loader.get_chapter_text(num).lstrip()[:40]
        if not head.lower().startswith("chapter"):
            problems.append(f"Ch{num} does not start on a Chapter heading: {head[:30]!r}")
    detail = "  ".join(f"Ch{n} p{c['first_page']}-{c['last_page']} ({c['words']}w)"
                       for n, c in cmap.items())
    assert not problems, f"{'; '.join(problems)}\n    {detail}"
