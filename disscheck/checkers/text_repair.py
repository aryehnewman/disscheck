"""
Repair broken PDF text layers before review.

Two failure modes seen in the dissertation corpus, both fixable without OCR:

1. Fonts embedded without a Unicode map. Word subsets a TrueType font as
   Type0 / Identity-H and sometimes omits the ToUnicode CMap (and strips the
   font's own cmap and glyph names), so extraction yields glyph numbers --
   control characters and shifted ASCII. The glyph *outlines* are still there,
   and they are identical to the same font installed on this machine, whose
   cmap does say which character each outline is. Matching outlines recovers
   the text exactly; glyphs with no match (rare symbols) are dropped.

2. Letter-spaced text. Some PDFs position every character individually and
   even put space characters inside words ("bre ac hes"), so extraction
   returns one letter at a time. Rebuilding words from character positions --
   a word break wherever the gap between neighbouring characters exceeds a
   fraction of the font size, ignoring the PDF's own space characters --
   recovers readable words (a few may stay split).

``quality`` / ``problem`` are the shared tests for whether a text layer can be
reviewed; the thresholds come from the pilot corpus, where readable papers sit
at <=0.05% control characters, <=5% one-letter tokens and >=50% plain
lowercase words, and broken ones far outside.
"""

from __future__ import annotations

import io
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_WORDLIKE = re.compile(r"[a-z]{2,}[.,;:]?")

# Word-gap threshold for letter-spaced text, as a fraction of the font size
# (best dictionary-word rate on the corpus's letter-spaced paper).
LETTER_GAP = 0.22


def quality(text: str) -> dict:
    tokens = text.split()
    n = len(tokens)
    return {
        "words": n,
        "control": (sum(1 for c in text if ord(c) < 32 and c not in "\n\r\t") / len(text))
                   if text else 0.0,
        "wordlike": sum(1 for t in tokens if _WORDLIKE.fullmatch(t)) / n if n else 0.0,
        "one_letter": sum(1 for t in tokens if len(t) == 1 and t.isalpha()) / n if n else 0.0,
    }


def is_garbled(q: dict) -> bool:
    # Few real words is garbling only when it isn't explained by letter-by-
    # letter extraction (which also has almost no multi-letter words).
    return q["control"] > 0.02 or (q["wordlike"] < 0.25 and not is_letter_spaced(q))


def is_letter_spaced(q: dict) -> bool:
    return q["one_letter"] > 0.25


def problem(q: dict) -> Optional[str]:
    """Why a text layer can't be reviewed, or None."""
    if q["words"] < 3000:
        return (f"only {q['words']:,} words of extractable text -- likely a scanned PDF; "
                "it needs OCR before it can be reviewed")
    if is_garbled(q):
        return ("the text layer is garbled (fonts without a Unicode mapping: "
                f"{q['control']:.0%} control characters, {q['wordlike']:.0%} readable words) "
                "and the fonts could not be matched to installed fonts; it needs OCR "
                "before it can be reviewed")
    if is_letter_spaced(q):
        return (f"the text extracts letter by letter ({q['one_letter']:.0%} one-letter "
                "tokens, e.g. 'C Y B E R'); it needs OCR or re-export before it can be "
                "reviewed")
    return None


# ---------------------------------------------------------------------------
# 1. Fonts without a Unicode map: match glyph outlines to installed fonts
# ---------------------------------------------------------------------------

def _font_dirs() -> List[Path]:
    if sys.platform.startswith("win"):
        dirs = [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
                Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts"]
    elif sys.platform == "darwin":
        dirs = [Path("/System/Library/Fonts"), Path("/Library/Fonts"),
                Path.home() / "Library" / "Fonts"]
    else:
        dirs = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"),
                Path.home() / ".fonts", Path.home() / ".local" / "share" / "fonts"]
    return [d for d in dirs if d.is_dir()]


_FONT_INDEX: Optional[Dict[str, Tuple[str, int]]] = None


def _installed_fonts() -> Dict[str, Tuple[str, int]]:
    """PostScript name -> (font file, index in collection), built once."""
    global _FONT_INDEX
    if _FONT_INDEX is not None:
        return _FONT_INDEX
    from fontTools.ttLib import TTFont, TTCollection
    index: Dict[str, Tuple[str, int]] = {}
    for d in _font_dirs():
        for f in d.rglob("*"):
            if f.suffix.lower() not in (".ttf", ".otf", ".ttc"):
                continue
            try:
                fonts = (TTCollection(str(f), lazy=True).fonts if f.suffix.lower() == ".ttc"
                         else [TTFont(str(f), lazy=True)])
                for i, font in enumerate(fonts):
                    ps = font["name"].getDebugName(6)
                    if ps:
                        index.setdefault(ps, (str(f), i))
            except Exception:  # noqa: BLE001 - unreadable font files are skipped
                continue
    _FONT_INDEX = index
    return index


def _outline_key(font, gname):
    """Shape signature of one glyph: advance width + point coordinates."""
    glyf = font["glyf"]
    g = glyf[gname]
    adv = font["hmtx"][gname][0]
    if g.numberOfContours == 0:
        return (adv, ())
    if g.isComposite():
        return (adv, tuple(c.glyphName for c in g.components))
    coords, _ends, _flags = g.getCoordinates(glyf)
    return (adv, tuple(coords))


def _shape(font, gname):
    """Coarse shape for near-matching across font versions: advance width,
    contour count, and the point coordinates (quadratic TrueType outlines)."""
    glyf = font["glyf"]
    g = glyf[gname]
    adv = font["hmtx"][gname][0]
    if g.numberOfContours <= 0 or g.isComposite():
        return adv, g.numberOfContours, ()
    coords, _ends, _flags = g.getCoordinates(glyf)
    return adv, g.numberOfContours, tuple(coords)


# Near-match tolerance: mean point distance, in font units (TNR/Calibri use
# 2048 units per em, so this is ~1% of the em -- version-to-version hinting
# tweaks, far below the difference between two letters).
_NEAR_TOL = 24.0

_REF_MAPS: Dict[str, Tuple[Dict[tuple, str], Dict[tuple, list]]] = {}


def _reference_map(ps_name: str):
    """(exact outline signature -> char, (advance, contours, npoints) ->
    [(coords, char)]) for the installed copy of ``ps_name``."""
    if ps_name in _REF_MAPS:
        return _REF_MAPS[ps_name]
    exact: Dict[tuple, str] = {}
    near: Dict[tuple, list] = {}
    hit = _installed_fonts().get(ps_name)
    if hit:
        from fontTools.ttLib import TTFont
        try:
            ref = TTFont(hit[0], fontNumber=hit[1])
            if "glyf" in ref:
                # Lowest code point wins a shared shape (U+0020 over U+00A0).
                for code, gname in sorted(ref.getBestCmap().items()):
                    try:
                        exact.setdefault(_outline_key(ref, gname), chr(code))
                        adv, ncont, coords = _shape(ref, gname)
                        if coords:
                            near.setdefault((adv, ncont, len(coords)), []).append(
                                (coords, chr(code)))
                    except Exception:  # noqa: BLE001
                        continue
        except Exception:  # noqa: BLE001
            exact, near = {}, {}
    _REF_MAPS[ps_name] = (exact, near)
    return _REF_MAPS[ps_name]


def _near_match(near, emb, gname) -> Optional[str]:
    """Closest installed glyph with the same advance, contour and point counts,
    if its mean point distance is within tolerance and clearly the best."""
    adv, ncont, coords = _shape(emb, gname)
    if not coords:
        return None
    best = []
    for dadv in (0, -1, 1, -2, 2):
        for ref_coords, ch in near.get((adv + dadv, ncont, len(coords)), []):
            d = sum(abs(a[0] - b[0]) + abs(a[1] - b[1])
                    for a, b in zip(coords, ref_coords)) / len(coords)
            best.append((d, ch))
    if not best:
        return None
    best.sort()
    d, ch = best[0]
    if d > _NEAR_TOL:
        return None
    if len(best) > 1 and best[1][0] - d < 4 and best[1][1] != ch:
        return None                       # ambiguous between two letters
    return ch


def _font_table(doc, xref: int) -> Tuple[str, Optional[Dict[int, str]], int]:
    """(PostScript name, glyph id -> char, glyph count) for one embedded font."""
    from fontTools.ttLib import TTFont
    name, ext, _typ, buf = doc.extract_font(xref)
    ps = name.split("+", 1)[-1]
    if ext != "ttf" or not buf:
        return ps, None, 0
    try:
        emb = TTFont(io.BytesIO(buf))
        order = emb.getGlyphOrder()
    except Exception:  # noqa: BLE001
        return ps, None, 0
    exact, near = _reference_map(ps)
    if not exact:
        return ps, None, len(order)
    table: Dict[int, str] = {}
    glyf = emb["glyf"] if "glyf" in emb else None
    for gid, gname in enumerate(order):
        try:
            ch = exact.get(_outline_key(emb, gname)) or _near_match(near, emb, gname)
        except Exception:  # noqa: BLE001
            ch = None
        if not ch and gid and glyf is not None and glyf[gname].numberOfContours == 0 \
                and emb["hmtx"][gname][0] > 0:
            ch = " "        # a blank glyph with an advance is whitespace (thin space etc.)
        if ch:
            table[gid] = ch
    return ps, table, len(order)


# --- Type1 / CFF subsets: glyph names are opaque ("g45"), outlines are cubic,
# so match rendered shapes instead of coordinates. ---------------------------

_RASTER = 48            # bitmap size; glyphs drawn at true size/position in it


class _PolyPen:
    """Flatten a glyph outline into polygons (one per contour)."""

    def __init__(self, glyphset=None):
        from fontTools.pens.basePen import BasePen

        outer = self

        class _Pen(BasePen):
            def _moveTo(self, p):
                outer.polys.append([p])

            def _lineTo(self, p):
                outer.polys[-1].append(p)

            def _curveToOne(self, p1, p2, p3):
                p0 = outer.polys[-1][-1]
                for i in range(1, 9):
                    t = i / 8
                    mt = 1 - t
                    outer.polys[-1].append((
                        mt ** 3 * p0[0] + 3 * mt * mt * t * p1[0] + 3 * mt * t * t * p2[0] + t ** 3 * p3[0],
                        mt ** 3 * p0[1] + 3 * mt * mt * t * p1[1] + 3 * mt * t * t * p2[1] + t ** 3 * p3[1]))

            def _qCurveToOne(self, p1, p2):
                p0 = outer.polys[-1][-1]
                for i in range(1, 9):
                    t = i / 8
                    mt = 1 - t
                    outer.polys[-1].append((
                        mt * mt * p0[0] + 2 * mt * t * p1[0] + t * t * p2[0],
                        mt * mt * p0[1] + 2 * mt * t * p1[1] + t * t * p2[1]))

        self.polys: List[list] = []
        self.pen = _Pen(glyphset)


def _raster(polys, upem: float):
    """Even-odd fill of the outline into a _RASTER-square bitmap covering the
    em box (x 0..upem, y -0.25..1.0 upem), as a frozenset of set pixels."""
    from PIL import Image, ImageChops, ImageDraw
    img = Image.new("1", (_RASTER, _RASTER), 0)
    sx = _RASTER / upem
    sy = _RASTER / (1.25 * upem)
    for poly in polys:
        if len(poly) < 3:
            continue
        layer = Image.new("1", (_RASTER, _RASTER), 0)
        ImageDraw.Draw(layer).polygon(
            [(x * sx, (upem - y) * sy) for x, y in poly], fill=1)
        img = ImageChops.logical_xor(img, layer)
    data = img.getdata()
    return frozenset(i for i, v in enumerate(data) if v)


_RASTER_REFS: Dict[str, list] = {}


def _raster_refs(ps_name: str) -> list:
    """[(advance in 1/1000 em, bitmap, char)] for the installed font's basic
    Latin, Latin-1 and general punctuation."""
    if ps_name in _RASTER_REFS:
        return _RASTER_REFS[ps_name]
    refs: list = []
    hit = _installed_fonts().get(ps_name)
    if hit:
        from fontTools.ttLib import TTFont
        try:
            ref = TTFont(hit[0], fontNumber=hit[1])
            gs = ref.getGlyphSet()
            upem = ref["head"].unitsPerEm
            for code, gname in sorted(ref.getBestCmap().items()):
                if not (0x20 <= code <= 0x17F or 0x2010 <= code <= 0x2044):
                    continue
                pp = _PolyPen(gs)
                gs[gname].draw(pp.pen)
                adv = round(ref["hmtx"][gname][0] * 1000 / upem)
                refs.append((adv, _raster(pp.polys, upem), chr(code)))
        except Exception:  # noqa: BLE001
            refs = []
    _RASTER_REFS[ps_name] = refs
    return refs


def _type1_table(doc, xref: int) -> Tuple[str, Optional[Dict[int, str]], int]:
    """(PostScript name, code -> char, codes) for a Type1/CFF subset whose
    /Differences name glyphs opaquely, by matching rendered glyph shapes."""
    from fontTools.cffLib import CFFFontSet
    name, ext, _typ, buf = doc.extract_font(xref)
    ps = name.split("+", 1)[-1]
    enc = doc.xref_get_key(xref, "Encoding")
    if ext != "cff" or not buf or enc[0] != "xref":
        return ps, None, 0
    diffs = doc.xref_get_key(int(enc[1].split()[0]), "Differences")[1]
    code_names: Dict[int, str] = {}
    code = None
    for tok in re.findall(r"/[^\s/\[\]]+|\d+", diffs):
        if tok.startswith("/"):
            if code is not None:
                code_names[code] = tok[1:]
                code += 1
        else:
            code = int(tok)
    widths = doc.xref_get_key(xref, "Widths")[1]
    first = int(doc.xref_get_key(xref, "FirstChar")[1] or 0)
    wlist = [float(w) for w in re.findall(r"[\d.]+", widths)]
    refs = _raster_refs(ps)
    if not refs or not code_names:
        return ps, None, len(code_names)
    cff = CFFFontSet()
    cff.decompile(io.BytesIO(buf), None)
    top = cff[cff.fontNames[0]]
    cs = top.CharStrings
    table: Dict[int, str] = {}
    for c, gname in code_names.items():
        if gname not in cs:
            continue
        width = wlist[c - first] if 0 <= c - first < len(wlist) else None
        pp = _PolyPen(None)
        try:
            cs[gname].draw(pp.pen)
        except Exception:  # noqa: BLE001
            continue
        if not pp.polys:                      # empty outline: space-like
            table[c] = " "
            continue
        bmp = _raster(pp.polys, 1000.0)
        scored = []
        for adv, rbmp, ch in refs:
            if width is not None and abs(adv - width) > 12:
                continue
            union = len(bmp | rbmp) or 1
            scored.append((len(bmp & rbmp) / union, ch))
        scored.sort(reverse=True)
        if not scored or scored[0][0] < 0.75:
            continue
        # Identical shapes ('D' / 'Đ' / 'Ð', '-' / U+2010 / soft hyphen) tie;
        # among near-ties prefer ASCII, then common typography, then the rest.
        close = [ch for s, ch in scored if scored[0][0] - s < 0.04]
        table[c] = min(close, key=_char_preference)
    return ps, table, len(code_names)


_TYPOGRAPHY = "–—‘’“”•…"


def _char_preference(ch: str):
    if ch.isascii():
        return (0, ord(ch))
    if ch in _TYPOGRAPHY:
        return (1, _TYPOGRAPHY.index(ch))
    return (2, ord(ch))


def _code_widths(doc, xref: int, ftype: str) -> Dict[int, float]:
    """code -> advance width in 1/1000 em, as the PDF font declares it. Used to
    tell apart same-named subsets: the right one matches the widths of the
    characters actually set on the page."""
    try:
        if ftype == "Type1":
            first = int(doc.xref_get_key(xref, "FirstChar")[1] or 0)
            widths = [float(w) for w in
                      re.findall(r"[\d.]+", doc.xref_get_key(xref, "Widths")[1])]
            return {first + i: w for i, w in enumerate(widths)}
        from fontTools.ttLib import TTFont
        _name, _ext, _typ, buf = doc.extract_font(xref)
        font = TTFont(io.BytesIO(buf))
        upem = font["head"].unitsPerEm or 1000
        hmtx = font["hmtx"]
        return {gid: hmtx[g][0] * 1000 / upem for gid, g in enumerate(font.getGlyphOrder())}
    except Exception:  # noqa: BLE001
        return {}


def decode_unmapped_fonts(doc) -> Optional[Tuple[List[str], str]]:
    """Re-extract every page, decoding characters of Identity-H fonts that have
    no Unicode map via outline matching. Returns (pages, summary) or None when
    no font could be matched."""
    tables: Dict[int, Tuple[str, Optional[Dict[int, str]], int]] = {}
    widths: Dict[int, Dict[int, float]] = {}
    pages: List[str] = []
    n_chars = n_decoded = 0
    for page in doc:
        # A page can carry several subsets of the same font (running header vs
        # body), each numbering its glyphs differently; spans only name the
        # font, so every same-named subset is a candidate for a span.
        by_name: Dict[str, List[Tuple[Dict[int, str], Dict[int, float]]]] = {}
        for xref, ext, ftype, basefont, _name, encoding, *_ in page.get_fonts(full=True):
            if ftype == "Type0" and "Identity" in (encoding or ""):
                builder = _font_table
            elif ftype == "Type1" and ext == "cff":
                builder = _type1_table
            else:
                continue
            if xref not in tables:
                try:
                    tables[xref] = builder(doc, xref)
                except Exception:  # noqa: BLE001 - one bad font must not stop the rest
                    tables[xref] = (basefont.split("+", 1)[-1], None, 0)
                if xref not in widths and tables[xref][1]:
                    widths[xref] = _code_widths(doc, xref, ftype)
            ps, table, _n = tables[xref]
            if table:
                by_name.setdefault(ps, []).append((table, widths.get(xref, {})))
        lines: List[str] = []
        for block in page.get_text("rawdict").get("blocks", []):
            for line in block.get("lines", []):
                text = ""
                for span in line.get("spans", []):
                    all_chars = span.get("chars", [])
                    candidates = by_name.get(span.get("font", ""))
                    if candidates:
                        # Spaces PyMuPDF inserts into wide (justified) gaps are
                        # real U+0020, not glyph codes -- decoding them as
                        # code 32 turned them into "C". Keep them as spaces.
                        chars = [ch for ch in all_chars if not ch.get("synthetic")]
                        codes = [ch["c"] for ch in chars]
                        size = span.get("size") or 10
                        set_widths = [(ch["bbox"][2] - ch["bbox"][0]) * 1000 / size for ch in chars]
                        decoded = iter(_best_decoding(codes, set_widths, candidates))
                        n_chars += len(codes)
                        pieces = [" " if ch.get("synthetic") else next(decoded) for ch in all_chars]
                        n_decoded += sum(1 for ch, p in zip(all_chars, pieces)
                                         if p and not ch.get("synthetic"))
                        text += "".join(pieces)
                    else:
                        text += "".join(ch["c"] for ch in all_chars
                                        if not (len(ch["c"]) == 1 and ord(ch["c"]) < 32))
                lines.append(text)
        pages.append("\n".join(lines) + ("\n" if lines else ""))
    matched = sum(1 for _ps, t, _n in tables.values() if t)
    if not matched:
        return None
    summary = (f"decoded {matched} embedded font subset(s) without a Unicode map by matching "
               f"glyph outlines to installed fonts ({n_decoded:,} of {n_chars:,} characters "
               "recovered)")
    return pages, summary


def _decode_span(codes: List[str], table: Dict[int, str]) -> List[str]:
    return [table.get(ord(c), "") for c in codes]


def _best_decoding(codes: List[str], set_widths: List[float], candidates) -> List[str]:
    """Decode a span with whichever same-named subset each character came
    from: the subset whose declared widths match the widths the characters
    were set at, then the one that reads most like English. (Drawn glyph
    indices don't help: these subsets number glyphs identically, code - 1.)"""
    if len(candidates) == 1:
        return _decode_span(codes, candidates[0][0])

    def fits(cw, c, w):
        return ord(c) in cw and abs(cw[ord(c)] - w) <= 0.06 * cw[ord(c)] + 5

    def width_fit(cw):
        return sum(1 for c, w in zip(codes, set_widths) if fits(cw, c, w))

    best = max(candidates, key=lambda tw: (width_fit(tw[1]),
                                           _span_score(_decode_span(codes, tw[0]))))
    # One span can mix subsets ("(API)": parentheses from one, letters from
    # another) when they share a name and size; a character whose set width
    # only another subset declares is decoded with that subset.
    # A character whose width fits no subset that decodes it is dropped rather
    # than borrowing a letter from a subset whose width says it is not that
    # letter (that turned thin spaces into "C").
    out = []
    for c, w in zip(codes, set_widths):
        table, cw = best
        if not fits(cw, c, w):
            decoding = next((t2 for t2, cw2 in candidates
                             if fits(cw2, c, w) and ord(c) in t2), None)
            if decoding is not None:
                table = decoding
            elif any(fits(cw2, c, w) for _t2, cw2 in candidates):
                table = {}
        out.append(table.get(ord(c), ""))
    return out


_COMMON_WORDS = frozenset(
    "the of and to in a is that for with as on by this are be was it from or an at which "
    "their were not have has can study research data these they such more also been would "
    "other may than into its between each how when all one two used use who what about "
    "most some both through well during within there only over however while after".split())


def _span_score(decoded: List[str]):
    """Prefer the subset whose decoding reads as English: common words first
    (a wrong subset still yields letters, but rarely real words), then plain
    lowercase words, then characters decoded."""
    text = "".join(decoded).lower()
    words = re.findall(r"[a-z]+", text)
    return (sum(1 for w in words if w in _COMMON_WORDS),
            sum(1 for t in text.split() if _WORDLIKE.fullmatch(t)),
            sum(1 for c in decoded if c))


# ---------------------------------------------------------------------------
# 2. Letter-spaced text: rebuild words from character positions
# ---------------------------------------------------------------------------

def rebuild_letter_spaced(doc, gap: float = LETTER_GAP) -> Tuple[List[str], str]:
    pages: List[str] = []
    for page in doc:
        lines: List[str] = []
        for block in page.get_text("rawdict").get("blocks", []):
            for line in block.get("lines", []):
                text, prev_x1 = "", None
                for span in line.get("spans", []):
                    size = span.get("size", 10) or 10
                    for ch in span.get("chars", []):
                        if ch["c"].isspace():
                            continue           # the PDF's own spaces are unreliable here
                        x0, _y0, x1, _y1 = ch["bbox"]
                        if prev_x1 is not None and x0 - prev_x1 > gap * size:
                            text += " "
                        text += ch["c"]
                        prev_x1 = x1
                # Spaced-out capitals ("C H A P T E R  1") survive the gap
                # rule; close up any run of 3+ single capitals.
                text = _SPACED_CAPS.sub(lambda m: m.group(0).replace(" ", ""), text)
                # ...and a split "C ha pter" at the start of a line, so the
                # chapter headings are found.
                text = _SPACED_CHAPTER.sub(r"\1Chapter", text)
                lines.append(text)
        pages.append("\n".join(lines) + ("\n" if lines else ""))
    return pages, ("rebuilt letter-spaced text from character positions "
                   "(a few words may stay split)")


_SPACED_CAPS = re.compile(r"\b(?:[A-Z] ){2,}[A-Z]\b")
_SPACED_CHAPTER = re.compile(r"^(\s*)C ?h ?a ?p ?t ?e ?r(?=\s*\d)")


def repair(doc, pages: List[str]) -> Tuple[List[str], Optional[str]]:
    """Return (pages, note): repaired pages when the text layer is broken and a
    repair makes it reviewable, else the original pages. ``note`` describes
    the repair applied (None if none)."""
    q = quality("".join(pages))
    if q["words"] >= 3000 and is_garbled(q):
        try:
            fixed = decode_unmapped_fonts(doc)
        except Exception:  # noqa: BLE001 - repair is best-effort
            fixed = None
        if fixed and problem(quality("".join(fixed[0]))) is None:
            return fixed[0], fixed[1]
    elif is_letter_spaced(q):
        fixed_pages, note = rebuild_letter_spaced(doc)
        if problem(quality("".join(fixed_pages))) is None:
            return fixed_pages, note
    return pages, None
