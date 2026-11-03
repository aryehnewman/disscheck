"""Prepare a dissertation PDF for review: full text with page markers, one file per chapter, and a chapter map.

Uses disscheck's own loader (text-layer repair, chapter detection) when this skill sits inside the disscheck
repository or disscheck is installed; otherwise falls back to plain PyMuPDF extraction with no chapter split.

usage: python prepare.py DISSERTATION.pdf OUT_DIR
writes OUT_DIR/full.txt, OUT_DIR/ch1.txt ... (when chapters are found) and OUT_DIR/chapters.json
"""
import json
import sys
from pathlib import Path

pdf, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # the disscheck repo root, if we are inside it

info = {"pdf": pdf.name}
try:
    from disscheck.checkers.base import PDFContentLoader, chapter_split_warnings

    loader = PDFContentLoader(str(pdf))
    loader._load_pdf()
    pages = list(loader._pages)
    info["text_repair"] = loader.text_repair_note
    info["text_layer_problem"] = loader.text_layer_problem()
    info["year"] = loader.get_publication_year()
    cmap = loader.chapter_map()
    problems, notes = chapter_split_warnings(cmap)
    info["chapters"] = {str(k): v for k, v in cmap.items()}
    info["split_problems"], info["split_notes"] = problems, notes
    for n in cmap:
        (out / f"ch{n}.txt").write_text(loader.get_chapter_text(n), encoding="utf-8")
    info["loader"] = "disscheck"
except ImportError:
    import fitz

    pages = [p.get_text() or "" for p in fitz.open(pdf)]
    info["loader"] = "pymupdf (no chapter split; read full.txt)"
    info["chapters"] = {}

(out / "full.txt").write_text("\n".join(f"[page {i + 1}]\n{t}" for i, t in enumerate(pages)), encoding="utf-8")
info["pages"] = len(pages)
info["words"] = sum(len(t.split()) for t in pages)
(out / "chapters.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print(json.dumps({k: info[k] for k in ("pages", "words", "loader")} | {"chapters": list(info["chapters"])}))
if info.get("split_problems"):
    print("chapter split problems:", "; ".join(info["split_problems"]))
if info.get("text_layer_problem"):
    print("TEXT LAYER PROBLEM:", info["text_layer_problem"])
