"""
Smoke tests that run without any API key.

They exercise everything except live LLM calls: config, the bundled defaults,
JSON parsing, scoring/verdict logic, the rating-sheet export, and (if present)
PDF chapter detection on the sample handbook.
"""

import csv
from pathlib import Path

import pytest

from disscheck import Config, Evaluator, Status, CheckResult
from disscheck.config import get_available_providers
from disscheck.checkers.base import parse_json_response, count_citations
from disscheck.checkers.llm_provider import LLMProvider
from disscheck.checkers.scoring import Scorer
from disscheck.checkers.handbook_parser import HandbookRequirements
from disscheck.reporting.rating_sheet import build_feedback_items, write_rating_csv

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = REPO_ROOT / "examples"


# --- config ---------------------------------------------------------------

def test_config_defaults_and_overrides():
    cfg = Config()
    assert cfg.model in cfg.models
    assert cfg.model_spec().provider in {"openai", "anthropic", "google"}
    assert cfg.year() >= 2024
    cfg2 = Config.from_env(model="claude", enable_committee=False)
    assert cfg2.model == "claude"
    assert cfg2.enable_committee is False


def test_provider_registry_runs():
    # Should not raise even with no keys set.
    providers = get_available_providers()
    assert isinstance(providers, dict)


# --- bundled defaults ------------------------------------------------------

def test_bundled_default_rubric_loads():
    reqs = Evaluator().load_default_requirements()
    assert isinstance(reqs, HandbookRequirements)
    assert reqs.source == "generic_defaults"
    numbers = [c.number for c in reqs.chapters]
    assert numbers == [1, 2, 3, 4, 5]
    # Every section has at least one evaluable requirement.
    for ch in reqs.chapters:
        assert ch.sections
        for s in ch.sections:
            assert s.requirements, f"{ch.title}/{s.name} has no requirements"


def test_requirements_roundtrip(tmp_path):
    reqs = Evaluator().load_default_requirements()
    p = tmp_path / "r.json"
    reqs.save(str(p))
    loaded = HandbookRequirements.load(str(p))
    assert len(loaded.chapters) == len(reqs.chapters)
    assert loaded.chapters[0].sections[0].requirements[0].name


# --- JSON parsing ----------------------------------------------------------

def test_parse_json_response_handles_fences_and_arrays():
    assert parse_json_response('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_response('[{"x": 1}, {"x": 2}]') == [{"x": 1}, {"x": 2}]
    assert parse_json_response("not json at all") is None
    # trailing comma + stray prose
    assert parse_json_response('here: {"a": 1,}') == {"a": 1}


def test_count_citations():
    text = "As shown (Smith, 2020; Lee & Park, 2019), and Jones (2021) found [3]."
    assert count_citations(text) >= 3


# --- LLM provider without keys --------------------------------------------

def test_llm_provider_unavailable_without_key(monkeypatch):
    for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    p = LLMProvider("gemini", Config())
    assert p.available is False
    assert p.complete("sys", "user") is None


# --- scoring / verdict -----------------------------------------------------

def _sample_results():
    return [
        CheckResult("Ch1: Background - Topic", Status.PASS, "ok", "Chapter 1", {"grade": 90}),
        CheckResult("Ch1: Problem - Gap", Status.FAIL, "no clear gap", "Chapter 1",
                    {"grade": 40, "action": "State the research gap explicitly."}),
        CheckResult("Ch2: Review - Synthesis", Status.WARNING, "more synthesis needed",
                    "Chapter 2", {"grade": 65, "action": "Synthesize across sources."}),
        CheckResult("Chapter 1: Grammar", Status.PASS, "clean", "Quality", {"grade": 88}),
    ]


def test_scorer_produces_verdict_and_actions():
    result = Scorer(_sample_results(), config=Config()).compute()
    assert 0 <= result.overall_grade <= 100
    assert result.verdict is not None
    assert result.verdict.status in {"PASS", "REVISE", "FAIL"}
    # The FAIL with grade<50 should be a critical action and sorted first.
    assert result.verdict.priority_actions[0].severity == "critical"


# --- rating sheet ----------------------------------------------------------

def test_rating_sheet_export(tmp_path):
    items = build_feedback_items(_sample_results(), include_pass=False)
    # Only WARN/FAIL by default -> 2 items.
    assert len(items) == 2
    assert all(it["status"] in {"WARN", "WARNING", "FAIL"} for it in items)

    out = tmp_path / "ratings.csv"
    write_rating_csv(_sample_results(), str(out), include_pass=False)
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    assert "item_id" in header and "accurate_yes_no" in header


# --- dev debug artifacts ---------------------------------------------------

def test_dev_artifacts_export(tmp_path):
    from disscheck.reporting.dev_report import write_dev_artifacts
    result = Scorer(_sample_results(), config=Config()).compute()
    result.paper_path = "sample_draft.pdf"
    write_dev_artifacts(result, _sample_results(), out_dir=str(tmp_path))

    scorecard = tmp_path / "scorecard.csv"
    report = tmp_path / "report.md"
    assert scorecard.exists() and report.exists()

    with open(scorecard, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    assert header == ["paper", "section", "chapter", "item", "flag",
                      "score", "status", "is_pass", "n_issues", "worst_check"]
    # The overall row plus at least one dimension flag should be present.
    flags = {r[4] for r in body}
    assert "is_overall_pass" in flags and "is_grammatical" in flags
    # A PASS item stays visible (unlike the WARN/FAIL-only rating sheet).
    assert any(r[7] == "TRUE" for r in body)

    text = report.read_text(encoding="utf-8")
    assert "# sample_draft" in text and "Verdict" in text
    # All checks must be shown -- passes included -- so recall is auditable.
    assert "✅" in text and "❌" in text


# --- real PDF chapter detection (only if the sample handbook is present) ---

@pytest.mark.skipif(not EXAMPLES.exists() or not any(EXAMPLES.glob("*.pdf")),
                    reason="no sample PDF available")
def test_pdf_loader_on_sample_pdf():
    from disscheck.checkers.base import PDFContentLoader
    pdf = next(EXAMPLES.glob("*.pdf"))
    loader = PDFContentLoader(str(pdf))
    assert loader.get_page_count() > 0
    assert len(loader.get_full_text()) > 100
