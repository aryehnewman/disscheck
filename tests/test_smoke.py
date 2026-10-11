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
    assert cfg.enable_defense_review is True
    cfg2 = Config.from_env(model="claude", enable_committee=False,
                           enable_defense_review=False)
    assert cfg2.model == "claude"
    assert cfg2.enable_committee is False
    assert cfg2.enable_defense_review is False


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
    assert result.verdict.status in {"PASS", "WARN", "REVISE", "FAIL"}
    # The FAIL with grade<50 should be a critical action and sorted first.
    assert result.verdict.priority_actions[0].severity == "critical"


def test_bucket_scoring():
    from disscheck.checkers.scoring import Scorer, bucket_of, BUCKETS
    results = [
        CheckResult("Ch1: A - x", Status.PASS, "", "Chapter 1", {"grade": 90}),
        CheckResult("Ch1: B - y", Status.FAIL, "", "Chapter 1", {"grade": 40}),  # critical
        CheckResult("Chapter 1: Intro: Grammar", Status.PASS, "", "Quality", {"grade": 80}),
        CheckResult("Chapter 1: Intro: Technical Sophistication", Status.PASS, "", "Quality", {"grade": 75}),
        CheckResult("Defense Readiness: Research Gap", Status.PASS, "", "Quality", {"grade": 90}),
    ]
    assert bucket_of(results[0]) == "compliance"
    assert bucket_of(results[2]) == "quality"
    assert bucket_of(results[3]) == "deep" and bucket_of(results[4]) == "deep"

    # Bucket grades are descriptive under both schemes and must not change.
    b = Scorer(results, config=Config()).compute().buckets
    assert b["compliance"] == {"grade": 65.0, "status": "FAIL", "n_checks": 2}   # (90+40)/2
    assert b["quality"]["grade"] == 80.0 and b["quality"]["status"] == "PASS"
    assert b["deep"]["grade"] == 82.5 and b["deep"]["status"] == "PASS"          # (75+90)/2

    # Aggregation A (baseline): overall = mean(65, 80, 82.5) = 75.8 -> PASS at 70,
    # DESPITE the grade-40 critical (no critical-fail override).
    res_a = Scorer(results, config=Config(aggregation="A")).compute()
    assert res_a.overall_grade == 75.8 and res_a.verdict.status == "PASS"
    assert res_a.aggregation == "A" and not res_a.axes
    # And a genuinely weak paper falls below the line.
    low = [CheckResult("Ch1: A - x", Status.FAIL, "", "Chapter 1", {"grade": 50})]
    assert Scorer(low, config=Config(aggregation="A")).compute().verdict.status == "FAIL"

    # Aggregation B (default): the paper gets THREE scores, no roll-up.
    # deep = plain mean of the WHOLE-DOCUMENT checks only (Research Gap 90);
    # the per-chapter committee dim (Technical Sophistication 75) stays in the
    # bucket/axes as diagnostics but does not move the deep grade.
    res_b = Scorer(results, config=Config()).compute()
    assert res_b.aggregation == "B"
    assert res_b.axes["significance"]["grade"] == 90.0
    assert res_b.axes["craft"]["grade"] == 75.0
    assert res_b.axes["soundness"]["grade"] is None       # no soundness checks ran
    assert res_b.scores["compliance"] == {"grade": 65.0, "status": "WARN", "n_checks": 2}
    assert res_b.scores["quality"] == {"grade": 80.0, "status": "PASS", "n_checks": 1}
    # n_checks = the wholedoc denominator (1 check), not the bucket count (2).
    assert res_b.scores["deep"] == {"grade": 90.0, "status": "PASS", "n_checks": 1}
    # The axis composite remains available by opting out of the wholedoc mean:
    # (.3*90 + .2*75)/.5 = 84 over the axes that ran, weights renormalized.
    res_ax = Scorer(results, config=Config(deep_aggregation="axes")).compute()
    assert res_ax.scores["deep"]["grade"] == 84.0
    # verdict.status is only the exit-code roll-up: worst band of the three.
    assert res_b.verdict.status == "WARN"
    assert "compliance 65.0 (WARN)" in res_b.verdict.summary
    assert res_b.overall_grade == 90.0                    # legacy scalar = deep score
    assert res_b.submission_readiness == 65.0             # = compliance bucket grade


def test_construct_classes_and_axis_aggregation():
    # The three construct axes: soundness = mean of the WORST 5 (floor),
    # significance = mean of the TOP 3 (peak), craft = plain mean.
    from disscheck.checkers.scoring import construct_class_of

    soundness = [
        ("Research Rigor: Statistical Soundness", 30),
        ("Research Rigor: Internal Validity", 40),
        ("Research Rigor: Construct Validity", 50),
        ("Research Rigor: Sample Adequacy", 60),
        ("Chapter 4: Data: Methodological Soundness", 70),
        ("Defense Readiness: Claims Supported by Evidence", 95),  # outside worst-5
        ("Research Rigor: Research Questions Answered", 90),      # outside worst-5
    ]
    significance = [
        ("Defense Readiness: Research Gap", 90),
        ("Defense Readiness: Contribution Significance", 80),
        ("Research Rigor: Novelty vs Prior Work", 70),
        ("Chapter 1: Intro: Originality & Contribution", 40),     # outside top-3
    ]
    craft = [
        ("Chapter 1: Intro: Scholarly Writing", 80),
        ("Chapter 2: Review: Command of Literature", 60),
        ("Research Rigor: Generalizability", 70),
    ]
    results = [CheckResult(rule, Status.PASS, "", "Quality", {"grade": g})
               for rule, g in soundness + significance + craft]
    for r, cls in zip(results, ["soundness"] * 7 + ["significance"] * 4 + ["craft"] * 3):
        assert construct_class_of(r) == cls, r.rule
    assert construct_class_of(
        CheckResult("Ch1: A - x", Status.PASS, "", "Chapter 1", {"grade": 90})) is None

    res = Scorer(results, config=Config()).compute()
    assert res.axes["soundness"]["grade"] == 50.0        # (30+40+50+60+70)/5
    assert res.axes["significance"]["grade"] == 80.0     # (90+80+70)/3
    assert res.axes["craft"]["grade"] == 70.0            # (80+60+70)/3
    assert res.soundness_min == 30.0


def test_soundness_gates_are_opt_in():
    # The gate table still works when opted into, but the DEFAULT config does
    # not gate: capping the composite off a single check proved too aggressive
    # (single-run jitter re-tiers papers; ties papers the raw grades separate).
    from disscheck.checkers.scoring import soundness_cap, SOUNDNESS_GATES

    assert soundness_cap(20) == 40 and soundness_cap(30) == 40
    assert soundness_cap(31) == 55 and soundness_cap(45) == 55
    assert soundness_cap(46) == 70 and soundness_cap(60) == 70
    assert soundness_cap(61) is None and soundness_cap(None) is None
    assert soundness_cap(20, gates=()) is None            # explicit no-gating

    def paper(min_soundness):
        return [
            CheckResult("Research Rigor: Statistical Soundness", Status.FAIL,
                        "", "Quality", {"grade": min_soundness}),
            CheckResult("Defense Readiness: Research Gap", Status.PASS,
                        "", "Quality", {"grade": 95}),
            CheckResult("Chapter 1: Intro: Scholarly Writing", Status.PASS,
                        "", "Quality", {"grade": 95}),
        ]
    # Default: NO gate. The broken check still drags the composite through the
    # worst-N soundness axis (.5*20 + .3*95 + .2*95 = 57.5), smoothly.
    res = Scorer(paper(20), config=Config()).compute()
    assert res.composite_cap is None and res.overall_grade == 57.5
    assert res.composite_uncapped == 57.5
    assert res.verdict.status == "FAIL"                   # 57.5 < 60 on its own

    # Opting into the gate table restores the hard cap.
    res = Scorer(paper(20), config=Config(soundness_gates=SOUNDNESS_GATES)).compute()
    assert res.composite_cap == 40 and res.overall_grade == 40.0
    assert "soundness gate" in res.verdict.summary
    assert res.composite_uncapped == 57.5                 # ungated value kept

    # The floor size is config too.
    res = Scorer(paper(20), config=Config(soundness_worst_n=1)).compute()
    assert res.axes["soundness"]["basis"] == "mean of worst 1"


def test_verdict_bands_non_overlapping():
    # FAIL < 60 <= WARN < 70 <= PASS -- no overlap between WARN and PASS.
    def one(grade):
        return [CheckResult("Research Rigor: Internal Validity",
                            Status.WARNING, "", "Quality", {"grade": grade})]
    assert Scorer(one(59), config=Config()).compute().verdict.status == "FAIL"
    assert Scorer(one(60), config=Config()).compute().verdict.status == "WARN"
    assert Scorer(one(69), config=Config()).compute().verdict.status == "WARN"
    assert Scorer(one(70), config=Config()).compute().verdict.status == "PASS"


def test_divergence_flag():
    # compliance - deep >= 15 -> the template-polished profile flag.
    def paper(compliance_grade, deep_grade):
        return [
            CheckResult("Ch1: A - x", Status.PASS, "", "Chapter 1",
                        {"grade": compliance_grade}),
            CheckResult("Research Rigor: Internal Validity", Status.PASS, "",
                        "Quality", {"grade": deep_grade}),
        ]
    res = Scorer(paper(82, 55), config=Config()).compute()
    assert res.divergence_flag == "template-polished, substance-weak"
    assert Scorer(paper(70, 60), config=Config()).compute().divergence_flag == ""
    # Scheme A never flags.
    assert Scorer(paper(82, 55), config=Config(aggregation="A")).compute().divergence_flag == ""


def test_feasibility_dimension_is_soundness_class():
    from disscheck.checkers.scoring import construct_class_of, bucket_of
    from disscheck.reporting.review_workbook import classify, bucket_for
    r = CheckResult("Research Rigor: Feasibility & Reproducibility",
                    Status.FAIL, "GPT-3 fine-tuning API cannot do this.",
                    "Quality", {"grade": 35})
    assert bucket_of(r) == "deep"
    assert construct_class_of(r) == "soundness"          # feeds the floor + gates
    category, location, _ = classify("Quality", r.rule)
    assert category == "Feasibility" and location == "Whole document"
    assert bucket_for(category) == "deep"


def test_feedback_derived_checks_classify_correctly():
    # Checks derived from the human reviewer's critiques: unclear object of
    # study and off-field work are floor failures (soundness); padding is an
    # execution flaw (craft); imprecise terminology is a writing-mechanics
    # aspect (quality bucket, NOT deep).
    from disscheck.checkers.scoring import construct_class_of, bucket_of
    from disscheck.reporting.review_workbook import classify, bucket_for
    from disscheck.reporting.dev_report import _DIMENSIONS

    cases = [
        ("Defense Readiness: Object of Study", "deep", "soundness", "Object of study"),
        ("Defense Readiness: Field Alignment", "deep", "soundness", "Field fit"),
        ("Defense Readiness: Focus & Relevance", "deep", "craft", "Relevance"),
        ("Chapter 2: Review: Terminological Precision", "quality", None, "Terminology"),
    ]
    for rule, bucket, cls, wb_category in cases:
        r = CheckResult(rule, Status.FAIL, "", "Quality", {"grade": 40})
        assert bucket_of(r) == bucket, rule
        assert construct_class_of(r) == cls, rule
        category, location, _ = classify("Quality", rule)
        assert category == wb_category, rule
        assert bucket_for(category) == bucket, rule
        if bucket == "deep":
            assert location == "Whole document", rule
    for label in ("Object of Study", "Field Alignment", "Focus & Relevance",
                  "Terminological Precision"):
        assert label in _DIMENSIONS, label

    # A single fatal Field Alignment (off-field study) drags the soundness
    # floor -- and with it the composite -- like any other broken soundness
    # check (no hard gate by default; the worst-N axis carries it).
    results = [
        CheckResult("Defense Readiness: Field Alignment", Status.FAIL,
                    "Ecological risk modeling, not cybersecurity.",
                    "Quality", {"grade": 25}),
        CheckResult("Defense Readiness: Research Gap", Status.PASS, "",
                    "Quality", {"grade": 90}),
        CheckResult("Chapter 1: Intro: Scholarly Writing", Status.PASS, "",
                    "Quality", {"grade": 90}),
    ]
    res = Scorer(results, config=Config()).compute()
    assert res.soundness_min == 25.0 and res.composite_cap is None
    assert res.overall_grade == 57.5                     # .5*25 + .3*90 + .2*90
    assert res.verdict.status == "FAIL"


def test_severity_mapping_and_prompt():
    # Severity -> grade is a fixed, transparent table (the only tunable
    # numbers), and the classifier prompt must never leak the original grade.
    from disscheck.checkers.severity import (
        SEVERITY_GRADES, SEVERITY_LEVELS, mapped_grade, classification_prompt,
    )
    assert set(SEVERITY_LEVELS) == set(SEVERITY_GRADES)
    assert SEVERITY_GRADES["fatal"] < 60 <= SEVERITY_GRADES["minor"] < 70
    assert SEVERITY_GRADES["none"] >= 80 > SEVERITY_GRADES["minor"]
    assert mapped_grade("fatal") == SEVERITY_GRADES["fatal"]
    assert mapped_grade(None) is None and mapped_grade("bogus") is None

    prompt = classification_prompt([
        {"id": "a1", "check": "Internal Validity", "text": "No control group."}])
    assert "a1" in prompt and "No control group." in prompt
    assert "fatal" in prompt and "cosmetic" in prompt
    assert "grade" not in prompt.lower()      # classifier never sees numbers


def test_severity_regrade_produces_three_scores(tmp_path):
    # End-to-end without an LLM: mapped grades flow through the Scorer into
    # the three reported scores.
    from disscheck.checkers.severity import mapped_grade
    results = [
        CheckResult("Ch1: A - x", Status.PASS, "", "Chapter 1",
                    {"grade": mapped_grade("none")}),
        CheckResult("Chapter 1: Intro: Grammar", Status.WARNING, "", "Quality",
                    {"grade": mapped_grade("minor")}),
        CheckResult("Research Rigor: Internal Validity", Status.FAIL, "", "Quality",
                    {"grade": mapped_grade("fatal")}),
        CheckResult("Defense Readiness: Research Gap", Status.PASS, "", "Quality",
                    {"grade": mapped_grade("none")}),
    ]
    res = Scorer(results, config=Config()).compute()
    s = res.scores
    assert s["compliance"]["status"] == "PASS"            # 95
    assert s["quality"]["status"] == "WARN"               # 65
    assert s["deep"]["status"] == "FAIL"                  # wholedoc mean (15+95)/2
    assert s["deep"]["grade"] == 55.0
    # Axis mode preserves the old composite: .5*15+.3*95 renormalized = 45.
    res_ax = Scorer(results, config=Config(deep_aggregation="axes")).compute()
    assert res_ax.scores["deep"]["grade"] == 45.0


def test_quality_pass_emits_terminology_aspect():
    # The quality pass must request and emit the Terminological Precision
    # aspect so it lands in the ratings and the quality bucket.
    from disscheck.checkers.quality import GeneralQualityChecker
    keys = [k for k, _, _ in GeneralQualityChecker._QUALITY_ASPECTS]
    labels = [l for _, l, _ in GeneralQualityChecker._QUALITY_ASPECTS]
    assert "terminology" in keys and "Terminological Precision" in labels
    defense_keys = [k for k, _ in GeneralQualityChecker._DEFENSE_ASPECTS]
    assert {"object_of_study", "focus_relevance", "field_alignment"} <= set(defense_keys)


def test_deep_dimensions_are_weighted():
    # Core-soundness questions must count for more than peripheral ones: a
    # paper can't offset a failed statistical core with polished prose.
    from disscheck.checkers.scoring import Scorer, DEFAULT_DIMENSION_WEIGHTS
    assert DEFAULT_DIMENSION_WEIGHTS["Statistical Soundness"] == 3.0
    results = [
        CheckResult("Research Rigor: Statistical Soundness", Status.FAIL,
                    "", "Quality", {"grade": 40}),   # weight 3
        CheckResult("Defense Readiness: Research Gap", Status.PASS,
                    "", "Quality", {"grade": 90}),   # weight 1
    ]
    b = Scorer(results, config=Config()).compute().buckets
    # weighted: (40*3 + 90*1) / 4 = 52.5 -- not the unweighted 65
    assert b["deep"]["grade"] == 52.5 and b["deep"]["status"] == "FAIL"
    # explicit override table restores unweighted behavior
    cfg = Config(dimension_weights={})
    b = Scorer(results, config=cfg).compute().buckets
    assert b["deep"]["grade"] == 65.0


def test_publication_year_detected_from_title_page(tmp_path):
    # Recency must be judged relative to the paper's submission year, not the
    # evaluation date: a 2023 dissertation citing 2021 sources cited recent work.
    fitz = pytest.importorskip("fitz")
    pdf = tmp_path / "old_paper.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "DEFENSIVE AI: EXPERIMENTAL STUDY")
    page.insert_text((72, 140), "A Dissertation Presented in Partial Fulfillment")
    page.insert_text((72, 180), "April 2023")
    doc.save(str(pdf))
    doc.close()

    from disscheck.checkers.base import PDFContentLoader
    assert PDFContentLoader(str(pdf)).get_publication_year() == 2023


def test_bounded_excerpt_marks_cut_and_keeps_tail():
    # Long chapters must be sampled head+tail with a loud marker: a silent
    # slice made the model blame the author for the tool's own cut and report
    # late-chapter content (tables, summaries) as missing.
    from disscheck.checkers.quality import GeneralQualityChecker
    fn = GeneralQualityChecker._bounded_excerpt
    short = "line\n" * 10
    assert fn(GeneralQualityChecker, short, cap=15000) == short   # untouched when small
    text = "\n".join(f"paragraph {i} " + "x" * 80 for i in range(400))
    out = fn(GeneralQualityChecker, text, cap=15000)
    assert "OMITTED FOR LENGTH" in out                  # loud marker present
    assert "NOT an error by the author" in out
    assert out.strip().endswith(text.strip()[-40:])     # real ending kept
    assert len(out) < len(text)


def test_optional_absent_reasons_convert_to_na():
    # An absent "(optional)" section must read as N/A, never FAIL 0.
    from disscheck.checkers.dynamic_checker import optional_section_absent
    yes = [
        "The chapter does not contain a pilot study.",
        "No pilot study was conducted for this research.",
        "The document does not include a pilot study section or any discussion of one.",
        "A pilot study was not conducted.",
    ]
    for reason in yes:
        assert optional_section_absent("Pilot Study (optional)", reason), reason
    # Ch4's "Pilot Study" has no "(optional)" suffix but is still conditional.
    assert optional_section_absent(
        "Pilot Study", "The chapter does not contain any content reporting the "
                       "results of a pilot study.")
    # Not optional -> never overridden, even with an absence reason.
    assert not optional_section_absent("Procedures", yes[0])
    # Present-but-deficient optional content -> not an absence.
    assert not optional_section_absent(
        "Pilot Study (optional)",
        "The pilot study lacks a clear relationship to the main study's aims.")


def test_chapter_boundaries_prefer_real_headings_over_toc():
    # A TOC without dot leaders evades the TOC-page check; its "Chapter N -
    # Title" lines cluster ~100 chars apart, while real chapter headings are
    # followed by pages of prose. The chooser must pick the real headings and
    # never let a TOC line poison the boundaries (dev-set regression).
    from disscheck.checkers.base import PDFContentLoader
    matches = [
        # TOC cluster (tiny gaps)
        (4, 4137), (5, 4237), (6, 4334),
        # real chapter headings (chapter-sized gaps)
        (1, 4491), (2, 20145), (3, 57456),
        (4, 61000), (5, 90000), (6, 110000),
    ]
    chosen = PDFContentLoader._choose_boundaries(matches, 130000)
    assert chosen == {1: 4491, 2: 20145, 3: 57456,
                      4: 61000, 5: 90000, 6: 110000}
    # A chapter that only appears in the TOC still resolves, and chapters stay
    # in document order (placing both beats placing only Ch1's real heading).
    only_toc = [(1, 100), (2, 200), (1, 5000)]
    chosen = PDFContentLoader._choose_boundaries(only_toc, 40000)
    assert set(chosen) == {1, 2} and chosen[1] < chosen[2]


def test_na_excluded_from_scoring():
    # A wholly-inapplicable requirement (Status.NA, no grade) must not affect the
    # grade, the check count, the pass rate, or generate a priority action.
    results = [
        CheckResult("Ch3: Procedures - Informed Consent", Status.NA,
                    "No human subjects.", "Chapter 3", {}),          # no grade
        CheckResult("Ch3: Procedures - Data Collection", Status.PASS,
                    "Documented.", "Chapter 3", {"grade": 90}),
    ]
    res = Scorer(results, config=Config()).compute()
    assert res.buckets["compliance"]["grade"] == 90.0         # only the graded PASS
    assert res.buckets["compliance"]["n_checks"] == 1         # N/A not counted
    assert res.overall_compliance_rate == 1.0                 # 1 scored check, passed
    ch3 = next(c for c in res.chapters if c.number == 3)
    assert ch3.compliance_rate == 1.0                         # per-chapter rate excludes N/A too
    assert all(a.section != "Ch3: Procedures - Informed Consent"
               for a in res.verdict.priority_actions)         # no action for N/A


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
    # Scheme B reports three scores, not a single verdict headline.
    assert "# sample_draft" in text and "**Scores:**" in text
    # All checks must be shown -- passes included -- so recall is auditable.
    assert "✅" in text and "❌" in text


def test_defense_dimension_surfaces(tmp_path):
    """The whole-document defense-readiness results should score, flag, and
    render as their own dimension group."""
    from disscheck.reporting.dev_report import write_dev_artifacts

    results = _sample_results() + [
        CheckResult("Defense Readiness: Research Gap",
                    Status.PASS, "Gap is clearly positioned against the literature.",
                    "Quality", {"grade": 85}),
        CheckResult("Defense Readiness: Contribution Fills Gap",
                    Status.FAIL, "RQ2 is left unanswered by the stated contributions.",
                    "Quality", {"grade": 45, "action": "Add a contribution that answers RQ2."}),
        CheckResult("Defense Readiness: Coherence (Golden Thread)",
                    Status.WARNING, "The method only partly addresses RQ2.",
                    "Quality", {"grade": 62, "action": "Tie the method back to every question."}),
    ]
    result = Scorer(results, config=Config()).compute()
    result.paper_path = "sample_draft.pdf"

    # The dimensions become their own weighted quality scores.
    assert "contribution_fills_gap" in result.quality_scores
    assert result.quality_scores["research_gap"]["grade"] == 85

    write_dev_artifacts(result, results, out_dir=str(tmp_path))
    scorecard = (tmp_path / "scorecard.csv").read_text(encoding="utf-8")
    assert "is_gap_filled" in scorecard and "is_gap_clear" in scorecard
    assert "is_coherent" in scorecard
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Defense readiness" in report
    assert "Contribution Fills Gap" in report


# --- review workbook -------------------------------------------------------

def test_review_workbook_classify():
    from disscheck.reporting.review_workbook import classify
    assert classify("Chapter 1", "Ch1: Problem Statement - Strong Opening Citation") \
        == ("Compliance", "Ch1 / Problem Statement", "Strong Opening Citation")
    assert classify("Quality", "Chapter 2: Literature Review: Technical Sophistication") \
        == ("Technical depth", "Chapter 2: Literature Review", "Technical Sophistication")
    # Whole-document defense-readiness checks are located as such, not per chapter.
    assert classify("Quality", "Defense Readiness: Research Gap") \
        == ("Research gap", "Whole document", "Research Gap")
    assert classify("Quality", "Defense Readiness: Coherence (Golden Thread)") \
        == ("Coherence", "Whole document", "Coherence (Golden Thread)")
    # Whole-document research-rigor checks likewise.
    assert classify("Quality", "Research Rigor: Statistical Soundness") \
        == ("Statistical soundness", "Whole document", "Statistical Soundness")
    assert classify("Quality", "Research Rigor: Generalizability") \
        == ("Generalizability", "Whole document", "Generalizability")


def test_rigor_dimensions_score_into_deep_bucket():
    # Every research-rigor dimension must land in the deep bucket (not quality),
    # and an N/A rigor dimension must stay out of the grade entirely.
    from disscheck.checkers.scoring import bucket_of
    from disscheck.reporting.review_workbook import bucket_for, classify

    for label in ("Statistical Soundness", "Sample Adequacy", "Internal Validity",
                  "Construct Validity", "Generalizability", "Novelty vs Prior Work",
                  "Research Questions Answered"):
        rule = f"Research Rigor: {label}"
        r = CheckResult(rule, Status.FAIL, "x", "Quality", {"grade": 40})
        assert bucket_of(r) == "deep", label
        category, location, _ = classify("Quality", rule)
        assert bucket_for(category) == "deep", label
        assert location == "Whole document", label

    results = [
        CheckResult("Research Rigor: Statistical Soundness", Status.FAIL,
                    "Chi-square misapplied.", "Quality", {"grade": 40}),
        CheckResult("Research Rigor: Sample Adequacy", Status.NA,
                    "Purely theoretical work.", "Quality", {}),
    ]
    res = Scorer(results, config=Config()).compute()
    assert res.buckets["deep"]["grade"] == 40.0
    assert res.buckets["deep"]["n_checks"] == 1          # N/A dimension excluded
    # ...and excluded from the axis denominators too (the N/A convention).
    assert res.axes["soundness"]["n_checks"] == 1
    assert res.axes["soundness"]["grade"] == 40.0


def test_review_workbook_build(tmp_path):
    pytest.importorskip("openpyxl")
    from disscheck.reporting.review_workbook import build_workbook, COLUMNS
    rows = [
        {"category": "Chapter 1", "rule": "Ch1: Problem Statement - Gap",
         "status": "FAIL", "grade": "40", "message": "No gap.", "action": "Add one."},
        {"category": "Quality", "rule": "Chapter 1: Intro: Grammar",
         "status": "PASS", "grade": "88", "message": "Clean.", "action": ""},
    ]
    out = tmp_path / "review.xlsx"
    build_workbook([{"name": "Paper A", "rows": rows,
                     "summary": {"overall_grade": 61.4, "verdict": "FAIL"}}], str(out))

    from openpyxl import load_workbook
    wb = load_workbook(out)
    assert wb.sheetnames == ["Index", "Summary", "Paper A"]
    assert "manual scoring workbook" in str(wb["Index"]["A1"].value)
    ws = wb["Paper A"]
    assert [c.value for c in ws[1]] == COLUMNS          # header row
    # Both the PASS and the FAIL check are present (all checks, not just fails).
    verdicts = {ws.cell(row=r, column=COLUMNS.index("verdict") + 1).value
                for r in range(2, ws.max_row + 1)}
    assert verdicts == {"PASS", "FAIL"}
    # Each check is tagged with its scoring bucket.
    buckets = {ws.cell(row=r, column=COLUMNS.index("bucket") + 1).value
               for r in range(2, ws.max_row + 1)}
    assert buckets == {"compliance", "quality"}


# --- multi-model / thinking variants ---------------------------------------

def test_model_registry_and_thinking():
    from disscheck.config import DEFAULT_MODELS, get_available_providers
    # OpenAI-compatible vendors carry a base_url; Fable reuses the Anthropic key.
    for key in ("chatgpt", "claude", "gemini", "fable", "grok", "deepseek", "qwen", "glm",
                "sonnet", "haiku", "gemini-flash", "gpt-astra", "kimi"):
        assert key in DEFAULT_MODELS
    assert DEFAULT_MODELS["grok"].base_url and DEFAULT_MODELS["grok"].env_key == "XAI_API_KEY"
    assert DEFAULT_MODELS["fable"].provider == "anthropic"
    assert DEFAULT_MODELS["deepseek"].provider == "openai" and DEFAULT_MODELS["deepseek"].base_url

    cfg = Config()
    assert cfg.thinking_tokens(10000) == 10000          # None -> call-site default
    assert Config(thinking_budget=0).thinking_tokens(10000) == 0        # off
    assert Config(thinking_budget=16000).thinking_tokens(10000) == 16000  # high

    avail = get_available_providers()          # keyed by model, not provider
    assert set(avail) == set(DEFAULT_MODELS) and all(isinstance(v, bool) for v in avail.values())


def test_run_variant_parsing():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "run_variants", REPO_ROOT / "scripts" / "run_variants.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.parse_variant("gemini") == ("gemini", None, None, "gemini")
    # Effort-knob models carry the effort level; budget models a token budget.
    assert mod.parse_variant("fable:high") == ("fable", None, "high", "fable-high")
    assert mod.parse_variant("haiku:off") == ("haiku", 0, None, "haiku-off")
    assert mod.parse_variant("haiku:med") == ("haiku", 10000, None, "haiku-medium")
    # Rejected before any API call: an effort the model can't take.
    for bad in ("fable:off", "kimi:medium", "gemini:high"):
        with pytest.raises(SystemExit):
            mod.parse_variant(bad)


def test_divergence_report(tmp_path):
    pytest.importorskip("openpyxl")
    from disscheck.reporting.divergence import extract_metrics, build_divergence
    ev_a = {"overall_grade": 82.0, "overall_compliance_rate": 0.7,
            "verdict": {"status": "PASS"},
            "buckets": {"compliance": {"grade": 84.0}, "quality": {"grade": 80.0},
                        "deep": {"grade": 82.0}},
            "chapters": [{"number": 1, "grade": 80.0}],
            "quality_scores": {"grammar": {"grade": 90}}}
    ev_b = {"overall_grade": 61.0, "overall_compliance_rate": 0.5,
            "verdict": {"status": "FAIL"},
            "buckets": {"compliance": {"grade": 55.0}, "quality": {"grade": 70.0},
                        "deep": {"grade": 58.0}},
            "chapters": [{"number": 1, "grade": 55.0}],
            "quality_scores": {"grammar": {"grade": 70}}}
    m = extract_metrics(ev_a)
    assert m["Overall grade"] == 82.0 and m["Ch1 grade"] == 80.0 and m["Grammar"] == 90
    assert m["Compliance (bucket)"] == 84.0 and m["Deep (bucket)"] == 82.0

    out = tmp_path / "divergence.xlsx"
    build_divergence([{"name": "Paper A",
                       "variants": {"gemini": ev_a, "claude": ev_b}}], str(out))
    from openpyxl import load_workbook
    wb = load_workbook(out)
    assert wb.sheetnames == ["Summary", "Paper A"]
    ws = wb["Paper A"]
    assert [c.value for c in ws[1]] == ["metric", "gemini", "claude", "spread"]
    rows = {ws.cell(row=r, column=1).value: [ws.cell(row=r, column=c).value
            for c in range(2, 5)] for r in range(2, ws.max_row + 1)}
    assert rows["Overall grade"] == [82.0, 61.0, 21.0]     # spread = max-min
    assert rows["Compliance (bucket)"] == [84.0, 55.0, 29.0]
    assert rows["Verdict"][2] == "DIFFER"                   # models disagree on verdict


# --- real PDF chapter detection (only if the sample handbook is present) ---

@pytest.mark.skipif(not EXAMPLES.exists() or not any(EXAMPLES.glob("*.pdf")),
                    reason="no sample PDF available")
def test_pdf_loader_on_sample_pdf():
    from disscheck.checkers.base import PDFContentLoader
    pdf = next(EXAMPLES.glob("*.pdf"))
    loader = PDFContentLoader(str(pdf))
    assert loader.get_page_count() > 0
    assert len(loader.get_full_text()) > 100


def test_llm_provider_rate_limit_retry():
    # 429/quota errors back off and retry (free-tier keys cap requests per
    # minute); other errors fail immediately without retries.
    from disscheck.checkers.llm_provider import LLMProvider

    def bare_provider():
        prov = LLMProvider.__new__(LLMProvider)
        prov.config = Config()
        prov.provider = "google"
        prov.client = object()
        prov.min_call_interval = 0.0
        prov._last_call = 0.0
        prov._RATE_BACKOFF = (0.01, 0.01)      # fast backoff for the test
        return prov

    prov = bare_provider()
    calls = {"n": 0}
    def flaky(*a, **k):
        calls["n"] += 1
        return RuntimeError("429 You exceeded your current quota") if calls["n"] < 3 else "ok"
    prov._complete_once = flaky
    assert prov.complete("s", "u") == "ok"
    assert calls["n"] == 3

    # 503 / "model overloaded" server blips also retry, on the shorter fuse.
    prov = bare_provider()
    prov._TRANSIENT_BACKOFF = (0.01, 0.01)
    calls = {"n": 0}
    def overloaded(*a, **k):
        calls["n"] += 1
        return RuntimeError("503 The model is overloaded. Please try again later.") if calls["n"] < 2 else "ok"
    prov._complete_once = overloaded
    assert prov.complete("s", "u") == "ok"
    assert calls["n"] == 2

    prov = bare_provider()
    calls = {"n": 0}
    def hard_fail(*a, **k):
        calls["n"] += 1
        return ValueError("some non-rate-limit failure")
    prov._complete_once = hard_fail
    assert prov.complete("s", "u") is None
    assert calls["n"] == 1                     # no retries for non-429 errors

    # Server-suggested retry_delay is honored over the schedule floor.
    prov = bare_provider()
    prov._RATE_BACKOFF = (0.0,)
    seen = {"delay": None}
    import disscheck.checkers.llm_provider as lp
    orig_sleep = lp.time.sleep
    lp.time.sleep = lambda d: seen.__setitem__("delay", d)
    try:
        calls = {"n": 0}
        def with_delay(*a, **k):
            calls["n"] += 1
            return RuntimeError("429 quota retry_delay { seconds: 3 }") if calls["n"] == 1 else "ok"
        prov._complete_once = with_delay
        assert prov.complete("s", "u") == "ok"
        assert seen["delay"] == 4              # server delay + 1
    finally:
        lp.time.sleep = orig_sleep


# --- vendor request shapes + run accounting (fake clients, no API calls) ---

class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _FakeAnthropic:
    """Records the kwargs of messages.stream and returns a canned message."""
    def __init__(self, message):
        self.sent = None
        outer = self

        class _Stream:
            def __enter__(self_inner):
                return self_inner
            def __exit__(self_inner, *a):
                return False
            def get_final_message(self_inner):
                return message

        class _Messages:
            def stream(self_inner, **kwargs):
                outer.sent = kwargs
                return _Stream()

        self.messages = _Messages()


def _claude_message(text, stop="end_turn", inp=1000, out=500):
    return _Obj(stop_reason=stop,
                usage=_Obj(input_tokens=inp, output_tokens=out,
                           cache_read_input_tokens=0, cache_creation_input_tokens=0),
                content=[_Obj(type="thinking", thinking=""), _Obj(type="text", text=text)])


def test_anthropic_adaptive_models_get_effort_not_budget():
    # Opus 5.5 / Fable 5.1 400 on budget_tokens and temperature; the reply's
    # first block is a thinking block, so text must be taken from text blocks.
    cfg = Config(effort="high")
    prov = LLMProvider("claude", cfg, api_key="test")
    fake = _FakeAnthropic(_claude_message('{"ok": true}'))
    prov.client = fake
    assert prov.complete("s", "u", temperature=0.3, max_tokens=8000,
                         thinking_budget=10000) == '{"ok": true}'
    sent = fake.sent
    assert sent["extra_body"]["thinking"] == {"type": "adaptive"}
    assert sent["extra_body"]["output_config"] == {"effort": "high"}
    assert "thinking" not in sent and "temperature" not in sent
    assert sent["max_tokens"] >= 64000           # thinking counts against the cap
    st = prov.stats
    assert (st.calls, st.ok, st.input_tokens, st.output_tokens) == (1, 1, 1000, 500)
    assert st.cost_usd() == round(1000 / 1e6 * 4 + 500 / 1e6 * 20, 4)


def test_anthropic_budget_model_keeps_thinking_budget():
    prov = LLMProvider("haiku", Config(), api_key="test")
    fake = _FakeAnthropic(_claude_message("hi"))
    prov.client = fake
    prov.complete("s", "u", max_tokens=8000, thinking_budget=10000)
    assert fake.sent["thinking"] == {"type": "enabled", "budget_tokens": 10000}
    assert fake.sent["max_tokens"] > 10000
    assert "extra_body" not in fake.sent


def test_refusal_and_truncation_are_counted():
    prov = LLMProvider("fable", Config(), api_key="test")
    prov.client = _FakeAnthropic(_claude_message("", stop="refusal"))
    assert prov.complete("s", "u") is None
    assert prov.stats.refusals == 1 and prov.stats.empty == 1
    prov.client = _FakeAnthropic(_claude_message('{"a": ', stop="max_tokens"))
    prov.complete("s", "u")
    assert prov.stats.truncated == 1


def test_openai_reasoning_models_drop_temperature():
    sent = {}

    class _Completions:
        def create(self, **kwargs):
            sent.update(kwargs)
            return _Obj(usage=_Obj(prompt_tokens=10, completion_tokens=20,
                                   completion_tokens_details=_Obj(reasoning_tokens=15)),
                        choices=[_Obj(finish_reason="stop",
                                      message=_Obj(content=' {"ok": true} '))])

    prov = LLMProvider("kimi", Config(effort="high"), api_key="test")
    prov.client = _Obj(chat=_Obj(completions=_Completions()))
    assert prov.complete("s", "u", temperature=0.2, max_tokens=3000) == '{"ok": true}'
    assert "temperature" not in sent                 # Kimi K3 400s on it
    assert sent["reasoning_effort"] == "high"
    assert "max_tokens" in sent and "max_completion_tokens" not in sent
    assert prov.stats.thinking_tokens == 15


def test_effort_the_model_cannot_take_fails_at_construction():
    with pytest.raises(ValueError):
        LLMProvider("claude", Config(effort="off"), api_key="test")
    with pytest.raises(ValueError):
        LLMProvider("kimi", Config(effort="medium"), api_key="test")
    LLMProvider("gemini", Config(effort="high"), api_key="test")   # no knob: ignored


def test_providers_share_one_tally_and_flag_lost_passes():
    from disscheck.checkers.call_stats import CallStats
    from disscheck.checkers.llm_provider import describe_settings
    stats = CallStats()
    cfg = Config(model="claude", effort="medium", call_stats=stats)
    a = LLMProvider("claude", cfg, api_key="test")
    b = LLMProvider("claude", cfg, api_key="test")
    assert a.stats is b.stats is stats
    assert stats.summary()["complete"] is True
    stats.failed_pass("Defense readiness (whole document)")
    summary = stats.summary()
    assert summary["complete"] is False and summary["failed_passes"]
    info = describe_settings(cfg)
    assert info["model_id"] == "claude-opus-5-5" and info["effort"] == "medium"
    assert describe_settings(Config(model="claude"))["effort"] == "vendor-default"
    assert describe_settings(Config(model="gemini"))["effort"] is None


def test_estimate_cost_projects_from_recorded_runs(tmp_path, capsys):
    import importlib.util
    import json
    spec = importlib.util.spec_from_file_location(
        "estimate_cost", REPO_ROOT / "scripts" / "estimate_cost.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for paper, cost in (("A", 2.0), ("B", 4.0)):
        (tmp_path / f"{paper}__claude.eval.json").write_text(json.dumps({
            "run_info": {"model_key": "claude", "model_id": "claude-opus-5-5",
                         "calls": {"input_tokens": 1, "output_tokens": 1,
                                   "cost_usd": cost, "complete": True}}}))
    assert mod.main(["-i", str(tmp_path), "--papers", "10", "--runs", "3"]) == 0
    out = capsys.readouterr().out
    assert "claude-opus-5-5" in out and "90" in out     # mean $3 x 10 x 3


def test_analysis_tables(tmp_path):
    from disscheck.reporting import analysis as an
    from disscheck.reporting.review_workbook import build_workbook, row_from_rating

    assert an.spearman([1, 2, 3, 4], [10, 20, 30, 40])[0] == pytest.approx(1.0)
    assert an.spearman([1, 2, 3, 4], [4, 3, 2, 1])[0] == pytest.approx(-1.0)
    assert an.spearman([1, 2], [1, 2]) == (None, 2)            # too few pairs
    d = an.describe([60, 70, 80, None])
    assert d["n"] == 3 and d["median"] == 70
    assert an.band(59.9) == "FAIL" and an.band(60) == "WARN" and an.band(70) == "PASS"
    assert an.generic_location("Chapter 3: Research Methods") == "Ch3"

    def paper(name, comp, deep, human, grades):
        rows = [{"category": "Chapter 1", "rule": "Ch1: Problem - Gap", "status": "FAIL",
                 "grade": str(grades[0]), "message": "m"},
                {"category": "Quality", "rule": "Chapter 1: Introduction: Grammar",
                 "status": "PASS", "grade": str(grades[1]), "message": "m"},
                {"category": "Chapter 2", "rule": "Ch2: Review - Synthesis", "status": "N/A",
                 "grade": "", "message": "n/a"}]
        return {"name": name, "paper": name, "rows": rows, "human": human,
                "rows_out": [{**row_from_rating(r), "_paper": name} for r in rows],
                "summary": {"scores": {"compliance": {"grade": comp},
                                       "quality": {"grade": 75}, "deep": {"grade": deep}}},
                "run_info": {"model_id": "gemini-3.5-flash-lite",
                             "calls": {"calls": 10, "cost_usd": 0.02, "complete": True}}}

    papers = [paper("A", 80, 85, 90, (40, 90)), paper("B", 70, 60, 50, (50, 80)),
              paper("C", 60, 72, 70, (60, 70))]
    head, rows = an.anchor_table(papers)
    deep_row = [r for r in rows if r and str(r[0]).startswith("deep")][0]
    assert deep_row[1] == "3/3"                                 # deep orders like human
    head, rows = an.category_table(papers)
    cats = {r[1]: r for r in rows}
    assert "Compliance · Ch1" in cats and cats["Compliance · Ch2"][-1] == 3   # N/A counted
    assert cats["Compliance · Ch1"][head.index("mean grade")] == 50
    head, rows = an.accounting_table(papers)
    assert rows[-1][head.index("cost USD")] == pytest.approx(0.06)
    out = build_workbook(papers, str(tmp_path / "w.xlsx"))
    import openpyxl
    names = openpyxl.load_workbook(out).sheetnames
    for tab in ("Overall", "By category", "By check", "Anchors", "Run accounting", "All checks"):
        assert tab in names


# --- chapter splitting (deterministic, no API) -----------------------------

def _loader_from_pages(tmp_path, pages):
    """A PDFContentLoader over in-memory page texts (no PDF rendering)."""
    from disscheck.checkers.base import PDFContentLoader
    stub = tmp_path / "stub.pdf"
    stub.write_bytes(b"%PDF-1.4\n")
    L = PDFContentLoader(str(stub))
    L._pages = list(pages)
    L._outline, L._outline_full, L._text_headings = [], [], []
    L._full_text = "\n\n".join(L._pages)
    L._page_offsets, acc = [], 0
    for p in L._pages:
        L._page_offsets.append(acc)
        acc += len(p) + 2
    return L


_PROSE = ("The study examines how organizations manage risk in practice. " * 120)


def test_roadmap_paragraph_is_not_taken_for_chapter_headings(tmp_path):
    # Chapter 1 ends with an "Organization of the Study" roadmap whose lines
    # look like headings ("Chapter 2: Literature Review—provides ..."). They
    # used to become the starts of Ch2 and Ch5, so Ch2 was a 112-word stub and
    # "Ch5" was really the literature review (corpus regression).
    from disscheck.checkers.base import chapter_split_warnings
    pages = [
        "Chapter 1: Introduction\n" + _PROSE,
        _PROSE + "\nOrganization of the Study\n"
        "Chapter 2: Literature Review—provides a description of what was done in the past.\n"
        "Chapter 3: Research Methodology—a description of the research methodology.\n"
        "Chapter 4: Data Analysis—reports the data results of the chosen methodology.\n"
        "Chapter 5: Discussion, Recommendations and Conclusions—summarizes the results.\n",
        "Chapter 2: Literature Review\n" + _PROSE,
        "Chapter 3: Research Methodology\n" + _PROSE,
        "Chapter 4: Data Analysis\n" + _PROSE,
        "Chapter 5: Discussion, Recommendations, and Conclusions\n" + _PROSE,
        "References\nAuthor, A. (2020). A source.\n",
    ]
    L = _loader_from_pages(tmp_path, pages)
    cmap = L.chapter_map()
    assert [c["first_page"] for c in cmap.values()] == [1, 3, 4, 5, 6]
    assert list(cmap) == [1, 2, 3, 4, 5]
    assert all(L.get_chapter_text(n).startswith(f"Chapter {n}") for n in cmap)
    assert "References" not in L.get_chapter_text(5)      # back matter trimmed
    problems, _ = chapter_split_warnings(cmap)
    assert problems == []


def test_hyphenated_and_dashed_titles_are_still_headings(tmp_path):
    pages = [
        "Chapter 1 - Introduction\n" + _PROSE,
        "Chapter 2: Socio-technical Background\n" + _PROSE,
        "Chapter 3 — Research Design\n" + _PROSE,
    ]
    cmap = _loader_from_pages(tmp_path, pages).chapter_map()
    assert [c["first_page"] for c in cmap.values()] == [1, 2, 3]


def test_out_of_order_pick_moves_to_the_next_real_heading():
    from disscheck.checkers.base import PDFContentLoader
    # Ch5's earliest chapter-sized candidate sits inside Ch1 (a stray line);
    # chapters start in document order, so Ch5 moves to its real heading.
    matches = [(1, 100), (5, 5000), (2, 20000), (3, 40000), (4, 60000), (5, 80000)]
    chosen = PDFContentLoader._choose_boundaries(matches, 100000)
    assert chosen == {1: 100, 2: 20000, 3: 40000, 4: 60000, 5: 80000}


def test_chapter_split_warnings_rules():
    from disscheck.checkers.base import chapter_split_warnings

    def ch(first, last, words):
        return {"first_page": first, "last_page": last, "pages": last - first + 1,
                "words": words}

    good = {1: ch(10, 20, 3000), 2: ch(21, 70, 15000), 3: ch(71, 90, 5000),
            4: ch(91, 120, 8000), 5: ch(121, 130, 2500)}
    problems, notes = chapter_split_warnings(good)
    assert problems == [] and notes == ["Ch2 spans 50 PDF pages"]   # long is a note

    stub = {**good, 2: ch(21, 21, 112)}
    assert any("Ch2 is only 112 words" in p for p in chapter_split_warnings(stub)[0])
    missing = {k: v for k, v in good.items() if k != 4}
    assert any("4 not found" in p for p in chapter_split_warnings(missing)[0])
    swallowed = {**good, 4: ch(91, 230, 60000)}
    assert any("Ch4 holds" in p for p in chapter_split_warnings(swallowed)[1])   # a note
    out_of_order = {1: good[1], 5: good[5], 2: good[2], 3: good[3], 4: good[4]}
    assert any("out of order" in p for p in chapter_split_warnings(out_of_order)[0])


# --- text-layer repair (deterministic, no API) -----------------------------

def test_text_quality_thresholds():
    from disscheck.checkers.text_repair import quality, problem
    good = "The study examines how organizations manage risk in practice. " * 600
    assert problem(quality(good)) is None
    garbled = "\x1b\x1f$\x01\x15\x1f\x1e#%\x1d\x17 " * 4000
    assert "garbled" in problem(quality(garbled))
    spaced = "d a t a b r e a c h e s f o r t h e s t u d y " * 600
    assert "letter by letter" in problem(quality(spaced))
    assert "scanned" in problem(quality("only a few words here"))


class _FakeDoc:
    """Iterable of pages exposing get_text('rawdict') -- enough for the
    letter-spaced rebuild."""
    def __init__(self, lines):
        self._lines = lines

    def __iter__(self):
        lines = self._lines

        class _Page:
            def get_text(self, kind):
                assert kind == "rawdict"
                return {"blocks": [{"lines": [
                    {"spans": [{"size": 10.0, "chars": chars}]} for chars in lines]}]}
        return iter([_Page()])


def _chars(text, step=5.0, word_gap=4.0):
    """Characters laid out left to right; a space in ``text`` becomes a wider
    gap. The PDF's own (unreliable) spaces are emitted inside words."""
    out, x = [], 0.0
    for ch in text:
        if ch == " ":
            x += word_gap
            continue
        out.append({"c": ch, "bbox": (x, 0, x + step, 10)})
        out.append({"c": " ", "bbox": (x + step, 0, x + step, 10)})  # junk space
        x += step
    return out


def test_letter_spaced_rebuild_uses_positions_not_pdf_spaces():
    from disscheck.checkers.text_repair import rebuild_letter_spaced
    doc = _FakeDoc([_chars("data breaches for years"), _chars("C ha pter 1: Intro")])
    pages, note = rebuild_letter_spaced(doc)
    lines = pages[0].splitlines()
    assert lines[0] == "data breaches for years"
    assert lines[1].startswith("Chapter 1:")            # split heading word repaired
    assert "letter-spaced" in note


def test_mixed_subset_span_decodes_per_character_by_width():
    # "(API)" set in one span whose parentheses come from one same-named
    # subset and letters from another: code 39 is "(" (333 wide) in one and
    # "c" (444 wide) in the other; the set width picks the right one.
    from disscheck.checkers.text_repair import _best_decoding
    letters = ({39: "c", 13: "A", 28: "P", 9: "I", 40: "x"},
               {39: 444, 13: 722, 28: 556, 9: 333, 40: 500})
    parens = ({39: "(", 13: "n", 28: "R", 9: "O", 40: ")"},
              {39: 333, 13: 500, 28: 667, 9: 722, 40: 333})
    codes = [chr(c) for c in (39, 13, 28, 9, 40)]
    set_widths = [333, 722, 556, 333, 333]
    assert "".join(_best_decoding(codes, set_widths, [letters, parens])) == "(API)"


def test_lookalike_glyphs_prefer_ascii_then_typography():
    from disscheck.checkers.text_repair import _char_preference
    assert min(["Đ", "D", "Ð"], key=_char_preference) == "D"
    assert min(["‐", "-", "\xad"], key=_char_preference) == "-"
    assert min(["‒", "–"], key=_char_preference) == "–"
