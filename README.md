# disscheck

[![tests](https://github.com/aryehnewman/disscheck/actions/workflows/tests.yml/badge.svg)](https://github.com/aryehnewman/disscheck/actions/workflows/tests.yml)

**LLM-based dissertation feedback.** Give it a dissertation draft and (optionally) a university handbook; it runs a structured LLM review and reports what needs to be fixed — chapter by chapter, with the evidence, a suggested fix, and a prioritized action list.

It began as tooling to check one doctoral dissertation against its program's handbook and has been generalized to work with **any dissertation and any handbook**.

> **Feedback, not a grade.** disscheck reports scores and a PASS / WARN / FAIL verdict, but in our study (below) those scores did not track an expert's grades. Use the scores to watch a draft improve between runs, not to predict what a committee will decide. disscheck does not replace your chair or committee.

> **Privacy.** Your draft is sent to the AI provider you choose. Only use it on text you are comfortable sharing with that provider. Free tiers may use what you send to improve their products (Google AI Studio's free tier does), so use a paid key, or Vertex AI, for unpublished work. DeepSeek processes data in China.

> **Not affiliated with Marymount.** disscheck is an independent student project, not affiliated with or endorsed by Marymount University.

## Quick start

**Three ways to run it.**

**A · In your browser (nothing to install).** Open the notebook in Colab, paste a Gemini API key, upload your PDF:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aryehnewman/disscheck/blob/main/disscheck_colab.ipynb)

**B · Inside Claude (no API bill).** With a Claude Pro or Max plan, the [dissertation-review skill](skills/dissertation-review/SKILL.md) runs a committee-style review in your own Claude session. A full review uses a large share of your plan's usage.

**C · From the command line.** Python 3.9+:

```bash
pip install "git+https://github.com/aryehnewman/disscheck.git"
export GOOGLE_API_KEY=your-key          # Windows PowerShell: $env:GOOGLE_API_KEY="your-key"
                                        # key: https://aistudio.google.com/apikey

disscheck my_draft.pdf --model gemini-flash --report-dir report/ --open
```

That runs the full review (about 13 minutes and $0.60 on Gemini 3.8 Flash) and writes into `report/`:

| file | what it is |
|---|---|
| `my_draft.report.html` | the visual report card — score tiles, every check, fix lists, trend views (`--open` opens it) |
| `my_draft.report.md` | the written report |
| `my_draft.results.csv` | every check with its grade, finding, evidence and suggested fix (opens in Excel / Sheets) |
| `my_draft.eval.json` | the full result, including the exact model and what the run cost |

Common variations:

```bash
disscheck my_draft.pdf --report-dir report/                            # generic doctoral rubric (any university)
disscheck my_draft.pdf --handbook handbook.pdf --report-dir report/    # your university's handbook PDF: the LLM reads the rules from it (once, then cached)
disscheck my_draft.pdf --model claude --effort high --report-dir report/   # another model (see Install for keys)
```

On a **free-tier** Gemini key, use `--model gemini-flash-lite` and set `DISSCHECK_MIN_CALL_INTERVAL=6.5` so the review paces itself under the per-minute limit.

## What the study found

**So far: the feedback is useful, but the final score does not tell you what passes.** These are the results to date. The work is ongoing, and we are still looking for a score that tracks real outcomes.

Eight models reviewed 92 Marymount Cybersecurity DSc dissertations (all approved by their committees). A doctoral researcher graded 20 of them blind, without seeing any model output, then rated each model's most severe criticisms and listed each paper's main concerns. Details: [docs/study_design.md](docs/study_design.md).

- **The feedback was usually worth acting on.** The most useful model's criticisms were rated useful on 80% of the papers, and on papers the expert failed, the best models' feedback was useful on every one.
- **The models found the problems.** Six of the eight models flagged 74–93% of the concerns the expert listed.
- **The scores did not track what passes.** All 92 dissertations were approved by their committees, yet the models' scores would pass anywhere from 22% to 99% of them. Against the expert's blind grades, rank correlation ranged from −0.03 to 0.26, and pass/fail agreement was at or below chance (Cohen's kappa −0.32 to 0.15). Re-weighting the checks, calibrating and rank-mapping did not fix it.
- **The models agreed with each other.** Kendall's W = 0.80 across the eight models on the 92 papers, so the disagreement with the expert is systematic, not noise: the models compress every paper into a narrow band, and they often treat a methodological gap as fatal where the expert treated it as minor.

Per model. "Feedback useful" and "Concerns found" are on the 20 blind-graded papers. "Would pass" is the share of all 92 papers that the model's deep score puts at 60 or above, the pass line; every one of those papers was in fact approved by its committee. Cost is list price per full dissertation, from the study runs.

| `--model` | Model | Cost | Feedback useful | Concerns found | Would pass (of the 92 approved papers) |
|---|---|---:|---:|---:|---:|
| `gemini-flash-lite` | Gemini 3.5 Flash-Lite | $0.15 | 40% | 16% | 99% |
| `gemini-flash` | Gemini 3.8 Flash | $0.60 | 65% | 79% | 58% |
| `chatgpt` | GPT-6.1 Sol | $0.93 | 60% | 93% | 42% |
| `haiku` | Claude Haiku 4.5 | $0.94 | 60%¹ | 49% | 63% |
| `deepseek` | DeepSeek V4 Pro | $1.24 | 65% | 93% | 33% |
| `sonnet` | Claude Sonnet 5.5 | $1.59 | 45% | 88% | 23% |
| `gemini` | Gemini 3.1 Pro | $1.81 | 65% | 74% | 68% |
| `claude` | Claude Opus 5.5 | $3.55 | 80% | 88% | 22% |

¹ Haiku's usefulness covers 15 of the 20 papers. The expert passed 13 of the 20.

**Recommendation:** Gemini 3.8 Flash (the Colab default) for cost; Claude Opus 5.5 for the most useful feedback; avoid Flash-Lite except to fit a free-tier quota.

## What it does

1. **Resolve requirements.** With a handbook, an LLM parses it (two passes: structure, then per-chapter detail) into a structured rubric, cached to JSON for reuse. Without a handbook, a **bundled generic doctoral rubric** is used (Introduction → Literature Review → Methodology → Results → Discussion).
2. **Check each chapter** against its requirements via LLM (`DynamicChapterChecker`).
3. **Review general quality** — grammar, missing citations, clarity, scholarly quality, contradictions, formatting style, paragraph structure, terminological precision — plus a per-chapter **committee-chair review** (originality, methodology, literature, argumentation, writing, depth) calibrated to a typical doctoral program, and a whole-document **defense-readiness review** that asks the questions a committee decides at a defense: is the research gap clearly identified, do the stated contributions answer the research questions and close that gap, does filling it matter, does the problem→questions→method→results→contribution thread hold together, are the conclusions supported by the evidence, and are limitations/validity honestly addressed — ending in a PASS/REVISE/FAIL defense verdict and the questions the committee would likely ask.
4. **Score and report** — per-chapter grades, three **construct axes** over the deep checks (soundness = mean of the worst 5, significance = mean of the top 3, craft = plain mean), a **submission readiness %** (handbook compliance, reported separately from quality), a weighted composite of the axes, a **FAIL < 60 / WARN 60–69 / PASS ≥ 70** verdict, and a prioritized list of action items (`Scorer` → `EvaluationResult`). Optional hard gates on the worst single soundness check exist but are off by default (`Config.soundness_gates`); the baseline equal-bucket-mean scheme remains selectable (`Config.aggregation = "A"`; see `docs/study_design.md`).

The handbook is **optional**; the draft is the only required input.

## Install

```bash
pip install -e .          # from a clone
# or
pip install -r requirements.txt
```

Set an API key for whichever provider you use (copy `.env.example` to `.env`):

```bash
OPENAI_API_KEY=...        # --model chatgpt (GPT-6.1 Sol) / gpt-astra (GPT-6 Astra)
ANTHROPIC_API_KEY=...     # --model fable / claude (Opus 5.5) / sonnet / haiku
GOOGLE_API_KEY=...        # --model gemini (3.1 Pro, default) / gemini-flash (3.8 Flash) / gemini-flash-lite
DEEPSEEK_API_KEY=...      # --model deepseek (V4 Pro)
MOONSHOT_API_KEY=...      # --model kimi (Kimi K3)
```

**Gemini on Vertex AI:** to use a Google Cloud Vertex AI key (starts with `AQ.`) instead of an AI Studio key, set it as `GOOGLE_API_KEY` and add `GOOGLE_GENAI_USE_VERTEXAI=true`. Same model IDs; Vertex does not use your prompts to improve Google's products.

`.env.example` lists the other OpenAI-compatible vendors (Grok, Qwen, GLM). Before a run that costs money, `python scripts/ping_models.py` makes one tiny call per configured model and reports which keys and model IDs work.

## Usage

```bash
disscheck DRAFT [--handbook HANDBOOK] [--model KEY] [--effort LEVEL] [--api-key KEY]
                [--chapters N ...] [--no-quality] [--no-committee]
                [--no-defense-review] [--no-rigor-review] [--no-cache]
                [--report-dir DIR] [--open] [-o report.json]
                [--rating-sheet ratings.csv] [--rate-all] [-q]
```

| Flag | Meaning |
|------|---------|
| `DRAFT` | Path to the dissertation draft **PDF** (required). |
| `--handbook` | Handbook **PDF** (parsed by LLM) or a pre-parsed **`.json`**. Omit to use the generic rubric. |
| `--model` | A model registry key from `disscheck/config.py` -- e.g. `gemini` (default), `gemini-flash`, `gemini-flash-lite`, `fable`, `claude`, `sonnet`, `haiku`, `chatgpt`, `gpt-astra`, `deepseek`, `kimi`. |
| `--effort` | Reasoning effort for models that have one (`low`/`medium`/`high`/`xhigh`/`max`; Kimi: `low`/`high`/`max`). Default: the vendor's. |
| `--api-key` | API key for the chosen model. Default: read from the environment or `.env`. |
| `--chapters` | Restrict to specific chapter numbers. |
| `--no-quality` | Skip the quality + committee pass (handbook compliance only). |
| `--no-committee` | Keep quality checks but skip the per-chapter committee-chair review. |
| `--no-defense-review` | Skip the whole-document defense-readiness review (gap/contribution, coherence, evidence, limitations). |
| `--no-rigor-review` | Skip the whole-document research-rigor review (statistics, sample adequacy, validity, generalizability, novelty). |
| `--no-cache` | Re-parse the handbook instead of using its cached `.requirements.json`. |
| `--report-dir` | Write the full report set into this folder: HTML report card, Markdown report, CSV of every check, and the result JSON. |
| `--open` | With `--report-dir`: open the HTML report card in your browser. |
| `-o, --output` | Save the full `EvaluationResult` as JSON. |
| `--rating-sheet` | Export every feedback item to a rating sheet (`.csv` or `.json`) for human evaluation. |
| `--rate-all` | Include PASS items in the rating sheet (default: only WARN/FAIL). |
| `-q, --quiet` | Print only the score and verdict. |

Exit code mirrors the verdict: `0` PASS, `1` WARN/REVISE, `2` FAIL.

Every saved result carries a `run_info` block: the exact model ID, effort /
thinking settings, git commit, SDK versions, and the run's call accounting
(calls, errors, refusals, truncations, tokens, cost in USD, and any review
passes lost after all retries -- `run_info.calls.complete` is false when a pass
was lost, and the run prints an INCOMPLETE banner). `scripts/estimate_cost.py`
turns a light run's recorded spend into a projection for a full study.

### Examples

```bash
# Quick check with the generic rubric
disscheck mydraft.pdf -q

# Full review against a handbook, with a Claude model, saving JSON + a rating sheet
disscheck mydraft.pdf --handbook handbook.pdf --model claude \
    -o results/mydraft.eval.json --rating-sheet results/mydraft.ratings.csv

# Only check chapters 1-3, skip the committee review
disscheck mydraft.pdf --chapters 1 2 3 --no-committee
```

## Library use

```python
from disscheck import Config, Evaluator

evaluator = Evaluator(Config.from_env(model="claude"))
result, feedback_items, requirements = evaluator.run(
    "draft.pdf", handbook_path="handbook.pdf"   # handbook_path=None -> generic rubric
)
print(result.overall_grade, result.verdict.status)
for action in result.verdict.priority_actions[:5]:
    print(action.severity, action.section, "->", action.action)
```

## Human-rating workflow (for evaluating feedback quality)

`--rating-sheet ratings.csv` writes one row per feedback item with a stable id, the
finding, and blank columns for a rater to score:

| column | meaning |
|--------|---------|
| `accurate_yes_no` | is the finding factually correct? |
| `actionable_yes_no` | could a student act on it as written? |
| `would_address` | would you actually make this change? |
| `rater_notes` | free text |

Faculty or students fill these in; the filled sheets are the dataset for measuring
whether the LLM's feedback is valuable.

## How requirements are sourced

| Situation | Requirements used | `requirements_source` |
|-----------|-------------------|----------------------|
| No `--handbook` | bundled generic doctoral rubric (`disscheck/defaults/generic_dissertation.requirements.json`) | `generic_defaults` |
| `--handbook x.pdf` | LLM-parsed from the PDF, cached to `x.requirements.json` | `handbook` |
| `--handbook x.json` | pre-parsed requirements loaded directly | `handbook` |

You can hand-edit a `.requirements.json` to tune the rubric — it is just data fed to the same checker.

## Configuration

All knobs live in `disscheck/config.py` and can be set via env vars (see `.env.example`):
model IDs, the aggregation scheme (`DISSCHECK_AGGREGATION`: `A` baseline bucket-mean,
`B` construct axes + gates — the default) and its axis weights, words-per-page,
pass/warn thresholds, and the program/university/field/style strings injected into prompts.

## Project layout

```
disscheck/
  config.py                 # model registry, weights, prompt context
  cli.py                    # command-line entry point
  orchestrator.py           # Evaluator: optional-handbook logic + pipeline
  checkers/
    base.py                 # Status, CheckResult, PDF loader + chapter split, text metrics, JSON parsing
    text_repair.py          # rebuild broken PDF text layers (fonts without a Unicode map, letter-spaced text)
    llm_provider.py         # one OpenAI/Anthropic/Google client
    call_stats.py           # per-run call, error, refusal, token and cost accounting
    handbook_parser.py      # handbook PDF -> structured requirements (+ cache)
    dynamic_checker.py      # evaluate a chapter against its requirements
    quality.py              # grammar/clarity/style + committee-chair + defense-readiness reviews
    severity.py             # finding severity
    scoring.py              # aggregate -> EvaluationResult + verdict
  defaults/                 # the generic doctoral rubric
  reporting/                # HTML / Markdown reports, rating sheets, review workbook, divergence, analysis
skills/
  dissertation-review/      # the Claude skill (SKILL.md, prepare.py)
analysis/
  study_analysis.ipynb      # the study's analysis notebook (generated by build_notebook.py)
  build_notebook.py         # builds the notebook
scripts/                    # batch runs, Colab builder, cost estimates, freeze manifest, review workbooks
docs/
  study_design.md           # the study's design, deviations as run, and limitations
  FREEZE.md                 # code fingerprints for each frozen study version
disscheck_colab.ipynb       # the self-contained Colab notebook (built by scripts/build_colab.py)
tests/                      # smoke tests + an opt-in corpus chapter-split test
```

The study data (dissertations, model outputs, human grades) is not in the repository: the dissertations are third-party documents, and the human grades are kept private. The rubric behind the study's handbook compliance checks is not included either: it was parsed from the program's handbook, which is the university's document.

## Notes & limitations

- **Input is PDF.** Compile LaTeX/Word to PDF first. Chapter detection looks for
  "Chapter N" headings (a trailing dash/colon is preferred and most reliable; a looser
  fallback is used otherwise). Unusually formatted documents may need a custom pattern.
- LLM judgments vary run to run; for reliability-sensitive use, run multiple models or
  repeat runs and compare.
- The committee-chair and defense-readiness reviews are calibrated to a **typical
  (mid-tier) doctoral program** — the bar for a sound, defensible PhD dissertation, the
  level expected in a PhD course — not an elite/top-tier stretch bar.
- Claude models sometimes refuse sections of dissertations on offensive-security topics;
  refused sections are reported with no grade.

## License

MIT — see [LICENSE](LICENSE).

The MIT license covers disscheck's own code. disscheck reads PDFs with [PyMuPDF](https://pymupdf.readthedocs.io/), which is licensed separately: AGPL-3.0, or a commercial license from Artifex. Running disscheck on your own documents needs nothing further. If you redistribute it together with PyMuPDF, or offer it to other people as a hosted service, PyMuPDF's license terms apply, so read them first.
