# disscheck

**LLM-based dissertation compliance feedback.** Give it a dissertation draft and (optionally) a university handbook; it runs a structured LLM review and reports exactly what needs to be fixed — chapter by chapter, with grades, a verdict, and prioritized action items.

This is a generalized fork of the compliance-checking tooling originally built to evaluate one doctoral dissertation against the Marymount University handbook. It has been decoupled from that specific paper so it works for **any dissertation and any handbook**.

**Want to try it on your own paper without installing anything?** Open the notebook in Colab, add a free Gemini API key, and upload your PDF:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aryehnewman/disscheck/blob/main/disscheck_colab.ipynb)

```bash
disscheck draft.pdf                          # generic doctoral rubric (no handbook needed)
disscheck draft.pdf --handbook handbook.pdf  # checked against a specific handbook
```

## What it does

1. **Resolve requirements.** With a handbook, an LLM parses it (two passes: structure, then per-chapter detail) into a structured rubric, cached to JSON for reuse. Without a handbook, a **bundled generic doctoral rubric** is used (Introduction → Literature Review → Methodology → Results → Discussion).
2. **Check each chapter** against its requirements via LLM (`DynamicChapterChecker`).
3. **Review general quality** — grammar, missing citations, clarity, scholarly quality, contradictions, formatting style, paragraph structure, terminological precision — plus a per-chapter **committee-chair review** (originality, methodology, literature, argumentation, writing, depth) calibrated to a typical doctoral program, and a whole-document **defense-readiness review** that asks the question a committee actually decides at a defense: is the research gap clearly identified, do the stated contributions answer the research questions and close that gap, does filling it matter, does the problem→questions→method→results→contribution thread hold together, are the conclusions supported by the evidence, and are limitations/validity honestly addressed — ending in a holistic PASS/REVISE/FAIL defense verdict and the questions the committee would likely ask.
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
OPENAI_API_KEY=...        # for --model chatgpt
ANTHROPIC_API_KEY=...     # for --model claude
GOOGLE_API_KEY=...        # for --model gemini  (default)
```

## Usage

```bash
disscheck DRAFT [--handbook HANDBOOK] [--model chatgpt|claude|gemini]
                [--chapters N ...] [--no-quality] [--no-committee] [--no-defense-review]
                [-o report.json] [--rating-sheet ratings.csv] [-q]
```

| Flag | Meaning |
|------|---------|
| `DRAFT` | Path to the dissertation draft **PDF** (required). |
| `--handbook` | Handbook **PDF** (parsed by LLM) or a pre-parsed **`.json`**. Omit to use the generic rubric. |
| `--model` | `chatgpt`, `claude`, or `gemini` (default: `gemini`). |
| `--chapters` | Restrict to specific chapter numbers. |
| `--no-quality` | Skip the quality + committee pass (handbook compliance only). |
| `--no-committee` | Keep quality checks but skip the per-chapter committee-chair review. |
| `--no-defense-review` | Skip the whole-document defense-readiness review (gap/contribution, coherence, evidence, limitations). |
| `--no-cache` | Re-parse the handbook instead of using its cached `.requirements.json`. |
| `-o, --output` | Save the full `EvaluationResult` as JSON. |
| `--rating-sheet` | Export every feedback item to a rating sheet (`.csv` or `.json`) for human evaluation. |
| `--rate-all` | Include PASS items in the rating sheet (default: only WARN/FAIL). |
| `-q, --quiet` | Print only the score and verdict. |

Exit code mirrors the verdict: `0` PASS, `1` WARN/REVISE, `2` FAIL.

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
    base.py                 # Status, CheckResult, PDF loader, text metrics, JSON parsing
    llm_provider.py         # one OpenAI/Anthropic/Google client
    handbook_parser.py      # handbook PDF -> structured requirements (+ cache)
    dynamic_checker.py      # evaluate a chapter against its requirements
    quality.py              # grammar/clarity/style + committee-chair review
    scoring.py              # aggregate -> EvaluationResult + verdict
  defaults/
    generic_dissertation.requirements.json   # the handbook-free rubric
  reporting/
    rating_sheet.py         # human-rating export
examples/                   # sample requirement sets
tests/                      # smoke tests
```

## Notes & limitations

- **Input is PDF.** Compile LaTeX/Word to PDF first. Chapter detection looks for
  "Chapter N" headings (a trailing dash/colon is preferred and most reliable; a looser
  fallback is used otherwise). Unusually formatted documents may need a custom pattern.
- LLM judgments vary run to run; for reliability-sensitive use, run multiple models or
  repeat runs and compare.
- The committee-chair and defense-readiness reviews are calibrated to a **typical
  (mid-tier) doctoral program** — the bar for a sound, defensible PhD dissertation, the
  level expected in a PhD course — not an elite/top-tier stretch bar.

## License

MIT — see [LICENSE](LICENSE).
