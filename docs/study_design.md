# disscheck multi-model study — design & analysis plan

Status: **draft for review.** Pins the design before spending compute so the
analysis is decided up front (pre-registration style).

## As run (November 2026)

The study ran differently from the plan below. The plan is kept as written so
the deviations are visible.

- **Models: 8, not 11 variants.** Gemini 3.1 Pro, Gemini 3.8 Flash, Gemini 3.5
  Flash-Lite, Claude Opus 5.5, Claude Sonnet 5.5, Claude Haiku 4.5, GPT-6.1 Sol
  and DeepSeek V4 Pro, each at its default reasoning setting. No thinking
  ablation, and no repeat runs, so there is no noise-floor layer.
- **Corpus: 92 scored.** 103 dissertations collected (a ProQuest abstract
  export that was not a dissertation was dropped first), minus 7 development
  papers (used to build the tool), 1 anchor paper (its human grade informed
  the deep-score method) and 3 papers whose chapters could not be located.
- **Human layer: blind holistic grades, not a finding census.** One doctoral
  researcher graded 20 study papers (4 per fifth of the model consensus rank)
  on 0-100 without seeing any model output, then rated each model's most
  severe criticisms as useful / partly useful / not useful and listed the
  paper's main concerns. Two faculty raters are to grade 5 of the 20 for
  human-human agreement. A paper passes at 60+ (WARN counts as a pass).
- **Golden-set labels are not published.** The development and anchor papers'
  human grades stay local.

### Limitations (as run)

- **Single primary rater** for the 20 grades and the usefulness ratings; the
  faculty subset is pending.
- **Rater exposure.** 6 of the 20 papers had appeared with model scores in an
  early notebook table before blinding was added (the rater reports not having
  seen it); a sensitivity analysis without them is reported. The named
  feedback workbooks were on disk before grading; each blind grade was
  recorded before its workbook was opened. One blind grade was recoded from 60
  to 55 to match the rater's own blind FAIL verdict.
- **Text-layer repair.** 4 papers had broken PDF text layers and were repaired
  deterministically (font glyph matching or rebuilding words from character
  positions; no OCR, no LLM). Residual artifacts lowered mostly their writing
  grades. They were kept and excluded from the human sample.
- **Serving endpoint change.** The Gemini 3.1 Pro and 3.8 Flash study runs
  started on an AI Studio key and finished on a Vertex AI key (23 papers on
  AI Studio). Same model IDs and frozen code; `run_info` does not record the
  endpoint, so the split is identified by timestamps.
- **Pipeline version change.** Budget-thinking models (Haiku) shared the reply
  limit with their thinking, which cut off the long whole-document review. The
  fix (reply limit = thinking budget + answer room) shipped before the Haiku
  study run, so Haiku ran on the fixed code; each result's `run_info` records
  its commit. Even so, 5 Haiku
  papers lost the defense-readiness review, and their deep score rests on the
  research-rigor review alone. 3 Gemini Flash papers each lost one compliance
  section to truncation.
- **Refusals.** Only Claude models refused, all on offensive-security topics:
  Opus refused calls on 4 of 92 papers and Sonnet on 1. Refused sections are
  recorded with no grade, not rerun.
- **Check-name drift.** Haiku rewords about 6% of compliance check names; the
  analysis maps them back to the handbook names.
- **Haiku generation.** Haiku 4.5 is a generation older than Sonnet and Opus
  5.5, so Haiku-vs-Claude differences mix model size with generation.
- **Usefulness ratings for Haiku** cover 15 of the 20 papers (it was added
  after the first 5 were rated).

## Research questions

- **RQ1 — Divergence.** Given the same dissertation, do different LLMs (and
  thinking levels) produce similar compliance / quality / defense scores, or do
  they diverge — and on which dimensions?
- **RQ2 — Thinking effect.** Does a model's reasoning ("thinking") budget change
  its scoring *beyond run-to-run noise*?
- **RQ3 — Accuracy.** How accurate is each model's feedback against expert human
  judgment? (Scoped to Gemini, ChatGPT, Claude.)

## Variants (11)

`gemini · chatgpt · claude · claude:low · claude:max · fable · grok · deepseek · qwen · glm · kimi`

- **Thinking ablation on Claude:** low / regular / max (`thinking_budget` ≈
  2000 / 10000 / 24000).
- **Fable:** single comparison variant.
- Thinking budget only affects the Anthropic path (Claude, Fable). Other models
  run at their defaults.
- Vendor model IDs are pinned in `config.py` and **verified before the runs**;
  Grok / DeepSeek / Qwen / GLM / Kimi need their API keys set.

## Corpus

- ~100 dissertation PDFs. The **5 fine-tuning/dev papers are held out**. Study
  set = the remaining **~95**.
- Handbook held constant: one rubric, parsed from the program's dissertation
  handbook (cached requirements JSON). The rubric is not in this repository,
  because the handbook is the university's document; `docs/FREEZE.md` records
  its SHA-256.

## Scoring model

Two aggregation schemes are implemented over the SAME raw per-check grades
(`Config.aggregation`, `scripts/rescore.py -a`); the before/after comparison is
itself a study finding (see `dev/aggregation_comparison.md`).

**Aggregation A (baseline).** Each check rolls up into one of three
**independent buckets** — **compliance** (handbook per-subsection requirements),
**quality** (grammar, citations, clarity, doctoral-quality, consistency,
formatting, paragraph structure), **deep** (committee review + defense-readiness
+ research rigor) — each with its own mean grade and pass/fail at **70**. The
overall grade is their equal-weighted mean (⅓ each) and the verdict is a
straight threshold on it (≥70 = PASS). Known failure mode: compliance measures
handbook conformity, not quality (ρ≈0.3 with deep across the pilot corpus), and
averaging lets template polish offset a broken methodological core — it inverted
the pilot calibration pair.

**Aggregation B (current default).** Compliance is pulled out of the scalar and
reported separately as **submission readiness %**. The deep checks are tagged by
construct class and aggregated by what each class measures:

| axis | checks | aggregate |
|------|--------|-----------|
| **soundness** | Methodological Soundness ×5, Internal/Construct/Statistical Validity, Evidence, RQs Answered, Sample Adequacy, Coherence, Limitations, Feasibility, Object of Study, Field Alignment | mean of **worst 5** (a floor: one fatal flaw sinks a study) |
| **significance** | Novelty, Contribution Significance, Research Gap, Contribution Fills Gap, Originality ×5 | mean of **top 3** (a peak: one real contribution suffices) |
| **craft** | Scholarly Writing ×5, Command of Literature ×5, Technical Sophistication ×5, Intellectual Rigor ×5, Generalizability, Focus & Relevance | plain mean |

Human-review-derived checks (added from the candidate's own paper critiques, so
the tool grades what the human rater grades — construct alignment for the QWK
analysis): **Object of Study** ("what exactly is being studied?" — soundness),
**Field Alignment** (core contribution within the program's field — soundness),
**Focus & Relevance** (share of content that bears on the RQs — craft),
**Terminological Precision** (standard terms; no undefined metrics like "86%
predictability" — quality bucket). The defense verdict also emits a non-scored
**publishable-merit** litmus (yes/borderline/no), adjudicated for real by the
GroundTruth downstream-outcome columns. The gap/novelty prompts now probe
ADJACENT DISCIPLINES: a gap in the author's bibliography is not a gap in the
literature.

The **composite** — used only where one scalar is unavoidable — is
`0.5·soundness + 0.3·significance + 0.2·craft` (placeholder weights, to be
refit against ground-truth anchor ranks). Default reporting is the **three
axes + readiness**, not the scalar. Verdict bands are non-overlapping:
**FAIL < 60 · WARN 60–69 · PASS ≥ 70**. A **divergence flag**
(“template-polished, substance-weak”) fires when compliance − deep ≥ 15.

**Gates are OFF by default** (`Config.soundness_gates=()`). Hard caps keyed to
the worst *single* soundness check were tried and rolled back as too
aggressive: on the pilot corpus they quantized five of seven papers onto cap
values, a single 15-grade Feasibility finding tied the calibration pair the
raw grades separate, and one regraded check moved a paper a whole tier —
single-check floors inherit single-run jitter. The worst-5 soundness axis
already carries the weakness signal into the composite smoothly. Calibrated
gates can be re-enabled by the anchor refit if the ground truth supports them;
`composite_uncapped` is stored in every eval either way.

**N/A convention (state in methods):** checks returned without a grade — wholly
inapplicable requirements (e.g. an unconducted pilot study, Artifact Value) and
failed LLM calls — are excluded from **every** denominator: bucket means, axis
aggregates, the soundness minimum, and pass rates.

Section-length checks are advisory only (~11% of findings, and they average
*higher* than content checks, so they don't distort the grade).

## Three layers

### 1. Divergence — no human rating
- Run all **11 variants × ~95 papers**.
- Per paper, compare: overall grade, verdict, compliance rate, per-chapter
  grades, and every quality / committee / defense dimension.
- Metrics: range & mean-absolute-difference across variants, agreement (ICC),
  verdict-agreement rate, and *where* divergence concentrates (which dimensions).
- Unit of analysis = **paper**.
- Tooling: `scripts/run_variants.py` → `scripts/build_divergence.py`.

### 2. Noise floor — replication
- Each variant × **10 papers × 3 repeats** at identical settings.
- Estimate within-setting SD (run-to-run jitter) per metric.
- **A thinking/model effect only counts if the between-setting difference
  exceeds the within-setting noise.** Report effect sizes against this SD.

### 3. Accuracy — human-rated
- Models: **Gemini, ChatGPT, Claude only.**
- **20 papers × 3 models = 60 units.**
- **Rate every finding** (full census, ~150–200/unit, ~12k judgments) for:
  `is_accurate` (is the finding factually correct?), `recommend_fix`,
  `feedback_depth` (shallow ↔ structural).
- **Raters:** candidate rates all (primary). Professor + a 2nd faculty member
  double-rate a **~15% subset**; report Cohen's / Fleiss κ.
- **Not blinded** (model identity visible). Potential rater bias disclosed as a
  limitation, mitigated by the κ subset.
- **Recall** (issues the model *missed*) is **out of scope for v1** — it needs an
  independent gold "issues that truly exist" list per paper. Future work.

## Analysis plan (accuracy)

- **Primary outcome:** per-unit accuracy rate = accurate / total findings.
  Because it's a census, there is **no within-unit sampling error**.
- **Unit of inference = paper** (N = 20 per model). Individual findings are
  clustered within paper, so the raw ~12k is **not** the sample size — reporting
  N = 12,000 would be pseudoreplication.
- **Model:** mixed-effects logistic `accurate ~ model + (1 | paper)`, or
  paper-clustered proportions. Report per-model accuracy with 95% CI (paper as
  the cluster) and **paired** model-vs-model differences (same 20 papers →
  extra power).
- **Expected precision:** per-model ≈ **±4–5%**; paired comparisons resolve
  ~5-point gaps. Firmed once the intra-paper correlation (ICC) is estimated from
  the first ~5 rated papers.
- **Secondary:** accuracy by dimension (compliance vs quality vs committee vs
  defense) and by verdict (does the tool over- or under-flag? — PASS vs
  WARN/FAIL accuracy).

## Determinism / settings

- Temperatures per existing config (0.1–0.3); documented. LLMs are
  non-deterministic — which is exactly why the noise-floor layer exists.
- Model IDs pinned; no mid-study version changes.

## Limitations (to disclose)

- Single primary rater, **not blinded** (potential bias); mitigated by the κ
  subset.
- One handbook / one field (cybersecurity DSc) — limited generalization.
- **Precision-focused; recall deferred.**
- Vendor model versions can drift between runs.

## Tooling map

| step | tool | output |
|------|------|--------|
| run variants | `scripts/run_variants.py` | `<paper>__<variant>.eval.json` (+ `.ratings.csv --rate-all`) |
| divergence (RQ1/2) | `scripts/build_divergence.py` | `divergence.xlsx` (metric × variant, spread) |
| accuracy sheet (RQ3) | `scripts/build_review_workbook.py` | `review.xlsx`, one tab per (paper, model), all findings + blank rater columns |

## Effort / cost gut-check

- Divergence: ~95 × 11 ≈ **1,045 runs** (parallelize; budget multi-vendor API).
- Noise floor: 11 × 10 × 3 = **330 runs**.
- Accuracy runs: 20 × 3 = **60 runs** (a subset of divergence if the 20 ⊂ 95).
- Human rating: **~12k judgments** (census) — large; budget the time.

## Open items

- [ ] Add `kimi` (Moonshot) to the model registry.
- [ ] Verify vendor model IDs (grok / deepseek / qwen / glm / kimi) + set keys.
- [ ] Pick the 20 accuracy papers (subset of the 95) and the ~15% κ subset.
- [ ] Estimate ICC from the first ~5 rated papers; finalize CI statement.
