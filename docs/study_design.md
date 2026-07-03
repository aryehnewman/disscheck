# disscheck multi-model study — design & analysis plan

Status: **draft for review.** Pins the design before spending compute so the
analysis is decided up front (pre-registration style).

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
- Handbook held constant: Marymount DSc rubric (cached requirements JSON).

## Scoring model

Each check rolls up into one of three **independent buckets**, each with its own
mean grade and pass/fail at **70**:

- **compliance** — handbook per-subsection requirement checks
- **quality** — grammar, citations, clarity, doctoral-quality, consistency,
  formatting, paragraph structure
- **deep** — committee review + defense-readiness (the "real scholarship" layer)

The **overall grade** is their equal-weighted mean (⅓ each); the **overall
verdict is a straight threshold** on that aggregate (≥70 = PASS) — there is no
critical-fail override, so one harsh finding can't fail the whole paper.
Validation: all five held-out (committee-passed) dissertations correctly PASS
under this scheme while the buckets still flag their weak areas. Section-length
checks are advisory only (~11% of findings, and they average *higher* than
content checks, so they don't distort the grade).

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
