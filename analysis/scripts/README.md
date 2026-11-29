# Study analysis scripts

Reproduce the paper's numbers from a local copy of the study data. Nothing here calls an API, and no script prints a dissertation's name.

Install what the scripts and the notebook need with `pip install -e ".[analysis]"` from the repo root.

The data is not in the repository. Each script expects, under the repo root:

- `results/study_<model>/review.xlsx`: one review workbook per model (`scripts/build_review_workbook.py`);
- `results/ground_truth/sample.csv`, `grades_author.csv`, `main_concerns.csv`: the ground-truth sample, the author's blind grades and usefulness ratings, and the author's main concerns per paper;
- `results/followup/holistic_blind_agent_grades.csv`, `skill_validation_grades.csv`: the two whole-dissertation agent runs (`id,grade,verdict`).

| Script | What it reports | Usage |
|---|---|---|
| `study_stats.py` | Between-model agreement on the 92 study papers (Kendall's W, pairwise Spearman, same pass/fail) and cost per model | `python study_stats.py REPO` |
| `gt_final_analysis.py` | Each model vs the author: rank, error, pass/fail at 60+, leave-one-out calibration; re-weighting test | `python gt_final_analysis.py REPO` |
| `gt_simulate.py` | How close re-scoring the saved outputs can get (leave-one-out selection, ridge, calibration), with a permutation test of the whole search | `python gt_simulate.py REPO [NPERM]` |
| `gt_rank_mapping.py` | Rank-based scoring: each model's percentile mapped onto the author's grade distribution | `python gt_rank_mapping.py REPO AGENT_CSV` |
| `gt_segments.py` | Coarse agreement: the author's grades by consensus fifth, top/bottom-k overlap, AUC, extremes | `python gt_segments.py REPO AGENT_CSV` |
| `gt_buckets.py` | Which score (compliance, writing quality, deep) tracks the author's grades and pass/fail | `python gt_buckets.py REPO` |
| `gt_check_alignment.py` | Which rubric checks track the author's grades; each model's scale compression | `python gt_check_alignment.py REPO` |
| `gt_sensitivity_exposed.py` | Agreement with the author with and without papers whose model scores were seen before blinding | `python gt_sensitivity_exposed.py REPO ID [ID ...]` |
| `gt_compare_holistic.py` | Whole-dissertation agent grades vs the author and vs the pipeline | `python gt_compare_holistic.py REPO AGENT_CSV` |
| `compare_agent_runs.py` | Agent run 1 vs run 2 on the same papers: Spearman, ICC(2,1), mean difference | `python compare_agent_runs.py RUN1_CSV RUN2_CSV` |
| `paper_figures.py` | The paper's figures (PDF, IEEE column width) and LaTeX tables | `python paper_figures.py REPO OUT_DIR` |

The analysis notebook (`../study_analysis.ipynb`, built by `../build_notebook.py`) covers the same ground interactively.
