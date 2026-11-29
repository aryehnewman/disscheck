"""Build analysis/study_analysis.ipynb -- model-selectable analysis (no outputs, no data).

usage: python analysis/build_notebook.py [OUT.ipynb]     (default: study_analysis.ipynb next to this file)

Edit this file, not the notebook: the notebook is generated. It embeds no data; it reads the
review workbooks and the ground-truth files from results/ when run.
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("study_analysis.ipynb")
cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n")})


def code(src):
    # Code is collapsed by default: jupyter.source_hidden (VS Code / JupyterLab) and the Colab
    # "form" view, so readers see the charts and tables; click a cell's bar to expand its code.
    meta = {"jupyter": {"source_hidden": True}, "cellView": "form"}
    cells.append({"cell_type": "code", "metadata": meta,
                  "execution_count": None, "outputs": [], "source": src.strip("\n")})


md(r"""
# disscheck results: what the scores show

Just **Run all**. The notebook finds every `review.xlsx` produced by `scripts/build_review_workbook.py`, works out which model made each one, and by default analyses **the whole population: every model on the study set**.

Code cells are collapsed so only results show; click a cell's bar to see or edit its code. To narrow the analysis, expand the **Optional filters** cell below and set `MODELS` to one or more models (e.g. `sol, haiku`), or switch `SET` to the golden set. The filter applies to every section.

### The study at a glance

1. **The sample**: dissertations collected, exclusions, publication year, topics, length, citations
2. **Ground truth**: the author's and faculty grades vs the models, how useful the feedback is, agreement at the extremes, and whole-dissertation agent graders
3. **The models**: papers, cost, time, retries, refusals per model
4. **Pass rates**: would each model pass these dissertations?
5. **Different scores, same ranking**: the models agree on which papers are best and worst
6. **Do the models agree on *what* is wrong?** Subsection-level agreement, consensus problems
7. **What do failing papers look like?** Citations, length, figures, design vs the scores
8. **Chapter by chapter, or the whole document?** Do the two review levels agree?

### The population in depth

*Per-paper scores are averaged over the selected models; checks are pooled.*

9. How often papers pass vs fail
10. Do the three scores move together?
11. What dissertations most often fail
12. What they almost always get right
13. Strongest and weakest areas
14. How the grader grades
15. Papers that look better than they are

### Across models

16. Model comparison
17. **Golden set**: each model vs the author's grades
18. **Nitpicks vs paper-breaking flaws**
19. **Handbook blind spots**
20. Value for money, length bias, the most contested papers

### Running it

- **Locally** (VS Code / Jupyter), it searches `results/` by itself.
- **In Colab**, upload the analysis bundle (`disscheck_analysis_bundle.zip`) when asked; it is unpacked automatically. Loose files work too: the `review.xlsx` workbooks plus `anchors.csv`, `proquest_metadata.csv` and `paper_features.csv`. The workbooks name real dissertations, so uploading them puts them on Google's servers.
- To dig further, add cells anywhere: `summary_long` (one row per paper and model), `checks` (every check), `RUNS` (every run found) and `load_run(...)` are ready to use.
""")

md(r"""
## 0 · Setup

Filters, data loading and chart style. Nothing to read here; fold this section away with the
arrow next to the heading. Expand **Optional filters** to narrow the analysis to some models or
to the golden set.
""")

code(r"""
#@title Optional filters { run: "auto" }
MODELS = "all"  #@param {type: "string"}
# "all" = every model found (the default). To narrow the whole notebook, list models separated by
# commas; any part of a model id works, e.g. "sol, haiku" or "gemini-3.1-pro-preview".
SET = "study"  #@param ["study", "golden"]
# study  = the 92-paper study set; golden = the development papers the author graded by hand
""")

code(r"""
#@title Find and load the workbooks
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import zipfile


def find_books():
    return sorted({p.resolve() for pat in ("results/*/review.xlsx", "../results/*/review.xlsx",
                                           "*/review.xlsx", "*.xlsx") for p in Path(".").glob(pat)})


found = find_books()
try:
    from google.colab import files  # pyright: ignore[reportMissingImports]
    if not found:
        print("Upload the analysis bundle (one .zip), or review.xlsx files plus anchors.csv, "
              "proquest_metadata.csv and paper_features.csv.")
        for name in files.upload():
            if name.endswith(".zip"):
                zipfile.ZipFile(name).extractall(".")
        found = find_books()
except ImportError:
    pass
if not found:
    raise FileNotFoundError("No review.xlsx found. Run scripts/build_review_workbook.py first.")


def fix_name(paper, variant):
    # Older workbooks split "<paper>__<variant>" at the FIRST "__", so a paper whose name
    # ends in "_" lost that underscore to the variant ("_gemini-flash-lite"). Undo that.
    variant = str(variant)
    lead = len(variant) - len(variant.lstrip("_"))
    return str(paper) + "_" * lead, variant.lstrip("_")


def split_stem(stem):
    m = re.match(r"^(.*?)__([A-Za-z][\w.-]*)$", str(stem))
    return (m.group(1), m.group(2)) if m else (str(stem), "")


RUNS = []          # one entry per (workbook, model)
for path in found:
    try:
        book = pd.ExcelFile(path)
        acct = book.parse("Run accounting")
    except Exception:
        continue
    acct = acct[acct["paper"] != "TOTAL"].copy()
    acct[["paper", "variant"]] = [fix_name(p, v) for p, v in zip(acct["paper"], acct["variant"].fillna(""))]
    for (variant, model_id), grp in acct.groupby(["variant", "model_id"]):
        RUNS.append({"workbook": path, "variant": variant, "model": model_id,
                     "papers": len(grp), "cost": grp["cost USD"].sum()})
RUNS = pd.DataFrame(RUNS)
RUNS["set"] = np.where(RUNS["papers"] <= 10, "golden", "study")
# A model can appear in several workbooks (e.g. its own and a combined all-models one). Keep one
# per (model, set): the most complete run, and among equals the workbook with the fewest models.
RUNS["_models_in_book"] = RUNS.groupby("workbook")["model"].transform("nunique")
RUNS = (RUNS.sort_values(["papers", "_models_in_book"], ascending=[False, True])
            .drop_duplicates(["model", "set"]).drop(columns="_models_in_book").reset_index(drop=True))
if MODELS.strip().lower() not in ("", "all"):
    wanted = [w.strip().lower() for w in MODELS.split(",") if w.strip()]
    RUNS = RUNS[RUNS["model"].str.lower().apply(lambda m: any(w in m for w in wanted))].reset_index(drop=True)
    if RUNS.empty:
        raise ValueError(f"No model matches MODELS = {MODELS!r}")

overview = []
for m, g in RUNS.groupby("model"):
    papers = {s: int(g.loc[g["set"] == s, "papers"].sum()) for s in ("study", "golden")}
    overview.append({"model": m, "study papers": papers["study"], "golden papers": papers["golden"],
                     "cost $": round(float(g["cost"].sum()), 2)})
overview = pd.DataFrame(overview).sort_values(["study papers", "model"], ascending=[False, True]).set_index("model")
overview.loc["TOTAL"] = overview.sum()
overview[["study papers", "golden papers"]] = overview[["study papers", "golden papers"]].astype(int)
print(f"{len(overview) - 1} models found (cost = study + golden runs)")
display(overview.rename_axis(index=None, columns="model"))

# Ground-truth sample (section 2). While the author's grading is unfinished, the sampled papers are
# shown everywhere in this notebook by their GT id, never by name, so model scores can't bias grades.
GT_DIR = next((Path(p) for p in ("results/ground_truth", "../results/ground_truth", "ground_truth")
               if (Path(p) / "sample.csv").exists()), None)
GT_SAMPLE = pd.read_csv(GT_DIR / "sample.csv") if GT_DIR else pd.DataFrame(columns=["id", "pdf", "faculty_subset"])
GT_SAMPLE["paper"] = GT_SAMPLE["pdf"].astype(str).str.replace(r"\.pdf$", "", regex=True)
_author = pd.read_csv(GT_DIR / "grades_author.csv") if GT_DIR else pd.DataFrame(columns=["grade_0_100"])
GT_DONE = int(pd.to_numeric(_author["grade_0_100"], errors="coerce").notna().sum())
BLIND = dict(zip(GT_SAMPLE["paper"], GT_SAMPLE["id"])) if GT_DIR and GT_DONE < len(GT_SAMPLE) else {}
if BLIND:
    print(f"Ground-truth grading in progress ({GT_DONE}/{len(GT_SAMPLE)} graded): "
          f"the {len(BLIND)} sampled papers are shown as GT01-GT{len(BLIND):02d} throughout.")


# De-identified export: with DISSCHECK_ANON=1 every paper is shown as P001, P002, ... (stable
# within a run; names sharing their first 20 letters map to the same id).
import os
ANON = os.environ.get("DISSCHECK_ANON", "") == "1"
_anon_ids = {}


def _canon(p):
    return re.sub(r"[^A-Za-z0-9]", "", str(p))[:20].lower()


def blind(df, col="paper"):
    if col in df and (BLIND or ANON):
        def f(p):
            if p in BLIND:
                return BLIND[p]
            if ANON:
                return _anon_ids.setdefault(_canon(p), f"P{len(_anon_ids) + 1:03d}")
            return p
        df[col] = df[col].map(f)
    return df


# Handbook check names. A model sometimes rewords a compliance check's name in its reply (Haiku 4.5
# often appends the requirement text: "Frame the Gap: Briefly summarize ..."), which would split one
# check into several. Map "<handbook name>: <anything>" back to the handbook's name.
# The study's handbook rubric is not distributed with the repository; put your copy next to
# this notebook as handbook.requirements.json (git ignores it).
_REQ = next((Path(p) for p in ("handbook.requirements.json",
                               "analysis/handbook.requirements.json")
             if Path(p).exists()), None)
REQ_NAMES = set()


def _req_names(o):
    if isinstance(o, dict):
        for r in o.get("requirements") or []:
            if isinstance(r, dict) and r.get("name"):
                REQ_NAMES.add(r["name"])
        for v in o.values():
            _req_names(v)
    elif isinstance(o, list):
        for v in o:
            _req_names(v)


if _REQ:
    _req_names(json.loads(_REQ.read_text(encoding="utf-8")))
_renamed = [0]


def canon_check(name):
    if not REQ_NAMES or name in REQ_NAMES:
        return name
    head = str(name).split(": ", 1)[0]
    if head in REQ_NAMES:
        _renamed[0] += 1
        return head
    return name


_cache = {}


def load_run(run):
    # (summary, checks) for one model in one workbook, with paper names repaired (and blinded).
    key = (run["workbook"], run["variant"])
    if key not in _cache:
        book = pd.ExcelFile(run["workbook"])
        s = book.parse("Summary")
        s[["paper", "variant"]] = [split_stem(p) for p in s["paper"]]
        s = s[s["variant"] == run["variant"]].copy()
        # keep_default_na=False: pandas would otherwise read the verdict "N/A" as missing.
        c = book.parse("All checks", keep_default_na=False)
        c[["paper", "variant"]] = [fix_name(p, v) for p, v in zip(c["paper"], c["variant"])]
        c = c[c["variant"] == run["variant"]].copy()
        c["grade"] = pd.to_numeric(c["grade"], errors="coerce")
        c["verdict"] = c["verdict"].replace("WARNING", "WARN")
        comp = c["bucket"] == "compliance"
        c.loc[comp, "check"] = c.loc[comp, "check"].map(canon_check)
        _cache[key] = (blind(s), blind(c))
    return _cache[key]


BUCKETS = ["compliance", "quality", "deep"]
pick = RUNS[RUNS["set"] == SET]
if pick.empty:
    raise ValueError(f"No {SET} runs found. Available:\n{RUNS[['model', 'set', 'papers']]}")
MODEL_IDS = sorted(pick["model"])
LABEL = MODEL_IDS[0] if len(MODEL_IDS) == 1 else f"all {len(MODEL_IDS)} models"
# Population tables for the in-depth sections:
#   summary_long: one row per (paper, model);  summary: one row per paper, averaged over models
#   checks: every check from every selected model (with a `model` column)
summary_long = pd.concat([load_run(r)[0].assign(model=r["model"]) for _, r in pick.iterrows()], ignore_index=True)
checks = pd.concat([load_run(r)[1].assign(model=r["model"]) for _, r in pick.iterrows()], ignore_index=True)
summary = summary_long.groupby("paper")[BUCKETS].mean().reset_index()
summary["verdict"] = summary_long.groupby("paper")["verdict"].agg(lambda v: v.mode().iloc[0]).values
graded = checks[checks["verdict"] != "N/A"].copy()
print(f"Analysing {LABEL} on the {SET} set: {summary['paper'].nunique()} papers, "
      f"{len(checks):,} checks ({len(checks) - len(graded):,} N/A), cost ${pick['cost'].sum():.2f}")
if not REQ_NAMES:
    print("Handbook rules file (handbook.requirements.json) not found: compliance check names "
          "are used as the models wrote them.")
elif _renamed[0]:
    print(f"{_renamed[0]:,} compliance checks whose name a model had reworded were matched back to the handbook's name.")
if len(MODEL_IDS) > 1:
    print("Per-paper scores in the in-depth sections are averaged over the models; "
          "per-check statistics pool every model's checks.")
""")

code(r"""
#@title Chart style
import matplotlib as mpl
import matplotlib.pyplot as plt

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e7e6e2"
BLUE = "#2a78d6"                                     # single-series colour
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]           # categorical, fixed order (<= 3 models)
STATUS = {"PASS": "#0ca30c", "WARN": "#fab219", "FAIL": "#d03b3b", "N/A": "#c3c2b7"}
LABEL_INK = {"PASS": "#ffffff", "WARN": INK, "FAIL": "#ffffff", "N/A": INK}
mpl.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linestyle": "-", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "font.size": 10, "figure.dpi": 110,
})


def band(g):
    # The reported verdict bands: FAIL < 60, WARN 60-69, PASS >= 70.
    return "PASS" if g >= 70 else "WARN" if g >= 60 else "FAIL"


PASS_LINE = 60   # a paper passes at 60+: WARN still counts as a pass, only FAIL fails


def stacked_share(ax, table, title, unit="checks"):
    # 100% horizontal bars, one per row of `table` (columns = verdicts).
    order = [c for c in ["PASS", "WARN", "FAIL", "N/A"] if c in table.columns]
    shares = table[order].div(table[order].sum(axis=1), axis=0) * 100
    left = np.zeros(len(shares))
    for v in order:
        ax.barh(shares.index, shares[v], left=left, color=STATUS[v], label=v,
                edgecolor=SURFACE, linewidth=2, height=0.6)
        for i, (x0, w) in enumerate(zip(left, shares[v])):
            if w >= 6:
                ax.text(x0 + w / 2, i, f"{w:.0f}%", ha="center", va="center",
                        color=LABEL_INK[v], fontsize=9, fontweight="bold")
        left += shares[v].to_numpy()
    ax.set_xlim(0, 100); ax.set_xlabel(f"% of {unit}")
    ax.grid(axis="y", visible=False); ax.invert_yaxis(); ax.set_title(title)
    ax.legend(ncol=len(order), loc="lower left", bbox_to_anchor=(0, -0.42), frameon=False)


def rank_bars(df, col, title, xlabel):
    df = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(df) + 1), constrained_layout=True)
    ax.barh(range(len(df)), df[col], color=BLUE, height=0.62)
    ax.set_yticks(range(len(df)), [k if len(k) <= 60 else k[:57] + "..." for k in df["key"].astype(str)])
    for y, v in enumerate(df[col]):
        ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(0, 105); ax.set_xlabel(xlabel); ax.set_title(title)
    ax.grid(axis="y", visible=False)
    plt.show()
""")

md(r"""
## 1 · The sample: which dissertations, and why

Every Marymount DSc cybersecurity dissertation available in ProQuest was collected (a ProQuest
abstract export, not a dissertation, was dropped first). The **golden set** is the development
set: the papers used to build and tune the tool, four of them hand-graded by the author — these
are the true labels. A fifth hand-graded paper was used while building the tool to
choose how the deep score is calculated, so it is **held out** of both sets: a paper that helped
tune the scoring cannot also test it. Three papers were excluded because they could not be
parsed reliably. The remaining **92** form the **study set**, scored by every model; 4 of them
had a broken PDF text layer that was repaired before scoring.
""")

code(r"""
FLOW = [  # (step, papers, kind)
    ("Dissertations collected", 103, "total"),
    ("Golden / development set (tool built on these)", 7, "set aside"),
    ("Held out: hand-graded paper used to tune the scoring", 1, "set aside"),
    ("Excluded: could not be parsed reliably", 3, "excluded"),
    ("Study set (scored by every model)", 92, "study"),
]
REPAIRED = 4    # study papers whose broken PDF text layer was repaired before scoring
GRADED = 4      # golden papers the author graded by hand (+ the anchor)
assert FLOW[0][1] - sum(n for _, n, k in FLOW[1:4]) == FLOW[4][1], "the flow does not add up"

colors = {"total": INK2, "set aside": "#fab219", "excluded": "#d03b3b", "study": BLUE}
fig, ax = plt.subplots(figsize=(8, 2.8), constrained_layout=True)
labels = [s for s, _, _ in FLOW]
ax.barh(labels, [n for _, n, _ in FLOW], color=[colors[k] for _, _, k in FLOW], height=0.6)
for y, (_, n, _) in enumerate(FLOW):
    ax.text(n + 1, y, str(n), va="center", fontsize=9, color=INK2)
ax.invert_yaxis(); ax.set_xlim(0, 115); ax.grid(axis="y", visible=False)
ax.set_xlabel("dissertations"); ax.set_title("Collected to study set")
plt.show()
""")

code(r"""
#@title Length of the dissertations (from paper_features.csv, measured from the PDFs)
def first_existing(name, folders=("corpus", "../corpus", ".")):
    return next((Path(f) / name for f in folders if (Path(f) / name).exists()), None)


FEAT = first_existing("paper_features.csv")
if FEAT is None:
    print("No paper_features.csv found; skipping the length distribution.")
else:
    L = pd.read_csv(FEAT)
    L = L[L["set"] == "study"]
    for col, title, unit in [("pages (Ch1-5)", "Pages per dissertation (chapters 1-5)", "pages"),
                             ("words (Ch1-5)", "Words per dissertation (chapters 1-5)", "words")]:
        fig, ax = plt.subplots(figsize=(7.5, 3), constrained_layout=True)
        ax.hist(L[col], bins=18, color=BLUE, edgecolor=SURFACE)
        med = L[col].median()
        ax.axvline(med, color=INK, linewidth=1.2, linestyle="--")
        ax.text(med, ax.get_ylim()[1] * 0.95, f"  median {med:,.0f}", va="top", fontsize=8.5, color=INK)
        ax.set_xlabel(unit); ax.set_ylabel("dissertations"); ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
        if unit == "words":
            ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.set_title(f"{title}, {len(L)} study papers")
        plt.show()
""")

code(r"""
#@title Publication year, topic and design (from the ProQuest export; local runs only)
META = next((p for p in (Path("corpus/proquest_metadata.csv"), Path("../corpus/proquest_metadata.csv"),
                         Path("proquest_metadata.csv")) if p.exists()), None)
if META is None:
    print("No proquest_metadata.csv found; skipping (it is built locally from the ProQuest export "
          "and holds no student names).")
else:
    meta = pd.read_csv(META)
    inset = meta[meta["set"].isin(["study", "golden", "anchor", "excluded"])].copy()
    study_meta = meta[meta["set"] == "study"].copy()
    print(f"ProQuest metadata matched for {len(study_meta)} of {FLOW[4][1]} study dissertations "
          f"({len(study_meta) / FLOW[4][1] * 100:.0f}%), {len(inset)} of {FLOW[0][1]} collected. "
          f"Each dissertation is one student, so these are also student counts.")
    yrs = study_meta["year"].dropna().astype(int)

    yc = yrs.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7.5, 3), constrained_layout=True)
    ax.bar(yc.index.astype(str), yc.values, color=BLUE, width=0.65)
    for x, v in zip(yc.index.astype(str), yc.values):
        ax.text(x, v + 0.5, str(v), ha="center", fontsize=8.5, color=INK2)
    ax.set_ylabel("dissertations"); ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
    ax.set_title("Study dissertations by publication year (2026 runs to July)")
    plt.show()

    dc = study_meta["design"].value_counts().iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.36 * len(dc) + 1.1), constrained_layout=True)
    ax.barh(dc.index, dc.values, color=BLUE, height=0.6)
    for y, v in enumerate(dc.values):
        ax.text(v + 0.3, y, str(v), va="center", fontsize=8.5, color=INK2)
    ax.set_xlabel("dissertations"); ax.grid(axis="y", visible=False)
    ax.set_title("Research design (from title and abstract; approximate)")
    plt.show()

    def top_terms(col, n=10):
        s = study_meta[col].fillna("").str.split(";").explode().str.strip()
        s = s[s != ""].str.replace(r"^\d{4}:\s*", "", regex=True)
        return s.value_counts().head(n)

    for col, title in [("subjects", "Top ProQuest subject categories"), ("keywords", "Top author keywords")]:
        t = top_terms(col).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7.5, 0.36 * len(t) + 1.1), constrained_layout=True)
        ax.barh(t.index, t.values / len(study_meta) * 100, color=BLUE, height=0.6)
        for y, v in enumerate(t.values):
            ax.text(v / len(study_meta) * 100 + 0.8, y, str(v), va="center", fontsize=8, color=INK2)
        ax.set_xlabel("% of study dissertations"); ax.grid(axis="y", visible=False)
        ax.set_title(title)
        plt.show()

    sup = study_meta["advisor"].value_counts()
    print(f"Students per advisor: median {sup.median():.0f}, max {sup.max()}; "
          f"the top 3 advisors supervised {sup.head(3).sum()} of {len(study_meta)} matched dissertations.")
""")

code(r"""
#@title Citations per dissertation (measured from the PDFs)
if FEAT is None:
    print("No paper_features.csv found; skipping (it is built locally from the PDFs).")
else:
    feat_all = pd.read_csv(FEAT)
    cites = feat_all[feat_all["set"] == "study"]

    fig, ax = plt.subplots(figsize=(7.5, 3), constrained_layout=True)
    x = cites["in-text citations"]
    ax.hist(x, bins=20, color=BLUE, edgecolor=SURFACE)
    for v, style, name in [(x.median(), "--", "median"), (x.mean(), ":", "average")]:
        ax.axvline(v, color=INK, linewidth=1.3, linestyle=style)
        ax.text(v, ax.get_ylim()[1] * (0.95 if name == "median" else 0.82), f"  {name} {v:,.0f}",
                va="top", fontsize=8.5, color=INK)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("in-text citations in chapters 1-5"); ax.set_ylabel("dissertations")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"In-text citations per dissertation, {len(cites)} study papers")
    plt.show()
""")

md(r"""
## 2 · Ground truth: how do the models compare with human graders?

Agreement *between* models (sections 5–6) is not the same as being *right*. Two layers of human
judgment anchor the study:

1. **Golden set** (below): the author's grades on the development papers. In-sample: the tool was
   tuned on them, so they show fit, not validity.
2. **Ground-truth sample**: 20 study papers the author had not read, drawn at random, **4 from each
   fifth** of the models' consensus ranking (so the set runs from strong to weak), excluding papers
   whose model scores had been shown. The author grades all 20 **blind to the model scores**; two
   faculty members independently grade the **same 5** of them, so human-to-human agreement gives the
   benchmark a model has to meet. Only **after** grading a paper does a grader open its reviewer
   report (each model's scores and main criticisms, models shown as shuffled letters A–H) and rate
   each reviewer **useful / partly useful / not useful** in the same grading sheet.

**Metrics, fixed before grading:** for each model against the author: rank correlation (Spearman),
same-verdict rate, mean absolute difference, raw and after a one-number calibration fitted on the
other papers (leave-one-out). Between humans, on the 5 shared papers: ICC(2,1) for the grades and
Fleiss' kappa for the verdicts. Feedback: the share of papers on which each model's review was rated
useful, partly useful or not useful.

While grading is in progress (from 5 graded papers on), the model-vs-author comparison runs on the
papers graded so far, as an interim look; ungraded papers never appear in it.
""")

code(r"""
#@title Golden set: the author's labels (and faculty verdicts, when collected)
ANCH = next((p for p in (Path("anchors.csv"), Path("dev/anchors.csv"), Path("../dev/anchors.csv"))
             if p.exists()), None)
golden_runs = RUNS[RUNS["set"] == "golden"]
gold_papers = sorted(set().union(*[set(load_run(r)[0]["paper"]) for _, r in golden_runs.iterrows()])) \
    if len(golden_runs) else []
labels = pd.read_csv(ANCH) if ANCH else pd.DataFrame(columns=["paper", "human_grade"])
if "faculty_verdict" not in labels:
    labels["faculty_verdict"] = None
# faculty_verdict: a faculty reviewer's PASS / WARN / FAIL on the same paper, to check whether
# faculty agree with the author's labels. Blank until collected; fill it in dev/anchors.csv.
FACULTY = {str(k): (v if isinstance(v, str) and v.strip() else None)
           for k, v in zip(labels["paper"], labels["faculty_verdict"])}


def lookup(p, col):
    return next((v for k, v in zip(labels["paper"], labels[col]) if p.startswith(str(k)[:20])), None)


rows = []
for p in gold_papers:
    g = lookup(p, "human_grade")
    rows.append({"paper": p, "role": "golden set", "author grade": g,
                 "author verdict": band(g) if g is not None else "not graded",
                 "faculty verdict": next((v for k, v in FACULTY.items() if p.startswith(k[:20])), None)})
for k, v in zip(labels["paper"], labels["human_grade"]):
    if not any(p.startswith(str(k)[:20]) for p in gold_papers):
        rows.append({"paper": k, "role": "held out (used to tune the scoring)", "author grade": v,
                     "author verdict": band(v), "faculty verdict": FACULTY.get(str(k))})
gold_table = pd.DataFrame(rows).sort_values("author grade", ascending=False, na_position="last").reset_index(drop=True)
gold_table["faculty agrees with author"] = [
    (str(f).strip().upper().replace("WARNING", "WARN") == a) if f is not None and a != "not graded" else None
    for f, a in zip(gold_table["faculty verdict"], gold_table["author verdict"])]
display(gold_table)
n_fac = gold_table["faculty verdict"].notna().sum()
print(f"Faculty verdicts collected: {n_fac} of {len(gold_table)}"
      + ("" if n_fac else " (add them in the faculty_verdict column of dev/anchors.csv)"))
""")

code(r"""
#@title Ground-truth sample: grading progress, human agreement, and each model vs the author
def read_grades(name):
    f = GT_DIR / name if GT_DIR else None
    if f is None or not f.exists():
        return pd.DataFrame(columns=["id", "grade", "verdict"])
    g = pd.read_csv(f)
    g["grade"] = pd.to_numeric(g["grade_0_100"], errors="coerce")
    v = g["verdict_PASS_WARN_FAIL"].fillna("").astype(str).str.strip().str.upper().replace({"WARNING": "WARN"})
    g["verdict"] = np.where(v.isin(["PASS", "WARN", "FAIL"]), v, g["grade"].map(lambda x: band(x) if pd.notna(x) else ""))
    return g[["id", "grade", "verdict"]]


def icc_2_1(X):
    # two-way random effects, absolute agreement, single rater (Shrout & Fleiss ICC(2,1))
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    gm = X.mean()
    ssr = k * ((X.mean(axis=1) - gm) ** 2).sum()
    ssc = n * ((X.mean(axis=0) - gm) ** 2).sum()
    sse = ((X - gm) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def fleiss(labels):
    # labels: list of per-item lists of categories (same number of raters per item)
    cats = sorted({c for row in labels for c in row})
    counts = np.array([[row.count(c) for c in cats] for row in labels], dtype=float)
    n = counts.sum(axis=1)[0]
    P = ((counts ** 2).sum(axis=1) - n) / (n * (n - 1))
    pj = counts.sum(axis=0) / counts.sum()
    pe = (pj ** 2).sum()
    return (P.mean() - pe) / (1 - pe) if pe < 1 else np.nan


if GT_DIR is None:
    print("No ground-truth sample found (results/ground_truth/sample.csv); skipping.")
else:
    GA, GFA, GFB = read_grades("grades_author.csv"), read_grades("grades_faculty_A.csv"), read_grades("grades_faculty_B.csv")
    n_fac = int(GT_SAMPLE["faculty_subset"].sum())
    progress = pd.DataFrame({"papers assigned": [len(GT_SAMPLE), n_fac, n_fac],
                             "graded": [int(GA["grade"].notna().sum()), int(GFA["grade"].notna().sum()),
                                        int(GFB["grade"].notna().sum())]},
                            index=["author", "faculty A", "faculty B"]).rename_axis(index=None, columns="grader")
    display(progress)

    # human-to-human agreement on the shared papers
    H = (GA.set_index("id")["grade"].rename("author").to_frame()
         .join(GFA.set_index("id")["grade"].rename("faculty A"))
         .join(GFB.set_index("id")["grade"].rename("faculty B"))).dropna()
    if len(H) >= 3:
        Hv = (GA.set_index("id")["verdict"].rename("author").to_frame()
              .join(GFA.set_index("id")["verdict"].rename("faculty A"))
              .join(GFB.set_index("id")["verdict"].rename("faculty B"))).loc[H.index]
        print(f"Human agreement on {len(H)} shared papers: ICC(2,1) = {icc_2_1(H.values):.2f}, "
              f"Fleiss' kappa (verdicts) = {fleiss(Hv.values.tolist()):.2f}")
        hh = [{"pair": f"{a} vs {b}", "spearman": spearmanr(H[a], H[b]).statistic,
               "mean |diff|": (H[a] - H[b]).abs().mean(), "same verdict %": (Hv[a] == Hv[b]).mean() * 100}
              for a, b in [("author", "faculty A"), ("author", "faculty B"), ("faculty A", "faculty B")]]
        display(pd.DataFrame(hh).set_index("pair").rename_axis(index=None, columns="human pair").round(2))
    else:
        print("Human-to-human agreement appears once the author and both faculty have graded the shared papers.")

    n_gt = int(GA["grade"].notna().sum())
    if n_gt < 5:
        print(f"Model-vs-author results appear once at least 5 papers are graded ({n_gt} so far).")
    else:
        final = n_gt >= len(GT_SAMPLE)
        scope = f"the {n_gt} papers" if final else f"the {n_gt} papers graded so far"
        if not final:
            print(f"Interim results on {scope} ({n_gt} of {len(GT_SAMPLE)}): only papers the author has already "
                  "graded appear here; the final numbers come once all are graded.")
        id2paper = dict(zip(GT_SAMPLE["id"], GT_SAMPLE["paper"]))
        truth = GA.dropna(subset=["grade"]).set_index("id")
        study_runs = RUNS[RUNS["set"] == "study"]
        rows, per_paper = [], {}
        for _, r in study_runs.iterrows():
            sc = load_run(r)[0].set_index("paper")["deep"]
            # while grading is in progress the summaries carry GT ids, not names
            ms = pd.Series({i: sc.get(BLIND.get(id2paper[i], id2paper[i]), np.nan) for i in truth.index}).dropna()
            per_paper[r["model"]] = ms
            h = truth.loc[ms.index, "grade"]
            loo = pd.Series({i: ms[i] + (h.drop(i) - ms.drop(i)).mean() for i in ms.index})
            rows.append({"model": r["model"], "papers": len(ms),
                         "passed (60+)": int((ms >= PASS_LINE).sum()), "failed": int((ms < PASS_LINE).sum()),
                         "spearman": spearmanr(ms, h).statistic,
                         "same verdict % (raw)": (ms.map(band) == truth.loc[ms.index, "verdict"]).mean() * 100,
                         "mean |diff| (raw)": (ms - h).abs().mean(),
                         "same verdict % (calibrated)": (loo.map(band) == truth.loc[ms.index, "verdict"]).mean() * 100,
                         "mean |diff| (calibrated)": (loo - h).abs().mean()})
        # paper by paper: the author's grade against the spread of the models' deep scores
        P = pd.DataFrame(per_paper)
        order = truth.loc[P.index, "grade"].sort_values(ascending=False).index
        x = np.arange(len(order))
        fig, ax = plt.subplots(figsize=(max(7.5, 0.6 * len(order) + 2.5), 4.6), constrained_layout=True)
        ax.vlines(x, P.loc[order].min(axis=1), P.loc[order].max(axis=1), color=BLUE, alpha=0.18, linewidth=10)
        for j, i in enumerate(order):
            ax.scatter(np.full(P.shape[1], j), P.loc[i], s=26, color=BLUE, alpha=0.7, edgecolor=SURFACE,
                       linewidth=1, zorder=3, label=f"each model ({P.shape[1]})" if j == 0 else None)
        ax.scatter(x, P.loc[order].median(axis=1), marker="_", s=300, color=BLUE, linewidths=2.5, zorder=4,
                   label="model median")
        ax.scatter(x, truth.loc[order, "grade"], marker="D", s=70, color=INK, edgecolor=SURFACE, linewidth=2,
                   zorder=5, label="author's grade")
        # one pass line: a WARN still passes, so only the zone below PASS_LINE fails
        ax.axhspan(0, PASS_LINE, color=STATUS["FAIL"], alpha=0.06, zorder=0, linewidth=0)
        ax.axhline(PASS_LINE, color=INK2, linestyle="--", linewidth=1.2, zorder=1)
        ax.text(1.005, PASS_LINE, f"pass line ({PASS_LINE})", transform=ax.get_yaxis_transform(), va="center",
                fontsize=8.5, color=INK2)
        ax.text(1.005, PASS_LINE / 2, "fail", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5,
                color=MUTED)
        ax.set_xticks(x, order); ax.set_xlim(-0.6, len(order) - 0.4)
        ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20))   # headroom above 100 for the legend
        ax.set_ylabel("grade / deep-review score"); ax.grid(axis="x", visible=False)
        ax.set_xlabel(f"ground-truth papers, by the author's grade ({scope})")
        ax.set_title("The author's grade vs each model, paper by paper")
        ax.legend(ncol=3, frameon=False, loc="upper right")
        plt.show()

        VS = pd.DataFrame(rows).set_index("model").sort_values("spearman", ascending=False)
        # the author's own pass/fail counts on top, as the reference row
        author_pass = truth["verdict"].isin(["PASS", "WARN"])
        ref = pd.DataFrame([{"papers": len(truth), "passed (60+)": int(author_pass.sum()),
                             "failed": int((~author_pass).sum())}], index=["author (ground truth)"])
        show = pd.concat([ref, VS.round(2)])[VS.columns].astype(object)
        display(show.where(show.notna(), "").rename_axis(index=None, columns="model vs author"))
        human_rho = np.mean([x["spearman"] for x in hh[:2]]) if len(H) >= 3 else None
        for col, title, xlab in [("spearman", "Each model vs the author: rank correlation", f"Spearman on {scope}"),
                                 ("same verdict % (calibrated)", "Each model vs the author: same verdict after calibration",
                                  f"% of {scope} with the author's verdict")]:
            s = VS[col].sort_values()
            fig, ax = plt.subplots(figsize=(7.5, 0.4 * len(s) + 1.2), constrained_layout=True)
            ax.barh(s.index, s.values, color=BLUE, height=0.6)
            for y, v in enumerate(s.values):
                ax.text(v, y, f" {v:.2f}" if col == "spearman" else f" {v:.0f}%", va="center", fontsize=8.5, color=INK2)
            if col == "spearman" and human_rho is not None:
                ax.axvline(human_rho, color=INK, linestyle="--", linewidth=1.2)
                ax.text(human_rho, len(s) - 0.4, f" faculty vs author {human_rho:.2f}", fontsize=8.5, color=INK)
            ax.set_xlabel(xlab); ax.grid(axis="y", visible=False); ax.set_title(title)
            plt.show()

        # pass/fail: a paper passes at 60+ (PASS or WARN; the author's own verdict where recorded).
        # Raw agreement rewards a model that fails everything when most papers fail; Cohen's kappa
        # is the agreement beyond that base rate (0 = no better than chance, 1 = perfect).
        def kappa(a, b):
            a, b = np.asarray(a, bool), np.asarray(b, bool)
            po = (a == b).mean()
            pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
            return (po - pe) / (1 - pe) if pe < 1 else np.nan

        pf = []
        for m, ms in per_paper.items():
            ap, mp = author_pass.loc[ms.index].to_numpy(), (ms >= PASS_LINE).to_numpy()
            pf.append({"model": m, "agree": int((ap == mp).sum()), "too strict": int((ap & ~mp).sum()),
                       "too lenient": int((~ap & mp).sum()), "kappa": kappa(ap, mp)})
        pf = pd.DataFrame(pf).set_index("model").sort_values(["kappa", "agree"])
        fig, ax = plt.subplots(figsize=(8, 0.42 * len(pf) + 1.6), constrained_layout=True)
        left = np.zeros(len(pf))
        for lab, colr in zip(["agree", "too strict", "too lenient"], SERIES):
            ax.barh(pf.index, pf[lab], left=left, color=colr, label=lab, edgecolor=SURFACE, linewidth=2, height=0.6)
            for y, (x0, w) in enumerate(zip(left, pf[lab])):
                if w:
                    ax.text(x0 + w / 2, y, f"{w}", ha="center", va="center", fontsize=9, color="#ffffff", fontweight="bold")
            left += pf[lab].to_numpy()
        for y, k in enumerate(pf["kappa"]):
            ax.text(left[y] + 0.15, y, f"kappa {k:.2f}", va="center", fontsize=8.5, color=INK2)
        ax.set_xlim(0, left.max() + 2); ax.set_xlabel(f"papers ({scope}); pass = {PASS_LINE} or more (PASS or WARN)")
        ax.grid(axis="y", visible=False)
        ax.set_title("Pass/fail: does each model pass the papers the author passes?")
        ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, -0.42))
        plt.show()
        never = [m for m, ms in per_paper.items() if (ms < PASS_LINE).all()]
        always = [m for m, ms in per_paper.items() if (ms >= PASS_LINE).all()]
        if never or always:
            print(f"At the {PASS_LINE} line, " + "; ".join(
                ([f"{', '.join(never)} fail{'s' if len(never) == 1 else ''} every one of these papers"] if never else [])
                + ([f"{', '.join(always)} pass{'es' if len(always) == 1 else ''} every one"] if always else []))
                + f": {'its' if len(never) + len(always) == 1 else 'their'} agreement is only the base rate (kappa 0).")
""")

code(r"""
#@title Feedback usefulness: blinded reviewer reports (built as papers are graded) and results
LETTERS = list("ABCDEFGH")
USEFUL = ["useful", "partly useful", "not useful"]
TOP_N = 5                                    # criticisms shown per reviewer in each report
if GT_DIR is not None:
    rep_dir, key_f = GT_DIR / "reports", GT_DIR / "reports_key.csv"
    rep_dir.mkdir(exist_ok=True)
    rkey = pd.read_csv(key_f) if key_f.exists() else pd.DataFrame(columns=["id", "reviewer", "model"])
    id2paper = dict(zip(GT_SAMPLE["id"], GT_SAMPLE["paper"]))
    gt_graded = set()
    for name in ("grades_author.csv", "grades_faculty_A.csv", "grades_faculty_B.csv"):
        g = read_grades(name)
        gt_graded |= set(g.dropna(subset=["grade"])["id"])
    todo = sorted(i for i in gt_graded if i not in set(rkey["id"]))
    study_runs = RUNS[RUNS["set"] == "study"]
    for i in todo:
        name = BLIND.get(id2paper[i], id2paper[i])
        order = list(np.random.default_rng(int(i[2:]) * 101).permutation(len(study_runs)))
        lines = [f"# {i}: reviewer reports", "",
                 "Each reviewer is one AI model; the letters are shuffled for every paper. Read after grading,",
                 "then rate each reviewer in your grading sheet: useful / partly useful / not useful.", ""]
        for slot, j in enumerate(order):
            r = study_runs.iloc[j]
            L = LETTERS[slot]
            s, c = load_run(r)
            srow = s[s["paper"] == name]
            sc = srow.iloc[0] if len(srow) else None
            c = c[(c["paper"] == name) & c["verdict"].isin(["FAIL", "WARN"]) & c["bucket"].isin(["quality", "deep"])]
            c = c.sort_values("grade").head(TOP_N)
            lines += [f"## Reviewer {L}", ""]
            if sc is not None:
                lines += [f"Scores: compliance {sc['compliance']:.0f} · writing quality {sc['quality']:.0f} · "
                          f"deep review {sc['deep']:.0f} → **{band(sc['deep'])}**", ""]
            lines += [f"Main criticisms (its {len(c)} most severe):", ""]
            for _, x in c.iterrows():
                fix = str(x.get("suggested_fix", "") or "").strip()
                lines.append(f"- **{x['location']} · {x['check']}** ({x['verdict']}, {x['grade']:.0f}): "
                             f"{str(x['tool_feedback']).strip()}" + (f"  *Suggested fix:* {fix}" if fix else ""))
            lines.append("")
            rkey = pd.concat([rkey, pd.DataFrame([{"id": i, "reviewer": L, "model": r["model"]}])], ignore_index=True)
        (rep_dir / f"{i}_reviewer_reports.md").write_text("\n".join(lines), encoding="utf-8")
    if todo:
        rkey.to_csv(key_f, index=False)
        print(f"Wrote reviewer reports for {len(todo)} newly graded paper(s) in {rep_dir}.")

    # results: usefulness per model, from every grader's useful_A..H columns
    rows = []
    for name, who in (("grades_author.csv", "author"), ("grades_faculty_A.csv", "faculty A"), ("grades_faculty_B.csv", "faculty B")):
        f = GT_DIR / name
        if not f.exists():
            continue
        g = pd.read_csv(f, dtype=str).fillna("")
        for L in LETTERS:
            if f"useful_{L}" in g:
                for i, v in zip(g["id"], g[f"useful_{L}"].str.strip().str.lower()):
                    if v in USEFUL:
                        rows.append({"id": i, "reviewer": L, "rating": v, "grader": who})
    rated = pd.DataFrame(rows, columns=["id", "reviewer", "rating", "grader"])
    if len(rated):
        rated = rated.merge(rkey, on=["id", "reviewer"], how="left")
    n_needed = len(rkey)
    print(f"Usefulness ratings: {len(rated)} given for {n_needed} reviewer reports written so far.")
    if len(rated):
        tab = pd.crosstab(rated["model"], rated["rating"]).reindex(columns=USEFUL, fill_value=0)
        share = tab.div(tab.sum(axis=1), axis=0).mul(100).sort_values("useful")
        colors = {"useful": "#0ca30c", "partly useful": "#fab219", "not useful": "#d03b3b"}
        fig, ax = plt.subplots(figsize=(8, 0.42 * len(share) + 1.6), constrained_layout=True)
        left = np.zeros(len(share))
        for lab in USEFUL:
            ax.barh(share.index, share[lab], left=left, color=colors[lab], label=lab, edgecolor=SURFACE, height=0.6)
            for y, (x0, w) in enumerate(zip(left, share[lab])):
                if w >= 7:
                    ax.text(x0 + w / 2, y, f"{w:.0f}%", ha="center", va="center", fontsize=8.5,
                            color="#ffffff" if lab != "partly useful" else INK)
            left += share[lab].to_numpy()
        ax.set_xlim(0, 100); ax.set_xlabel("% of the papers rated"); ax.grid(axis="y", visible=False)
        ax.set_title("How useful was each model's feedback? (graders' ratings, models hidden)")
        ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, -0.42))
        plt.show()
""")

code(r"""
#@title Did each model catch the grader's main concern?
# main_concerns.csv: one row per graded paper with the grader's main concern and the rubric checks
# that cover it. A model "caught" it if it FAILed any of those checks on that paper, "raised" it if it
# only WARNed, and "missed" it if it passed them all.
MC = GT_DIR / "main_concerns.csv" if GT_DIR is not None else None
if MC is None or not MC.exists():
    print("No main_concerns.csv yet.")
else:
    mc = pd.read_csv(MC).fillna("")
    id2paper = dict(zip(GT_SAMPLE["id"], GT_SAMPLE["paper"]))
    out = []
    for _, r in RUNS[RUNS["set"] == "study"].iterrows():
        c = load_run(r)[1]
        for _, m in mc.iterrows():
            name = BLIND.get(id2paper.get(m["id"], ""), id2paper.get(m["id"], ""))
            checks = [x.strip() for x in m["related_checks"].split(";") if x.strip()]
            # judgment checks only: handbook checks share some names (e.g. Construct Validity) but
            # only test whether a section exists
            v = c[(c["paper"] == name) & c["check"].isin(checks) & c["bucket"].isin(["deep", "quality"])]["verdict"]
            res = "caught" if (v == "FAIL").any() else "raised" if (v == "WARN").any() else "missed"
            out.append({"model": r["model"], "id": m["id"], "result": res})
    out = pd.DataFrame(out)
    print(f"Main concerns recorded for {mc['id'].nunique()} paper(s).")
    tab = pd.crosstab(out["model"], out["result"]).reindex(columns=["caught", "raised", "missed"], fill_value=0)
    share = tab.div(tab.sum(axis=1), axis=0).mul(100)
    share = share.sort_values(["caught", "raised"])
    colors = {"caught": "#0ca30c", "raised": "#fab219", "missed": "#d03b3b"}
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(share) + 1.6), constrained_layout=True)
    left = np.zeros(len(share))
    for lab in ["caught", "raised", "missed"]:
        ax.barh(share.index, share[lab], left=left, color=colors[lab], label=lab, edgecolor=SURFACE, height=0.6)
        for y, (x0, w) in enumerate(zip(left, share[lab])):
            if w >= 7:
                ax.text(x0 + w / 2, y, f"{w:.0f}%", ha="center", va="center", fontsize=8.5,
                        color="#ffffff" if lab != "raised" else INK)
        left += share[lab].to_numpy()
    ax.set_xlim(0, 100); ax.set_xlabel(f"% of {len(mc)} concerns on {mc['id'].nunique()} graded paper(s)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Did each model catch the grader's main concern? (FAIL = caught, WARN = raised)")
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, -0.42))
    plt.show()
""")

code(r"""
#@title Agreement at the extremes: the author's grades by the models' consensus fifth
# The sample was drawn 4 papers per fifth of the models' consensus rank over all study papers, using
# the seven models that had finished then (Haiku came later). If the models agree with the author
# only coarsely, the author's grades should still fall from the models' top fifth to their bottom.
if GT_DIR is None or GT_DONE < len(GT_SAMPLE):
    print("Appears once every ground-truth paper is graded.")
else:
    ga = read_grades("grades_author.csv").dropna(subset=["grade"]).set_index("id")
    runs7 = RUNS[(RUNS["set"] == "study") & ~RUNS["model"].str.contains("haiku", case=False)]
    A_all = pd.DataFrame({r["model"]: load_run(r)[0].set_index("paper")["deep"] for _, r in runs7.iterrows()})
    cons = A_all.rank(ascending=False).mean(axis=1).rank()          # 1 = the models' best paper
    id2paper = dict(zip(GT_SAMPLE["id"], GT_SAMPLE["paper"]))
    seg = pd.DataFrame({"grade": ga["grade"],
                        "fifth": [int(np.ceil(cons[id2paper[i]] / len(cons) * 5)) for i in ga.index]})
    seg["pass"] = ga["verdict"].isin(["PASS", "WARN"])
    labels = {1: "top fifth", 2: "2nd", 3: "3rd", 4: "4th", 5: "bottom fifth"}
    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    for f, g in seg.groupby("fifth"):
        jitter = np.linspace(-0.12, 0.12, len(g))
        ax.scatter(f + jitter, g["grade"], s=46, color=BLUE, edgecolor=SURFACE, linewidth=1, zorder=3)
        ax.scatter([f], [g["grade"].mean()], marker="_", s=500, color=INK, linewidths=2.5, zorder=4)
        ax.text(f, 108, f"{int(g['pass'].sum())}/{len(g)} pass", ha="center", fontsize=8.5, color=INK2)
    ax.axhspan(0, PASS_LINE, color=STATUS["FAIL"], alpha=0.06, zorder=0, linewidth=0)
    ax.axhline(PASS_LINE, color=INK2, linestyle="--", linewidth=1.2, zorder=1)
    ax.set_xticks(list(labels), list(labels.values())); ax.set_ylim(0, 115); ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("the models' consensus rank over all study papers"); ax.set_ylabel("author's grade")
    ax.grid(axis="x", visible=False)
    ax.set_title("The author's grades by the models' consensus fifth (bar = mean)")
    plt.show()
    top, rest = seg.loc[seg["fifth"] == 1, "grade"], seg.loc[seg["fifth"] != 1, "grade"]
    rng = np.random.default_rng(7)
    obs = top.mean() - rest.mean()
    null = [(lambda p: p[:len(top)].mean() - p[len(top):].mean())(rng.permutation(seg["grade"].to_numpy()))
            for _ in range(20000)]
    print(f"Top fifth: the author passes {int(seg.loc[seg['fifth'] == 1, 'pass'].sum())} of {len(top)}, "
          f"mean grade {top.mean():.1f} vs {rest.mean():.1f} for the other {len(rest)} papers "
          f"(permutation p = {np.mean(np.array(null) >= obs):.3f}, one-sided). Below the top fifth the "
          f"author's grades do not fall with the models' rank: Spearman(fifth, grade) over fifths 2-5 = "
          f"{spearmanr(seg.loc[seg['fifth'] > 1, 'fifth'], seg.loc[seg['fifth'] > 1, 'grade']).statistic:.2f}.")
""")

code(r"""
#@title Follow-up: LLM agents grading the whole dissertation in one read
# Two follow-up runs on the same 20 papers, outside the pipeline. Each paper's full text went to a
# separate Claude subagent with no rubric checks and no model scores:
#   run 1, "blind holistic": grade the dissertation as a committee member would;
#   run 2, "skill": the dissertation-review skill's committee-reviewer brief (skills/dissertation-review).
# Files: results/followup/holistic_blind_agent_grades.csv and skill_validation_grades.csv (id, grade, verdict).
FU = GT_DIR.parent / "followup" if GT_DIR is not None else None
runs_fu = {}
if FU is not None:
    for f, lab in (("holistic_blind_agent_grades.csv", "agent run 1 (blind holistic)"),
                   ("skill_validation_grades.csv", "agent run 2 (skill)")):
        if (FU / f).exists():
            runs_fu[lab] = pd.read_csv(FU / f).set_index("id")["grade"].astype(float)
if not runs_fu or GT_DONE < len(GT_SAMPLE):
    print("No follow-up agent grades found (results/followup/), or ground-truth grading is unfinished; skipping.")
else:
    ga = read_grades("grades_author.csv").dropna(subset=["grade"]).set_index("id")
    id2paper = dict(zip(GT_SAMPLE["id"], GT_SAMPLE["paper"]))
    pipe = pd.DataFrame({r["model"]: load_run(r)[0].set_index("paper")["deep"]
                         for _, r in RUNS[RUNS["set"] == "study"].iterrows()})
    cons = pd.Series({i: pipe.loc[id2paper[i]].mean() for i in ga.index if id2paper[i] in pipe.index})
    ids = [i for i in ga.index if i in cons.index and all(i in s.index for s in runs_fu.values())]
    Y, C = ga.loc[ids, "grade"], cons[ids]
    graders = {**{k: v[ids] for k, v in runs_fu.items()}, "pipeline (mean of the models' deep scores)": C}
    order = Y.sort_values(ascending=False).index
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(max(7.5, 0.6 * len(order) + 2.5), 4.6), constrained_layout=True)
    # the two agent runs sit either side of the paper's position so neither hides the other
    marks = {"agent run 1 (blind holistic)": ("o", SERIES[0], -0.15), "agent run 2 (skill)": ("s", SERIES[1], 0.15),
             "pipeline (mean of the models' deep scores)": ("_", SERIES[2], 0)}
    for lab, s in graders.items():
        mk, col, dx = marks[lab]
        ax.scatter(x + dx, s[order], marker=mk, s=300 if mk == "_" else 34, color=col, linewidths=2.5 if mk == "_" else 1,
                   edgecolor=SURFACE if mk != "_" else None, zorder=3, label=lab)
    ax.scatter(x, Y[order], marker="D", s=70, color=INK, edgecolor=SURFACE, linewidth=2, zorder=5, label="author's grade")
    ax.axhspan(0, PASS_LINE, color=STATUS["FAIL"], alpha=0.06, zorder=0, linewidth=0)
    ax.axhline(PASS_LINE, color=INK2, linestyle="--", linewidth=1.2, zorder=1)
    ax.set_xticks(x, order); ax.set_xlim(-0.6, len(order) - 0.4); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("grade"); ax.set_xlabel("ground-truth papers, by the author's grade"); ax.grid(axis="x", visible=False)
    ax.set_title("Whole-dissertation agent grades vs the author and the pipeline")
    ax.legend(ncol=2, frameon=False, loc="upper right", fontsize=8.5)
    plt.show()
    rows = []
    for lab, s in graders.items():
        rows.append({"grader": lab, "Spearman vs author": spearmanr(s, Y).statistic,
                     "Spearman vs pipeline": spearmanr(s, C).statistic if lab in runs_fu else np.nan,
                     "lowest": s.min(), "highest": s.max(), f"passed ({PASS_LINE}+)": f"{int((s >= PASS_LINE).sum())}/{len(s)}"})
    rows.append({"grader": "author", "Spearman vs author": np.nan, "Spearman vs pipeline": spearmanr(Y, C).statistic,
                 "lowest": Y.min(), "highest": Y.max(), f"passed ({PASS_LINE}+)": f"{int((Y >= PASS_LINE).sum())}/{len(Y)}"})
    t = pd.DataFrame(rows).set_index("grader").round(2).astype(object)
    display(t.where(t.notna(), "").rename_axis(index=None, columns="whole-dissertation agents"))
    if len(runs_fu) == 2:
        a, b = (v[ids] for v in runs_fu.values())
        print(f"Run 1 vs run 2 on the same {len(ids)} papers: Spearman {spearmanr(a, b).statistic:.2f}, "
              f"ICC(2,1) {icc_2_1(np.c_[a, b]):.2f}, mean |difference| {(a - b).abs().mean():.1f} points, "
              f"same pass/fail on {int(((a >= PASS_LINE) == (b >= PASS_LINE)).sum())} of {len(ids)}. "
              "Reliable between runs, and agreeing with the pipeline, but not with the author.")
""")

md(r"""
## 2 · The models: what ran, on how many papers, at what cost

Every model graded the same papers with the same prompts and rubric (vendor-default reasoning
effort). Cost is computed from the recorded token usage at list prices; time is wall-clock per
paper, so it includes rate-limit waits. Each paper takes about 52 calls to the model, and the
run-health columns count **calls**, not papers: *retried calls* hit a rate limit or a temporary
error and succeeded on retry; *refused calls* are calls the model declined to answer (each
refused section is retried up to 4 times, so one refused section can count 4 times);
*papers with refusals* and *incomplete papers* (at least one review section lost) count papers.
""")

code(r"""
def load_acct(run):
    a = pd.ExcelFile(run["workbook"]).parse("Run accounting")
    a = a[a["paper"] != "TOTAL"].copy()
    a[["paper", "variant"]] = [fix_name(p, v) for p, v in zip(a["paper"], a["variant"].fillna(""))]
    return blind(a[a["variant"] == run["variant"]].copy())


best = RUNS.sort_values("papers").drop_duplicates(["model", "set"], keep="last")
ACCT = {(r["model"], r["set"]): load_acct(r) for _, r in best.iterrows()}
VENDOR = {"gemini": "Google", "claude": "Anthropic", "gpt": "OpenAI", "deepseek": "DeepSeek",
          "kimi": "Moonshot", "grok": "xAI", "qwen": "Alibaba", "glm": "Zhipu"}
OPS = []
for m in sorted({m for m, _ in ACCT}):
    st, go = ACCT.get((m, "study")), ACCT.get((m, "golden"))
    a = st if st is not None else go
    OPS.append({"model": m, "vendor": next((v for k, v in VENDOR.items() if m.startswith(k)), "?"),
                "study papers": 0 if st is None else len(st), "golden papers": 0 if go is None else len(go),
                "study $": 0 if st is None else st["cost USD"].sum(), "golden $": 0 if go is None else go["cost USD"].sum(),
                "$ / paper": a["cost USD"].mean(), "min / paper": a["seconds"].mean() / 60,
                # counts below are API calls (about 52 per paper), not papers, except where named
                "retried calls": int(a["retries"].sum()),
                "refused calls": int(a["refusals"].sum()),
                "papers with refusals": int((a["refusals"] > 0).sum()),
                "cut-off replies": int(a["truncated"].sum()),
                "failed calls": int(a["errors"].sum()),
                "incomplete papers": int((a["complete"] != "yes").sum())})
OPS = pd.DataFrame(OPS).set_index("model").sort_values("$ / paper")
total = OPS[["study papers", "golden papers", "study $", "golden $", "retried calls", "refused calls",
             "papers with refusals", "cut-off replies", "failed calls", "incomplete papers"]].sum()
table = pd.concat([OPS, total.to_frame("TOTAL").T]).round(2)
COUNTS = ["study papers", "golden papers", "retried calls", "refused calls", "papers with refusals",
          "cut-off replies", "failed calls", "incomplete papers"]
table[COUNTS] = table[COUNTS].astype(int)
table = table.astype(object).where(table.notna(), "")       # blank, not NaN, where a total makes no sense
display(table.rename_axis(index=None, columns="model"))
print(f"Total spend: ${total['study $'] + total['golden $']:,.2f} "
      f"(study ${total['study $']:,.2f}, golden ${total['golden $']:,.2f}). Per-paper cost and time come from "
      "the study run, or the golden run for models without one.")

for col, title, fmt in [("$ / paper", "Cost per dissertation (USD)", "{:.2f}"),
                        ("min / paper", "Time per dissertation (minutes, wall clock)", "{:.0f}")]:
    s = OPS[col].sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 0.4 * len(s) + 1.1), constrained_layout=True)
    ax.barh(s.index, s.values, color=BLUE, height=0.6)
    for y, v in enumerate(s.values):
        ax.text(v, y, " " + fmt.format(v), va="center", fontsize=8.5, color=INK2)
    ax.set_xlabel(col); ax.grid(axis="y", visible=False)
    ax.set_title(title)
    plt.show()
""")

md(r"""
## 3 · Pass rates: would each model pass these dissertations?

Each dissertation gets **three scores** from every model, each 0–100 and banded the same way:
**FAIL** below 60, **WARN** 60–69, **PASS** 70+. A WARN still **passes** (with revisions); only a
FAIL fails, so "pass rate" in this notebook means the share at 60 or above. The charts below show, for each score, the share
of the same papers each model puts in each band, with models sorted **from most lenient (top) to
harshest (bottom)** by their average on that score. If the models were interchangeable graders,
the bars would look alike.
""")

code(r"""
#@title Prepare the per-model scores
same_set = RUNS[RUNS["set"] == SET].sort_values("papers").drop_duplicates("model", keep="last")
SUMM = {r["model"]: load_run(r)[0].set_index("paper") for _, r in same_set.iterrows()}


def lenient_first(b):
    # models from the highest average on score b (most lenient) to the lowest (harshest)
    return sorted(SUMM, key=lambda m: SUMM[m][b].mean(), reverse=True)


def verdict_chart(b, title):
    models_b = lenient_first(b)
    t = pd.DataFrame({m: SUMM[m][b].dropna().map(band).value_counts() for m in models_b}).T.fillna(0)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(models_b) + 1.6), constrained_layout=True)
    stacked_share(ax, t, title, unit="papers")
    plt.show()
""")

md(r"""
### Handbook compliance score

Does the dissertation contain what the **university handbook requires**, section by section?
About 130 checks per paper, one per handbook requirement, for example:

- *Ch1 · State Research Questions*: are the research questions stated explicitly?
- *Ch1 · Theoretical/Conceptual Framework*: is the framework identified, with its origin and propositions?
- *Ch2 · Search Terms in Italics*: are the key search terms and their combinations listed, in italics?
- *Ch3 · Define Target Population*: for a survey, is the target population defined?
- *Ch5 · Do Not Exceed Data*: do the interpretations stay within what the findings support?
""")

code(r"""
#@title Handbook compliance: verdict per model
verdict_chart("compliance", "Handbook compliance: verdict per model")
""")

md(r"""
### Writing quality score

Is each chapter **written** at a doctoral standard? Eight checks per chapter, the same for every
chapter:

- *Grammar*, *Clarity*, *Paragraph Structure*: sentence- and paragraph-level writing
- *Missing Citations*: claims that need a source and have none
- *Contradictions*: statements that conflict with each other
- *Style / Formatting*: APA 7 conventions
- *Terminological Precision*: consistent, precise use of terms
- *Dissertation Quality*: does the chapter read as doctoral rather than undergraduate work?
""")

code(r"""
#@title Writing quality: verdict per model
verdict_chart("quality", "Writing quality: verdict per model")
""")

md(r"""
### Deep review score

Would the work **survive a committee**? Two layers of judgment on the substance, not the prose:

- **Per chapter**, a committee-chair review: *Originality & Contribution*, *Methodological
  Soundness*, *Command of Literature*, *Intellectual Rigor*, *Scholarly Writing*, *Technical
  Sophistication*.
- **Whole document**, a defense-readiness and research-rigor review: *Research Gap*, *Coherence
  (golden thread from problem to contribution)*, *Claims Supported by Evidence*, *Rival
  Explanations*, *Sample Adequacy*, *Internal Validity*, *Generalizability*, *Research Questions
  Answered*, among others.
""")

code(r"""
#@title Deep review: verdict per model, and the spread of deep scores
verdict_chart("deep", "Deep review: verdict per model")

deep_pass = {m: (SUMM[m]["deep"] >= PASS_LINE).mean() * 100 for m in SUMM}
deep_band = {m: (SUMM[m]["deep"] >= 70).mean() * 100 for m in SUMM}
print(f"Deep review: the pass rate ({PASS_LINE}+, PASS or WARN) ranges from {min(deep_pass.values()):.0f}% to "
      f"{max(deep_pass.values()):.0f}% across {len(SUMM)} models on the same {len(next(iter(SUMM.values())))} papers "
      f"(the PASS band alone, 70+: {min(deep_band.values()):.0f}% to {max(deep_band.values()):.0f}%).")

order = lenient_first("deep")[::-1]                  # boxplot draws bottom-up: harshest at the bottom
M = pd.DataFrame({m: SUMM[m]["deep"] for m in order}).dropna()
fig, ax = plt.subplots(figsize=(8, 0.45 * len(order) + 1.3), constrained_layout=True)
ax.boxplot([M[m] for m in order], vert=False, widths=0.55, patch_artist=True,
           boxprops=dict(facecolor="#d6e4f7", edgecolor=BLUE), medianprops=dict(color=INK, linewidth=1.5),
           whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED), flierprops=dict(markeredgecolor=MUTED, markersize=3))
ax.set_yticks(range(1, len(order) + 1), order)
for x in (60, 70):
    ax.axvline(x, color=GRID, linewidth=1.2, zorder=0)
ax.set_xlabel("deep score (WARN from 60, PASS from 70)"); ax.grid(axis="y", visible=False)
ax.set_title("Deep-score distribution per model")
plt.show()
""")

md(r"""
## 10 · Different scores, same ranking

Section 4 showed the models disagree on the **score**: one model's 40 is another's 70. But they
largely agree on the **order**: the best paper is usually every model's best paper, and the weakest
is usually everyone's weakest. If so, LLM graders work as *rankers* even where their absolute scale
(and so the PASS / FAIL cut at 70) is not portable between models.

- **Top and bottom 10**: the papers the models rank best and worst overall, with each model's own rank.
- **Kendall's W** (0–1): how much all models agree on the order of every paper. Around 0.7 or
  higher is strong agreement; around 0.3 or lower is weak.
- **Leniency**: each model's average minus the all-model average, its shift in scale.
- **Rank vs band agreement**: for each pair of models, the correlation of their scores next to how
  often they give the same verdict. High correlation with low verdict agreement = same order,
  different scale.
""")

code(r"""
SCORE = "deep"   # or "compliance" / "quality"
same_set = RUNS[RUNS["set"] == SET].sort_values("papers").drop_duplicates("model", keep="last")
if len(same_set) < 3:
    print(f"Needs at least 3 models with a {SET} run; found {len(same_set)}.")
else:
    per = {r["model"]: load_run(r)[0].set_index("paper") for _, r in same_set.iterrows()}
    M = pd.DataFrame({m: s[SCORE] for m, s in per.items()}).dropna()
    R = M.rank(ascending=False)                       # 1 = that model's best paper
    n, k = M.shape
    W = 12 * ((R.sum(axis=1) - R.sum(axis=1).mean()) ** 2).sum() / (k ** 2 * (n ** 3 - n))

    pairs = []
    cols = list(M.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            pairs.append({"models": f"{a} vs {b}",
                          "spearman": spearmanr(M[a], M[b]).statistic,
                          "same band %": (M[a].map(band) == M[b].map(band)).mean() * 100,
                          "mean |diff|": (M[a] - M[b]).abs().mean()})
    pairs = pd.DataFrame(pairs)

    consensus = R.mean(axis=1).sort_values()
    print(f"{SCORE} score, {n} papers scored by all {k} models")
    print(f"  Kendall's W = {W:.2f}  (agreement on the ORDER of papers)")
    print(f"  pairwise Spearman: median {pairs['spearman'].median():.2f}  "
          f"(range {pairs['spearman'].min():.2f} to {pairs['spearman'].max():.2f})")
    print(f"  same verdict band: median {pairs['same band %'].median():.0f}% of papers  "
          f"(agreement on the LEVEL)")
    # With many papers, "same #1" is too strict; ask whether the models agree on the top and
    # bottom groups. Chance overlap for a group of g out of n is g*g/n papers.
    g = max(1, min(10, n // 5))
    top_set, bottom_set = set(consensus.index[:g]), set(consensus.index[-g:])
    overlap = pd.DataFrame({
        f"in consensus top {g}": [len(top_set & set(R[m].nsmallest(g).index)) for m in cols],
        f"in consensus bottom {g}": [len(bottom_set & set(R[m].nlargest(g).index)) for m in cols]},
        index=cols)
    print(f"  each model's own top {g} / bottom {g} that are also in the consensus top / bottom "
          f"(chance ~ {g * g / n:.1f}):")
    display(overlap)

    # The best and worst papers: each model's own rank, written in each cell.
    def rank_grid(papers, title):
        sub = R.loc[papers, cols]
        fig, ax = plt.subplots(figsize=(0.95 * k + 4.2, 0.36 * len(papers) + 1.6), constrained_layout=True)
        ax.imshow(sub.to_numpy(), aspect="auto", cmap="Blues_r", vmin=1, vmax=n)
        ax.set_xticks(range(k), cols, rotation=30, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(papers)), [p[:30] for p in papers], fontsize=8.5)
        for i in range(len(papers)):
            for j in range(k):
                v = sub.iloc[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.5,
                        color="#ffffff" if v <= n / 2 else INK)
        ax.grid(False); ax.set_title(title)
        plt.show()

    rank_grid(list(consensus.index[:10]),
              f"Top 10 papers: each model's rank of them (1 = that model's best of {n})")
    rank_grid(list(consensus.index[-10:]),
              f"Bottom 10 papers: each model's rank of them ({n} = that model's worst)")

    offset = (M.mean() - M.values.mean()).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * k + 1.3), constrained_layout=True)
    ax.barh(offset.index, offset.values, color=BLUE, height=0.6)
    ax.axvline(0, color=MUTED, linewidth=1)
    pad = (offset.abs().max() or 1) * 0.04
    for y, v in enumerate(offset.values):
        ax.text(v + (pad if v >= 0 else -pad), y, f"{v:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5, color=INK2)
    lim = offset.abs().max() * 1.3 or 1
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(f"mean {SCORE} score minus the all-model mean (points)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Leniency: how far each model's scale is shifted")
    plt.show()

    order = consensus.index
    fig, ax = plt.subplots(figsize=(8, 7 if n > 30 else 0.32 * n + 1.8), constrained_layout=True)
    img = ax.imshow(R.loc[order].to_numpy(), aspect="auto", cmap="Blues_r", vmin=1, vmax=n,
                    interpolation="nearest")
    ax.set_xticks(range(k), cols, rotation=30, ha="right", fontsize=8.5)
    if n <= 30:
        ax.set_yticks(range(n), [p[:28] for p in order], fontsize=8)
        for i in range(n):
            for j in range(k):
                ax.text(j, i, f"{R.loc[order[i]].iloc[j]:.0f}", ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if R.loc[order[i]].iloc[j] <= n / 2 else INK)
    else:
        ax.set_yticks([]); ax.set_ylabel(f"{n} papers in consensus order (best at top)")
    ax.grid(False)
    ax.set_title("Rank of each paper under each model (1 = best): a smooth top-to-bottom\n"
                 "gradient means the models agree on the order")
    fig.colorbar(img, ax=ax, shrink=0.6, label="rank")
    plt.show()

    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax.scatter(pairs["same band %"], pairs["spearman"], s=30, color=BLUE)
    ax.set_xlabel("same verdict band (% of papers)"); ax.set_ylabel("Spearman on scores")
    ax.set_xlim(0, 100); ax.set_ylim(-1, 1)
    ax.set_title("Each dot = a pair of models: order agreement vs level agreement")
    plt.show()
    display(pairs.round(2).sort_values("spearman", ascending=False).reset_index(drop=True))
""")

md(r"""
## 4 · Do the models agree on *what* is wrong?

Scores and rankings aside, do the models flag the **same subsections** as problems? Each
subsection of each paper (a handbook section, a chapter's writing dimension, a deep-review
dimension) is one item; a model either FAILs it or not.

- **Fleiss' κ** across all models: agreement on failing each item beyond chance (κ 0.2–0.4
  fair, 0.4–0.6 moderate, 0.6+ substantial). Also per score type and per pair of models.
- **Weak spots within a paper**: for each paper, do two models rank its subsections the same way
  (Spearman over the subsection grades)? High values mean they agree on *where* a paper is weak
  even when they disagree on how bad it is.
- **Consensus problems**: subsections nearly every model fails, and **disputed** ones where the
  models split.
""")

code(r"""
def item_key(loc, check):
    m = re.match(r"Chapter (\d+)", str(loc))
    return f"{'Ch' + m.group(1) if m else loc} · {check}"


long = []
for _, r in same_set.iterrows():
    c = load_run(r)[1]
    c = c[c["verdict"] != "N/A"]
    long.append(pd.DataFrame({"model": r["model"], "paper": c["paper"].values, "bucket": c["bucket"].values,
                              "item": [item_key(l, k) for l, k in zip(c["location"], c["check"])],
                              "fail": (c["verdict"] == "FAIL").values, "grade": c["grade"].values}))
long = pd.concat(long, ignore_index=True).drop_duplicates(["model", "paper", "item"])
k = long["model"].nunique()
FAILS = long.pivot_table(index=["paper", "item"], columns="model", values="fail", aggfunc="first").dropna()
BUCK = long.drop_duplicates(["paper", "item"]).set_index(["paper", "item"])["bucket"]


def fleiss_binary(X):
    n = X.shape[1]
    ones = X.sum(axis=1)
    P = ((ones ** 2 + (n - ones) ** 2) - n) / (n * (n - 1))
    p1 = ones.sum() / (len(X) * n)
    pe = p1 ** 2 + (1 - p1) ** 2
    return (P.mean() - pe) / (1 - pe)


def cohen(a, b):
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


X = FAILS.astype(int)
kap = [{"items": "all", "n items": len(X), "Fleiss kappa": fleiss_binary(X.to_numpy()),
        "items failed by all models %": (X.sum(axis=1) == k).mean() * 100,
        "items failed by none %": (X.sum(axis=1) == 0).mean() * 100}]
for b in BUCKETS:
    xb = X[BUCK.reindex(X.index) == b]
    if len(xb):
        kap.append({"items": b, "n items": len(xb), "Fleiss kappa": fleiss_binary(xb.to_numpy()),
                    "items failed by all models %": (xb.sum(axis=1) == k).mean() * 100,
                    "items failed by none %": (xb.sum(axis=1) == 0).mean() * 100})
print(f"Agreement on FAILing the same subsection, {k} models, {X.index.get_level_values(0).nunique()} papers:")
display(pd.DataFrame(kap).round(2))

cols = list(X.columns)
K = pd.DataFrame(np.nan, index=cols, columns=cols)
for i, a in enumerate(cols):
    for b in cols:
        K.loc[a, b] = 1.0 if a == b else cohen(X[a], X[b])
fig, ax = plt.subplots(figsize=(0.75 * k + 3, 0.65 * k + 1.5), constrained_layout=True)
img = ax.imshow(K.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(k), cols, rotation=35, ha="right", fontsize=8.5); ax.set_yticks(range(k), cols, fontsize=8.5)
for i in range(k):
    for j in range(k):
        v = K.iloc[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="#ffffff" if v > 0.55 else INK)
ax.grid(False); ax.set_title("Cohen's kappa on FAILing\nthe same subsections")
fig.colorbar(img, ax=ax, shrink=0.7)
plt.show()
""")

code(r"""
# Weak spots within a paper: rank agreement of subsection grades, per pair of models.
G = long.pivot_table(index=["paper", "item"], columns="model", values="grade", aggfunc="first")
within = []
for i, a in enumerate(cols):
    for b in cols[i + 1:]:
        rhos = []
        for p, g in G[[a, b]].dropna().groupby(level=0):
            if len(g) >= 10 and g[a].nunique() > 1 and g[b].nunique() > 1:
                rhos.append(spearmanr(g[a], g[b]).statistic)
        # compare: agreement on the paper-level deep score
        sa, sb = SUMM[a]["deep"], SUMM[b]["deep"]
        common = sa.index.intersection(sb.index)
        within.append({"models": f"{a} vs {b}", "within-paper spearman (median)": np.median(rhos),
                       "same verdict band on the paper %": (sa[common].map(band) == sb[common].map(band)).mean() * 100})
within = pd.DataFrame(within)
print(f"Within a paper, do two models agree on which subsections are weakest? "
      f"median Spearman {within['within-paper spearman (median)'].median():.2f} across {len(within)} model pairs "
      f"(vs same verdict band on the whole paper: median {within['same verdict band on the paper %'].median():.0f}%).")
display(within.sort_values("within-paper spearman (median)", ascending=False).round(2).reset_index(drop=True))

# Consensus and disputed subsections, aggregated over papers.
share = X.mean(axis=1)
by_item = pd.DataFrame({"share": share}).reset_index()
by_item["generic item"] = by_item["item"]
agg = by_item.groupby("generic item").agg(
    papers=("share", "size"),
    **{"papers nearly all models FAIL %": ("share", lambda s: (s >= (k - 1) / k).mean() * 100)},
    **{"papers where models split %": ("share", lambda s: ((s > 0.25) & (s < 0.75)).mean() * 100)},
    **{"mean share of models failing %": ("share", lambda s: s.mean() * 100)})
agg = agg[agg["papers"] >= 20]
print(f"\nConsensus problems: subsections that at least {k - 1} of {k} models FAIL, by % of papers")
display(agg.sort_values("papers nearly all models FAIL %", ascending=False).head(15).round(0))
print("Disputed subsections: where the models split (25-75% of them FAIL), by % of papers")
display(agg.sort_values("papers where models split %", ascending=False).head(15).round(0))
""")

md(r"""
## 5 · What do failing papers look like? Citations, length and the scores

Physical features of each dissertation, measured with disscheck's own PDF loader (so they match
the text the models read): **in-text citations** (APA author-year and numbered patterns, chapters
1–5), **citation density** (per 1,000 words), **reference-list entries** (approximate), words,
pages, figures and tables, plus year and design from ProQuest. Each paper's score here is the
**mean over the selected models**, and its band (PASS / WARN / FAIL) is the band of that mean.
Local runs only: the features file is built from the PDFs (`corpus/paper_features.csv`).
""")

code(r"""
#@title Join the physical features to the scores
if FEAT is None:
    print("No paper_features.csv found; skipping (it is built locally from the PDFs).")
else:
    feat = blind(pd.read_csv(FEAT))
    feat = feat[feat["set"] == SET].set_index("paper")
    if META is not None:
        m = blind(pd.read_csv(META).dropna(subset=["paper"])).set_index("paper")
        feat = feat.join(m[["year", "design", "committee size"]], how="left")
        feat["year"] = feat["year"].fillna(feat["year (front matter)"])
    cons = pd.DataFrame({b: pd.concat([s[b] for s in SUMM.values()], axis=1).mean(axis=1) for b in BUCKETS})
    cons["models passing (deep)"] = pd.concat([(s["deep"] >= PASS_LINE) for s in SUMM.values()], axis=1).sum(axis=1)
    F = feat.join(cons, how="inner")
    F["band"] = F["deep"].map(band)
    NUM = ["in-text citations", "citations per 1k words", "reference entries (approx)", "words (Ch1-5)",
           "pages (Ch1-5)", "figures", "tables", "year"]
    NUM = [c for c in NUM if c in F]
    print(f"{len(F)} {SET} papers with features and scores from {len(SUMM)} models")
""")

code(r"""
if FEAT is not None:
    # Which physical features go with higher scores?
    corr = pd.DataFrame({b: {c: spearmanr(F[c], F[b], nan_policy="omit").statistic for c in NUM} for b in BUCKETS})
    corr["papers"] = [F[c].notna().sum() for c in NUM]
    print("Spearman correlation of each feature with each score (mean over models):")
    display(corr.round(2))

    # Does each model reward citations to the same degree?
    per_model = pd.DataFrame({m: {c: spearmanr(F[c], s["deep"].reindex(F.index), nan_policy="omit").statistic
                                  for c in ["in-text citations", "citations per 1k words", "reference entries (approx)",
                                            "words (Ch1-5)"] if c in F}
                              for m, s in SUMM.items()}).T
    print("Per model: Spearman of the deep score with citations and length")
    display(per_model.round(2))

    for col in ["in-text citations", "citations per 1k words"]:
        fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
        for bnd in ["FAIL", "WARN", "PASS"]:
            g = F[F["band"] == bnd]
            ax.scatter(g[col], g["deep"], s=28, color=STATUS[bnd], label=f"{bnd} ({len(g)})", alpha=0.85,
                       edgecolor=SURFACE, linewidth=0.8)
        rho = spearmanr(F[col], F["deep"], nan_policy="omit").statistic
        ax.set_xlabel(col); ax.set_ylabel("deep score (mean over models)")
        ax.set_title(f"{col.capitalize()} vs deep score (Spearman {rho:.2f})")
        ax.legend(frameon=False, loc="lower right")
        plt.show()

    # What FAIL / WARN / PASS papers have in common physically.
    prof = F.groupby("band")[NUM].median().reindex(["FAIL", "WARN", "PASS"])
    prof.insert(0, "papers", F["band"].value_counts().reindex(prof.index))
    print("Median physical profile of papers by their (mean-over-models) deep band:")
    display(prof.round(1))
    # Publication year and research design vs the score (compact box charts).
    def score_boxes(groups, title, horizontal=False):
        vals = pd.concat([v for _, v in groups])
        lo, hi = np.floor(vals.min() / 5) * 5 - 2, np.ceil(vals.max() / 5) * 5 + 2
        fig, ax = plt.subplots(figsize=(6.2, 0.38 * len(groups) + 1.1) if horizontal else (6.2, 3),
                               constrained_layout=True)
        ax.boxplot([v for _, v in groups], vert=not horizontal, widths=0.5, patch_artist=True,
                   boxprops=dict(facecolor="#d6e4f7", edgecolor=BLUE), medianprops=dict(color=INK, linewidth=1.5),
                   whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED),
                   flierprops=dict(markeredgecolor=MUTED, markersize=3))
        labels = [f"{k} (n={len(v)})" for k, v in groups]
        (ax.set_yticks if horizontal else ax.set_xticks)(range(1, len(groups) + 1), labels, fontsize=8.5)
        (ax.set_xlim if horizontal else ax.set_ylim)(lo, hi)
        for x in (60, 70):
            if lo < x < hi:
                (ax.axvline if horizontal else ax.axhline)(x, color=GRID, linewidth=1.2, zorder=0)
        (ax.set_xlabel if horizontal else ax.set_ylabel)("deep score (mean over models)")
        ax.grid(axis="y" if horizontal else "x", visible=False)
        ax.set_title(title)
        plt.show()

    if "year" in F and F["year"].notna().any():
        jy = F.dropna(subset=["year"])
        rho_y = spearmanr(jy["year"], jy["deep"]).statistic
        score_boxes([(str(int(y)), g["deep"]) for y, g in jy.groupby(jy["year"].astype(int))],
                    f"Deep score by publication year (Spearman {rho_y:.2f})")
    if "design" in F:
        jd = F.dropna(subset=["design"])
        order_d = jd.groupby("design")["deep"].median().sort_values().index
        score_boxes([(d, jd.loc[jd["design"] == d, "deep"]) for d in order_d],
                    "Deep score by research design", horizontal=True)
""")

md(r"""
## 6 · Chapter by chapter, or the whole document?

disscheck reviews each chapter on its own (writing quality + six committee dimensions) **and**
the whole document at once (defense readiness + research rigor). Do the two views agree on which
papers are strong? Do a paper's chapters even differ? And where do the matching dimensions line
up (e.g. Chapter 3 methodology vs whole-document validity)?
""")

code(r"""
def scope_grades(c):
    c = c[(c["verdict"] != "N/A") & (c["bucket"] != "compliance")].copy()
    c["chapter"] = c["location"].str.extract(r"Chapter (\d)")[0]
    return c[c["chapter"].notna()], c[c["chapter"].isna()]


cw_rows, spread_rows, pair_rows = [], [], []
PAIRS = [("3", "Methodological Soundness", "Internal Validity"), ("3", "Methodological Soundness", "Statistical Soundness"),
         ("2", "Command of Literature", "Research Gap"), (None, "Originality & Contribution", "Novelty vs Prior Work"),
         (None, "Intellectual Rigor", "Analytical Depth"), ("5", "Intellectual Rigor", "Claims Supported by Evidence")]
for _, r in same_set.iterrows():
    ch, wh = scope_grades(load_run(r)[1])
    pp = pd.DataFrame({"chapter": ch.groupby("paper")["grade"].mean(),
                       "whole": wh.groupby("paper")["grade"].mean()}).dropna()
    cw_rows.append({"model": r["model"], "papers": len(pp),
                    "spearman(chapter-level, whole-document)": spearmanr(pp["chapter"], pp["whole"]).statistic,
                    "mean chapter-level grade": pp["chapter"].mean(), "mean whole-document grade": pp["whole"].mean()})
    cm = ch.groupby(["paper", "chapter"])["grade"].mean().unstack().dropna(how="all")  # papers whose chapter passes all failed
    weakest = cm.idxmin(axis=1).value_counts(normalize=True) * 100
    spread_rows.append({"model": r["model"], "chapter spread within a paper (median range)": (cm.max(axis=1) - cm.min(axis=1)).median(),
                        "within-paper sd across chapters": cm.std(axis=1).median(),
                        "between-paper sd (whole-doc)": pp["whole"].std(),
                        **{f"weakest is Ch{n} %": weakest.get(str(n), 0) for n in range(1, 6)}})
    for chn, a_dim, w_dim in PAIRS:
        x = ch[(ch["check"] == a_dim) & ((ch["chapter"] == chn) if chn else True)].groupby("paper")["grade"].mean()
        y = wh[wh["check"] == w_dim].groupby("paper")["grade"].mean()
        j = pd.concat([x, y], axis=1).dropna()
        if len(j) >= 5:
            pair_rows.append({"pair": f"{'Ch' + chn if chn else 'every chapter'}: {a_dim}  vs  whole doc: {w_dim}",
                              "model": r["model"], "rho": spearmanr(j.iloc[:, 0], j.iloc[:, 1]).statistic})

cw = pd.DataFrame(cw_rows).set_index("model").rename_axis(index=None, columns="model")
print("Do the chapter-level and whole-document reviews rank the papers the same way?")
display(cw.round(2))
print(f"Median Spearman {cw['spearman(chapter-level, whole-document)'].median():.2f}; the whole-document review "
      f"grades {(cw['mean chapter-level grade'] - cw['mean whole-document grade']).median():.1f} points lower (median).")

fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(cw) + 1.3), constrained_layout=True)
v = cw["spearman(chapter-level, whole-document)"].sort_values()
ax.barh(v.index, v.values, color=BLUE, height=0.6)
for y, x in enumerate(v.values):
    ax.text(x + 0.01, y, f"{x:.2f}", va="center", fontsize=8.5, color=INK2)
ax.set_xlim(0, 1); ax.set_xlabel("Spearman, per-paper means"); ax.grid(axis="y", visible=False)
ax.set_title("Chapter-level vs whole-document review: same ranking?")
plt.show()

print("Do a paper's chapters differ, and which chapter is usually weakest?")
display(pd.DataFrame(spread_rows).set_index("model").rename_axis(index=None, columns="model").round(1))
if pair_rows:
    print("Matching dimensions, chapter vs whole document (Spearman; median over models):")
    display(pd.DataFrame(pair_rows).groupby("pair")["rho"].agg(["median", "min", "max"])
            .sort_values("median", ascending=False).round(2))
""")

md(r"""
## 1 · How often do papers pass vs fail?

Each paper gets three independent scores, each banded **FAIL < 60 · WARN 60–69 · PASS ≥ 70**.
Below them, the same question one level down: of all the individual checks, how many passed?
""")

code(r"""
paper_bands = pd.DataFrame({b: summary[b].map(band).value_counts() for b in BUCKETS}).T.fillna(0)
check_bands = pd.crosstab(graded["bucket"], graded["verdict"]).reindex(BUCKETS)

fig, ax = plt.subplots(figsize=(8, 2.8), constrained_layout=True)
stacked_share(ax, paper_bands, f"Papers: verdict on each score ({LABEL})", unit="papers")
plt.show()

fig, ax = plt.subplots(figsize=(8, 2.8), constrained_layout=True)
stacked_share(ax, check_bands, "Individual checks: verdict by score type")
plt.show()

for b in BUCKETS:
    s = summary[b]
    print(f"{b:<11} mean {s.mean():5.1f}  sd {s.std():4.1f}  range {s.min():.1f}-{s.max():.1f}  "
          f"pass ({PASS_LINE}+) {int((s >= PASS_LINE).sum())}/{len(s)}")
print(f"Overall verdict: {summary['verdict'].value_counts().to_dict()}")
""")

md(r"""
**Reading it:** a score that every paper passes can't separate strong dissertations from weak
ones — compare each score's spread (sd, range) as well as its pass rate.
""")

md(r"""
## 2 · Do the three scores move together?

Spearman rank correlation with a bootstrap 95% confidence interval.
""")

code(r"""
rng = np.random.default_rng(0)
pairs = [("compliance", "quality"), ("compliance", "deep"), ("quality", "deep")]
rows = []
for a, b in pairs:
    rho = spearmanr(summary[a], summary[b]).statistic
    if len(summary) >= 10:
        boot = [spearmanr(*summary.sample(len(summary), replace=True, random_state=rng)[[a, b]].T.values).statistic
                for _ in range(2000)]
        ci = "{:.2f} to {:.2f}".format(*np.nanpercentile(boot, [2.5, 97.5]))
    else:
        ci = "too few papers"
    rows.append({"pair": f"{a} vs {b}", "spearman rho": round(rho, 2), "95% CI": ci})

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
for ax, (a, b), r in zip(axes, pairs, rows):
    ax.scatter(summary[a], summary[b], s=28, color=BLUE, alpha=0.75, edgecolor=SURFACE, linewidth=1)
    ax.set_xlabel(a); ax.set_ylabel(b); ax.set_title(f"rho = {r['spearman rho']:.2f}", fontsize=11)
plt.show()
display(pd.DataFrame(rows))
""")

md(r"""
**Reading it:** about 0.3 is weak, 0.5 moderate, 0.7+ strong. Moderate means the scores
share signal but measure different things — why the tool reports three scores, not one.
""")

md(r"""
## 3 · What do dissertations most often fail?

Every check that ran on at least a third of the papers, ranked by how often it was
**FAIL**. Compliance checks carry their chapter (e.g. `Ch2 · Search Terms in Italics`).
""")

code(r"""
graded["key"] = np.where(graded["bucket"] == "compliance",
                         graded["location"].str.split(" / ").str[0] + " · " + graded["check"],
                         graded["check"])
by_check = (graded.groupby(["bucket", "key"])
            .agg(papers=("paper", "nunique"),
                 fail=("verdict", lambda v: (v == "FAIL").mean() * 100),
                 passed=("verdict", lambda v: (v == "PASS").mean() * 100),
                 mean_grade=("grade", "mean"))
            .reset_index())
by_check = by_check[by_check["papers"] >= max(3, len(summary) / 3)]

top_fail = by_check.sort_values("fail", ascending=False).head(15)
rank_bars(top_fail, "fail", "Most-failed checks", "% of papers failing")
display(top_fail.round(1).reset_index(drop=True))

comp = graded[graded["bucket"] == "compliance"].copy()
comp["chapter"] = comp["location"].str.split(" / ").str[0]
by_chapter = pd.crosstab(comp["chapter"], comp["verdict"]).reindex(sorted(comp["chapter"].unique()))
fig, ax = plt.subplots(figsize=(8, 3.2), constrained_layout=True)
stacked_share(ax, by_chapter, "Handbook compliance checks by chapter")
plt.show()
""")

md("## 4 · What do they almost always get right?")

code(r"""
top_pass = by_check.sort_values(["passed", "mean_grade"], ascending=False).head(15)
rank_bars(top_pass, "passed", "Most-passed checks", "% of papers passing")
print(f"{int((by_check['fail'] == 0).sum())} of {len(by_check)} checks never failed on any paper.")
display(top_pass.round(1).reset_index(drop=True))
""")

md(r"""
## 5 · Strongest and weakest areas

Mean grade per subcategory for the writing-quality and deep-review checks.
""")

code(r"""
sub = (graded[graded["bucket"] != "compliance"]
       .groupby(["bucket", "category"])["grade"].agg(["mean", "size"]).reset_index()
       .sort_values("mean"))
fig, ax = plt.subplots(figsize=(8, 0.28 * len(sub) + 1), constrained_layout=True)
ax.hlines(sub["category"], 0, sub["mean"], color=GRID, linewidth=2)
ax.scatter(sub["mean"], sub["category"], color=BLUE, s=40, zorder=3)
ax.axvline(70, color=MUTED, linewidth=1); ax.text(70.4, -0.8, "PASS line", color=MUTED, fontsize=8)
ax.set_xlim(max(0, sub["mean"].min() - 8), 100)
ax.set_xlabel("mean grade across papers"); ax.set_title("Writing-quality and deep-review subcategories")
ax.grid(axis="y", visible=False)
plt.show()
display(sub.round(1).reset_index(drop=True))
""")

md(r"""
## 6 · How the grader grades

**Round numbers:** graders reach for 85 or 90 rather than 83 or 91, so small score
differences are partly noise. **Hedging:** if deep-review checks rarely FAIL but often WARN,
the grader avoids strong negative calls exactly where judgement is hardest.
""")

code(r"""
g = graded["grade"].round()
shares = g.value_counts(normalize=True).sort_index() * 100
fig, ax = plt.subplots(figsize=(9, 3), constrained_layout=True)
ax.bar(shares.index, shares.values, width=0.8, color=BLUE)
ax.set_xlabel("grade given"); ax.set_ylabel("% of all graded checks")
ax.set_title(f"Which grades {LABEL} actually use"); ax.set_xlim(-1, 101)
for v in shares.sort_values(ascending=False).head(3).index:
    ax.text(v, shares[v] + 0.4, f"{v:.0f}", ha="center", fontsize=8.5, color=INK2)
plt.show()
top2 = shares.sort_values(ascending=False).head(2)
print(f"{(g % 5 == 0).mean() * 100:.0f}% of grades are multiples of 5; the two most common values "
      f"({', '.join(f'{v:.0f}' for v in top2.index)}) account for {top2.sum():.0f}%.")
deep = graded[graded["bucket"] == "deep"]["verdict"].value_counts(normalize=True) * 100
print(f"Deep-review checks: {deep.get('PASS', 0):.0f}% PASS, {deep.get('WARN', 0):.0f}% WARN, "
      f"{deep.get('FAIL', 0):.0f}% FAIL.")
""")

md(r"""
## 7 · Papers that look better than they are

Strong handbook compliance with a weak deep-review score: "template-polished,
substance-weak".
""")

code(r"""
summary["gap"] = summary["compliance"] - summary["deep"]
flagged = summary[summary["gap"] >= 10].sort_values("gap", ascending=False)
fig, ax = plt.subplots(figsize=(6, 4.2), constrained_layout=True)
ax.scatter(summary["compliance"], summary["deep"], s=26, color=MUTED, alpha=0.6, label="all papers")
ax.scatter(flagged["compliance"], flagged["deep"], s=34, color=BLUE, label="compliance - deep >= 10")
lims = [min(summary[["compliance", "deep"]].min()) - 2, 100]
ax.plot(lims, lims, color=GRID, linewidth=1.5)
ax.set_xlabel("compliance"); ax.set_ylabel("deep"); ax.set_title("Compliance vs deep review")
ax.legend(frameon=False, loc="upper left")
plt.show()
print(f"{len(flagged)} of {len(summary)} papers score >= 10 points higher on compliance than on deep review.")
display(flagged[["paper", "compliance", "quality", "deep", "gap"]].round(1).reset_index(drop=True))
""")

md(r"""
## 8 · Model comparison

Every model found for the chosen set, side by side: average score and pass rate per bucket,
and — on the papers both models scored — how closely they agree (Spearman on each paper's
deep score, mean absolute difference, and how often they give the same verdict band).
""")

code(r"""
same_set = RUNS[RUNS["set"] == SET].sort_values("papers").drop_duplicates("model", keep="last")
if len(same_set) < 2:
    print(f"Only one model has a {SET} run so far ({', '.join(same_set['model'])}); "
          "run another model to compare.")
else:
    models = list(same_set["model"])
    per = {m: load_run(r)[0].set_index("paper") for m, (_, r) in zip(models, same_set.iterrows())}
    overview = pd.DataFrame([
        {"model": m, "papers": len(s), **{f"{b} mean": round(s[b].mean(), 1) for b in BUCKETS},
         **{f"{b} pass %": round((s[b] >= PASS_LINE).mean() * 100) for b in BUCKETS},
         "deep sd": round(s["deep"].std(), 1)}
        for m, s in per.items()])
    display(overview.set_index("model").rename_axis(index=None, columns="model"))

    agree = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            common = per[a].index.intersection(per[b].index)
            for score in BUCKETS:
                x, y = per[a].loc[common, score], per[b].loc[common, score]
                agree.append({"models": f"{a} vs {b}", "score": score, "papers": len(common),
                              "spearman": round(spearmanr(x, y).statistic, 2) if len(common) >= 3 else np.nan,
                              "mean |diff|": round((x - y).abs().mean(), 1),
                              "same band %": round((x.map(band) == y.map(band)).mean() * 100)})
    display(pd.DataFrame(agree))

    shown = models[:3]   # three categorical slots validate all-pairs; more -> facet
    fig, ax = plt.subplots(figsize=(8, 3.4), constrained_layout=True)
    xs = np.arange(len(BUCKETS)); w = 0.8 / len(shown)
    for k, m in enumerate(shown):
        means = [per[m][b].mean() for b in BUCKETS]
        ax.bar(xs + (k - (len(shown) - 1) / 2) * w, means, width=w * 0.92, color=SERIES[k], label=m)
    ax.set_xticks(xs, BUCKETS); ax.set_ylim(0, 100); ax.set_ylabel("mean score")
    ax.set_title(f"Mean score by model ({SET} set)"); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=len(shown), loc="lower left", bbox_to_anchor=(0, -0.32))
    plt.show()
""")

md(r"""
## 9 · Golden set: each model vs the author's own grades

The development papers the author graded by hand (`dev/anchors.csv`: `paper,human_grade`).
The question that matters before a big run: **does the model fail the papers the author
judged bad, and pass the ones judged good?** With a handful of graded papers, read the
verdicts and the pairwise ordering, not the correlation.
""")

code(r"""
ANCH = next((p for p in (Path("anchors.csv"), Path("dev/anchors.csv"), Path("../dev/anchors.csv"))
             if p.exists()), None)
golden = RUNS[RUNS["set"] == "golden"].sort_values("papers").drop_duplicates("model", keep="last")
if ANCH is None or golden.empty:
    print("Needs dev/anchors.csv and at least one golden-set workbook; skipping.")
else:
    anchors = pd.read_csv(ANCH)[["paper", "human_grade"]]
    verdict_rows, order_rows = [], []
    for _, r in golden.iterrows():
        s = load_run(r)[0].merge(anchors, on="paper")
        for _, p in s.iterrows():
            verdict_rows.append({"paper": p["paper"], "author": p["human_grade"],
                                 "author verdict": band(p["human_grade"]), "model": r["model"],
                                 **{b: f"{p[b]:.0f} {band(p[b])}" for b in BUCKETS}})
        for b in BUCKETS:
            ok = tot = 0
            recs = s.to_dict("records")
            for i in range(len(recs)):
                for j in range(i + 1, len(recs)):
                    if recs[i]["human_grade"] != recs[j]["human_grade"]:
                        tot += 1
                        ok += (recs[i][b] - recs[j][b]) * (recs[i]["human_grade"] - recs[j]["human_grade"]) > 0
            hits = sum(band(v) == band(h) for v, h in zip(s[b], s["human_grade"]))
            order_rows.append({"model": r["model"], "score": b, "graded papers": len(s),
                               "pairs ordered like the author": f"{ok}/{tot}",
                               "same verdict band as the author": f"{hits}/{len(s)}",
                               "mean |model - author|": round((s[b] - s["human_grade"]).abs().mean(), 1)})
    display(pd.DataFrame(verdict_rows).sort_values(["author", "model"], ascending=[False, True])
            .reset_index(drop=True))
    display(pd.DataFrame(order_rows))
""")

md(r"""
## 11 · Nitpicks vs paper-breaking flaws

Second observation from reading the feedback: some models do not separate **nitpicks**
(a typo, a formatting slip, a missing citation) from **criticism that breaks the paper** (no
real gap, method that cannot answer the questions, conclusions the evidence does not support).
A grader that cannot tell them apart fails good papers on surface issues, and its substance
verdict tracks the writing instead of the research.

Four checks, then a coding sheet for a human read:

1. **Where the FAILs fall**: share of *surface* checks (writing/formatting categories) vs
   *substance* checks (the whole-document defense and rigor dimensions) that FAIL.
2. **Bleed-through**: across papers, does a model's surface grade predict its substance grade?
   A high correlation suggests writing problems colour the substance call.
3. **Which checks separate good from bad papers** (golden set only): the gap between the papers
   the author passes (60+) and fails, on surface vs substance checks. A discerning grader
   separates them on substance more than on surface.
4. **Minor-language FAILs**: FAIL feedback that itself says "minor", "a few", "typo"... —
   the model calling something small and failing it anyway.
""")

code(r"""
SURFACE_CATS = {"Grammar", "Citations", "Clarity", "Consistency", "Formatting", "Structure", "Terminology"}
SUBSTANCE_CHECKS = {"Research Gap", "Contribution Fills Gap", "Contribution Significance",
                    "Coherence (Golden Thread)", "Claims Supported by Evidence", "Limitations & Validity",
                    "Statistical Soundness", "Sample Adequacy", "Internal Validity", "Construct Validity",
                    "Generalizability", "Research Questions Answered", "Rival Explanations",
                    "Analytical Depth", "Feasibility & Reproducibility"}
MINOR = re.compile(r"\b(?:minor|small|slight(?:ly)?|a few|occasional(?:ly)?|typo|isolated|one instance|"
                   r"capitali[sz]|spacing|punctuation|formatting|cosmetic|stylistic)\b", re.I)
FATAL = re.compile(r"\b(?:fundamental(?:ly)?|undermin\w*|invalid\w*|does not support|unsupported|"
                   r"cannot answer|fails to answer|no (?:clear )?(?:research )?gap|absent|missing entirely|"
                   r"fatal|critical(?:ly)?|serious(?:ly)?)\b", re.I)

same_set = RUNS[RUNS["set"] == SET].sort_values("papers").drop_duplicates("model", keep="last")
rows, per_paper = [], {}
for _, r in same_set.iterrows():
    c = load_run(r)[1]
    c = c[c["verdict"] != "N/A"].copy()
    c["kind"] = np.where(c["category"].isin(SURFACE_CATS) & (c["bucket"] == "quality"), "surface",
                np.where(c["check"].isin(SUBSTANCE_CHECKS), "substance", "other"))
    fails = c[c["verdict"] == "FAIL"]
    sf = fails[fails["kind"] == "surface"]
    rows.append({"model": r["model"],
                 "surface FAIL %": (c[c["kind"] == "surface"]["verdict"] == "FAIL").mean() * 100,
                 "substance FAIL %": (c[c["kind"] == "substance"]["verdict"] == "FAIL").mean() * 100,
                 "FAILs that are surface %": (fails["kind"] == "surface").mean() * 100,
                 "minor-language FAILs %": fails["tool_feedback"].str.contains(MINOR).mean() * 100,
                 "fatal-language FAILs %": fails["tool_feedback"].str.contains(FATAL).mean() * 100})
    pp = (c[c["kind"] != "other"].groupby(["paper", "kind"])["grade"].mean().unstack()
          .reindex(columns=["surface", "substance"]))
    per_paper[r["model"]] = pp
    both = pp.dropna()
    rows[-1]["surface->substance spearman"] = (spearmanr(both["surface"], both["substance"]).statistic
                                               if len(both) >= 4 else np.nan)
tab = pd.DataFrame(rows).set_index("model")
display(tab.round(1))

fig, ax = plt.subplots(figsize=(8, max(3, 0.42 * len(tab) + 1)), constrained_layout=True)
y = np.arange(len(tab))
ax.barh(y - 0.18, tab["surface FAIL %"], height=0.34, color=SERIES[0], label="surface checks")
ax.barh(y + 0.18, tab["substance FAIL %"], height=0.34, color=SERIES[1], label="substance checks")
ax.set_yticks(y, tab.index); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("% of checks that FAIL"); ax.set_title("Where each model's FAILs fall")
ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, -0.3))
plt.show()

ANCH = next((p for p in (Path("anchors.csv"), Path("dev/anchors.csv"), Path("../dev/anchors.csv"))
             if p.exists()), None)
if SET == "golden" and ANCH is not None:
    a = pd.read_csv(ANCH)[["paper", "human_grade"]]
    sep = []
    for m, pp in per_paper.items():
        j = pp.reset_index().merge(a, on="paper")
        good, weak = j[j["human_grade"] >= PASS_LINE], j[j["human_grade"] < PASS_LINE]
        if len(good) and len(weak):
            sep.append({"model": m, "graded papers": len(j),
                        "surface: good - weak": good["surface"].mean() - weak["surface"].mean(),
                        "substance: good - weak": good["substance"].mean() - weak["substance"].mean()})
    print("Gap between the author's good and weak papers (bigger = the checks tell them apart):")
    display(pd.DataFrame(sep).round(1))
""")

md(r"""
### Coding sheet: mark a sample of FAILs by hand

The keyword counts above are crude. The real test is a human read: the next cell writes
`severity_coding.csv` — a random sample of FAIL findings per model, model names hidden — with
an empty `your_call` column. Fill it with **nitpick**, **real** or **breaking**, save it, and
re-run the cell after it: it reports, per model, how many of its FAILs you judged nitpicks.
""")

code(r"""
CODING = Path("severity_coding.csv")
PER_MODEL = 15
if not CODING.exists():
    rng = np.random.default_rng(7)
    sample = []
    for _, r in same_set.iterrows():
        f = load_run(r)[1]
        f = f[f["verdict"] == "FAIL"]
        take = f.iloc[rng.permutation(len(f))[:PER_MODEL]]
        sample.append(take.assign(model=r["model"])[["paper", "model", "check", "grade", "tool_feedback"]])
    sheet = pd.concat(sample).sample(frac=1, random_state=7).reset_index(drop=True)
    sheet.insert(0, "item", [f"S{i + 1:03d}" for i in range(len(sheet))])
    sheet["your_call"] = ""
    sheet.drop(columns="model").to_csv(CODING, index=False)          # blind: no model column
    sheet[["item", "model"]].to_csv(CODING.with_name("severity_coding_key.csv"), index=False)
    print(f"Wrote {CODING} ({len(sheet)} findings) and its key. Fill `your_call`, then run the next cell.")
else:
    print(f"{CODING} already exists; delete it to draw a new sample.")
""")

code(r"""
if CODING.exists():
    coded = pd.read_csv(CODING).merge(pd.read_csv(CODING.with_name("severity_coding_key.csv")), on="item")
    coded["your_call"] = coded["your_call"].fillna("").str.strip().str.lower()
    done = coded[coded["your_call"].isin(["nitpick", "real", "breaking"])]
    if done.empty:
        print("No rows coded yet.")
    else:
        t = pd.crosstab(done["model"], done["your_call"], normalize="index").mul(100).round(0)
        t["coded"] = done.groupby("model").size()
        print(f"{len(done)} of {len(coded)} findings coded. % of each model's FAILs you judged:")
        display(t)
""")

md(r"""
## 12 · Handbook blind spots: what the deep review fails that the handbook never asks for

The handbook compliance checks only test what the handbook requires. The whole-document deep
review (defense readiness + research rigor) judges what a committee would. A dimension the deep
review fails often **and** the handbook never mentions is a candidate for the next handbook.

Coverage below was judged against the program's handbook (146 requirements in 40 sections;
the parsed rubric is not distributed with this repository). The pattern to look for: the handbook
asks students to **plan** rigor in Chapter 3 (threats to validity, tests, instruments,
sampling) but rarely to **demonstrate** it in Chapters 4–5 — where the deep review fails papers.
These are LLM priorities; validate them with faculty before proposing changes.
""")

code(r"""
# Handbook coverage of each whole-document deep check: (verdict, what the handbook asks for).
COVERAGE = {
    "Rival Explanations":            ("blind spot", "Only Ch3 'describe threats to internal validity'; nothing asks to rule out alternative explanations of the findings"),
    "Analytical Depth":              ("blind spot", "Nothing; Ch4 asks to report results, not to go beyond description"),
    "Contribution Fills Gap":        ("blind spot", "Ch1 asks why the gap matters; nothing at the end shows the gap was filled"),
    "Research Questions Answered":   ("blind spot", "RQs must be stated (Ch1) and restated (Ch3); no Ch4/5 item requires answering each"),
    "Sample Adequacy":               ("blind spot", "How the sample was drawn and its representativeness; nothing on whether it is large enough"),
    "Limitations & Validity":        ("partial",    "Describe limitations (Ch1, Ch3, Ch5) but not whether the conclusions survive them"),
    "Claims Supported by Evidence":  ("partial",    "One item: Ch5 'Do Not Exceed Data'"),
    "Coherence (Golden Thread)":     ("partial",    "Ch1 problem-RQ alignment only; no end-to-end alignment"),
    "Internal Validity":             ("partial",    "Ch3 'describe threats' (plan), not checked in the results"),
    "Statistical Soundness":         ("covered",    "Ch3 test plan; Ch4 assumptions and statistical values"),
    "Construct Validity":            ("covered",    "Ch3 instrument reliability/validity plan; trustworthiness"),
    "Generalizability":              ("covered",    "Ch3 external validity; Ch5 execution limitations"),
    "Research Gap":                  ("covered",    "Ch1 gap description; significance: filling a gap"),
    "Feasibility & Reproducibility": ("covered",    "Ch3 'Depth for Replication'; artifacts"),
    "Novelty vs Prior Work":         ("partial",    "Ch5 compare to literature; no explicit contribution-vs-prior-work statement"),
    "Contribution Significance":     ("covered",    "Ch1 significance: theory, practice, gap"),
    "Practical Utility":             ("covered",    "Ch1 advances in practice"),
    "Durability":                    ("blind spot", "Nothing"),
    "Buildability":                  ("blind spot", "Nothing"),
}
COV_COLOR = {"blind spot": "#d03b3b", "partial": "#fab219", "covered": "#0ca30c"}

same_set = RUNS[RUNS["set"] == SET].sort_values("papers").drop_duplicates("model", keep="last")
fail = {}
for _, r in same_set.iterrows():
    c = load_run(r)[1]
    c = c[c["check"].isin(COVERAGE) & (c["verdict"] != "N/A")]
    fail[r["model"]] = c.groupby("check")["verdict"].apply(lambda v: (v == "FAIL").mean() * 100)
F = pd.DataFrame(fail)
F["mean FAIL %"] = F.mean(axis=1)
F["models failing >= 40% of papers"] = (F.drop(columns="mean FAIL %") >= 40).sum(axis=1)
F["handbook"] = [COVERAGE[c][0] for c in F.index]
F["what the handbook asks for"] = [COVERAGE[c][1] for c in F.index]
F = F.sort_values("mean FAIL %", ascending=False)

fig, ax = plt.subplots(figsize=(9, 0.36 * len(F) + 1.2), constrained_layout=True)
ax.barh(F.index, F["mean FAIL %"], color=[COV_COLOR[v] for v in F["handbook"]], height=0.65)
for y, v in enumerate(F["mean FAIL %"]):
    ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=8.5, color=INK2)
ax.invert_yaxis(); ax.set_xlim(0, 105); ax.grid(axis="y", visible=False)
ax.set_xlabel(f"% of papers failing, averaged over {len(fail)} models")
ax.set_title("Deep-review checks by FAIL rate, coloured by handbook coverage")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=f"handbook: {k}") for k, c in COV_COLOR.items()],
          frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, -0.16))
plt.show()
display(F[["mean FAIL %", "models failing >= 40% of papers", "handbook", "what the handbook asks for"]].round(0))
blind = F[(F["handbook"] == "blind spot") & (F["mean FAIL %"] >= 40)]
print(f"{len(blind)} blind spots that most models fail on 40%+ of papers: {', '.join(blind.index)}")
""")

md(r"""
## 13 · Value for money, length bias, and the most contested papers

Run health and cost per model are in section 3, pass rates and score spread in section 4. Here:
**value for money** (does a pricier model agree more with the rest?), **length bias** (do longer
dissertations score higher? length is proxied by input tokens, since every model reads the same
text), **refusals**, and **the most contested papers** (where the models disagree most).
""")

code(r"""
same_set = RUNS[RUNS["set"] == SET].sort_values("papers").drop_duplicates("model", keep="last")
acct = {r["model"]: ACCT[(r["model"], SET)] for _, r in same_set.iterrows() if (r["model"], SET) in ACCT}
per = {r["model"]: load_run(r)[0].set_index("paper") for _, r in same_set.iterrows()}
M = pd.DataFrame({m: s["deep"] for m, s in per.items()}).dropna()
models = list(M.columns)

# Value for money: agreement with the other models (leave-one-out consensus) vs cost.
vfm = []
for m in models:
    others = M.drop(columns=m).rank().mean(axis=1)
    vfm.append({"model": m, "spearman vs other models": spearmanr(M[m], others).statistic,
                "cost / paper $": acct[m]["cost USD"].mean() if m in acct else np.nan})
vfm = pd.DataFrame(vfm).set_index("model")
fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
ax.scatter(vfm["cost / paper $"], vfm["spearman vs other models"], s=40, color=BLUE)
for m, r in vfm.iterrows():
    ax.annotate(m, (r["cost / paper $"], r["spearman vs other models"]), xytext=(5, 3),
                textcoords="offset points", fontsize=8, color=INK2)
ax.set_xlabel("cost per paper ($)"); ax.set_ylabel("Spearman with the other models' consensus")
ax.set_title("Value for money: does a pricier model agree more with the rest?")
plt.show()
display(vfm.round(2))

# Length bias: does a longer dissertation get a higher deep score?
length = pd.concat([a.set_index("paper")["input tokens"] for a in acct.values()], axis=1).median(axis=1)
lb = pd.DataFrame([{"model": m, "spearman(deep score, length)": spearmanr(M[m], length.reindex(M.index)).statistic}
                   for m in models]).set_index("model")
print("Length bias (positive = longer papers score higher):")
display(lb.round(2))

# Refusals.
ref = pd.concat([a.loc[a["refusals"] > 0, ["paper", "refusals", "lost passes"]].assign(model=m)
                 for m, a in acct.items()], ignore_index=True)
print(f"Papers with refusals: {len(ref)}" + ("" if len(ref) else " (none)"))
if len(ref):
    display(ref[["model", "paper", "refusals", "lost passes"]].sort_values(["model", "refusals"], ascending=[True, False]))

# Most contested and most agreed papers.
spread = pd.DataFrame({"min": M.min(axis=1), "max": M.max(axis=1), "range": M.max(axis=1) - M.min(axis=1),
                       "sd": M.std(axis=1), "verdict bands used": M.apply(lambda r: r.map(band).nunique(), axis=1)})
print(f"Across {len(models)} models, a paper's deep score spans {spread['range'].median():.0f} points "
      f"(median); {(spread['verdict bands used'] == 3).mean() * 100:.0f}% of papers get PASS, WARN and FAIL "
      f"from different models.")
print("Most contested papers (largest spread):")
display(spread.sort_values("range", ascending=False).head(10).round(1))
print("Most agreed-on papers (smallest spread):")
display(spread.sort_values("range").head(5).round(1))
""")

md(r"""
---
### Caveats

- **Single run per model.** LLM grading varies run to run.
- **Four study papers' text was repaired** from broken PDF text layers; their writing-quality
  grades partly reflect leftover extraction artifacts (see the methods notes).
- **Committee "Methodological Soundness" is N/A for some Introduction / Literature Review /
  Discussion chapters** by design.
- **The golden set is in-sample** for the development papers: the tool was built on them,
  and the author's critique of one of them shaped several checks.
""")

nb = {"cells": cells, "metadata": {
    "colab": {"provenance": [], "name": "study_analysis.ipynb"},
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
import re as _re
_n = [-1]   # the first heading is "0 · Setup"; numbered sections start at 1


def _renumber(m):
    _n[0] += 1
    return f"## {_n[0]} · "


for c in nb["cells"]:
    if c["cell_type"] == "markdown":
        c["source"] = _re.sub(r"^## \d+ · ", _renumber, c["source"], flags=_re.M)
for c in nb["cells"]:
    c["source"] = [ln + "\n" for ln in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote {OUT} ({len(cells)} cells)")
