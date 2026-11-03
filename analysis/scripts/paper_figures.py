"""Figures (PDF, IEEE column width) and LaTeX tables for the paper, from the study data. No paper names.
usage: python paper_figures.py REPO OUT_DIR(paper folder)"""
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
GT = REPO / "results" / "ground_truth"
PASS_LINE = 60
SHORT = {"gemini-3.5-flash-lite": "Flash-Lite", "gemini-3.8-flash": "Flash", "gemini-3.1-pro-preview": "Gemini Pro",
         "claude-haiku-4-5-20251001": "Haiku", "claude-sonnet-5-5": "Sonnet", "claude-opus-5-5": "Opus",
         "gpt-6.1-sol": "Sol", "deepseek-v4-pro": "DeepSeek"}
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1d232b", "#898781", "#e7e6e2"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42})
COL = 3.5  # IEEE column width, inches

s = pd.read_csv(GT / "sample.csv")
s["paper"] = s["pdf"].str.replace(r"\.pdf$", "", regex=True)
ga = pd.read_csv(GT / "grades_author.csv", dtype=str).fillna("")
ga["grade"] = pd.to_numeric(ga["grade_0_100"], errors="coerce")
ga = ga.dropna(subset=["grade"]).merge(s[["id", "paper"]], on="id")
ids = list(ga["id"])
id2paper = dict(zip(ga["id"], ga["paper"]))
Y = ga.set_index("id")["grade"].reindex(ids)
P = ga.set_index("id")["verdict_PASS_WARN_FAIL"].isin(["PASS", "WARN"]).reindex(ids)

study, gt_scores = {}, {}
for d in sorted((REPO / "results").glob("study_*")):
    if not (d / "review.xlsx").exists():
        continue
    book = pd.ExcelFile(d / "review.xlsx")
    mid = book.parse("Run accounting")["model_id"].dropna().iloc[0]
    sm = book.parse("Summary")
    sm["p"] = sm["paper"].str.replace(r"__[A-Za-z][\w.-]*$", "", regex=True)
    sm = sm.set_index("p")
    study[mid] = sm[["compliance", "quality", "deep"]]
    gt_scores[mid] = pd.DataFrame({b: [sm[b].get(id2paper[i], np.nan) for i in ids] for b in ["compliance", "quality", "deep"]}, index=ids)
models = sorted(study, key=lambda m: -study[m]["deep"].mean())
D92 = pd.DataFrame({m: study[m]["deep"] for m in models}).dropna()
DGT = pd.DataFrame({m: gt_scores[m]["deep"] for m in models})


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def auc(x):
    pos, neg = x[P.to_numpy()], x[~P.to_numpy()]
    return np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])


# ---- Fig. A: paper by paper -------------------------------------------------------------------
order = Y.sort_values(ascending=False).index
x = np.arange(len(order))
fig, ax = plt.subplots(figsize=(2 * COL + 0.3, 2.6), constrained_layout=True)
ax.axhspan(0, PASS_LINE, color="#d03b3b", alpha=0.05, linewidth=0)
ax.axhline(PASS_LINE, color=MUTED, linestyle="--", linewidth=0.8)
ax.vlines(x, DGT.loc[order].min(axis=1), DGT.loc[order].max(axis=1), color=BLUE, alpha=0.2, linewidth=6)
for j, i in enumerate(order):
    ax.scatter(np.full(len(models), j), DGT.loc[i], s=9, color=BLUE, alpha=0.75, linewidths=0,
               label="each model (8)" if j == 0 else None, zorder=3)
ax.scatter(x, DGT.loc[order].median(axis=1), marker="_", s=120, color=BLUE, linewidths=1.6, zorder=4, label="model median")
ax.scatter(x, Y[order], marker="D", s=22, color=INK, zorder=5, label="author's grade")
ax.set_xticks(x, [f"P{k + 1}" for k in range(len(order))])
ax.set_xlim(-0.6, len(order) - 0.4); ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("Grade / deep-review score"); ax.set_xlabel("Ground-truth papers, ordered by the author's grade")
ax.text(len(order) - 0.45, PASS_LINE + 1.5, "pass line (60)", ha="right", fontsize=7, color=MUTED)
ax.grid(axis="x", visible=False)
ax.legend(ncol=3, frameon=False, loc="upper right")
fig.savefig(FIG / "fig_paper_by_paper.pdf")
plt.close(fig)

# ---- Fig. B: agree with each other, not with the expert ----------------------------------------
between = {m: np.median([spearmanr(D92[m], D92[o]).statistic for o in models if o != m]) for m in models}
with_author = {m: spearmanr(DGT[m], Y).statistic for m in models}
ordm = sorted(models, key=lambda m: between[m])
y = np.arange(len(ordm))
fig, ax = plt.subplots(figsize=(COL, 2.6), constrained_layout=True)
ax.barh(y + 0.19, [between[m] for m in ordm], height=0.36, color=BLUE, label="with the other models (92 papers)")
ax.barh(y - 0.19, [with_author[m] for m in ordm], height=0.36, color=ORANGE, label="with the author (20 papers)")
ax.axvline(0, color=INK, linewidth=0.6)
ax.set_yticks(y, [SHORT[m] for m in ordm]); ax.set_xlim(-0.2, 1.0)
ax.set_xlabel("Rank agreement on the deep score (Spearman)"); ax.grid(axis="y", visible=False)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, -0.5), ncol=1)
fig.savefig(FIG / "fig_agreement.pdf")
plt.close(fig)

# ---- usefulness ---------------------------------------------------------------------------------
key = pd.read_csv(GT / "reports_key.csv")
U = []
for _, r in ga.iterrows():
    for L in "ABCDEFGH":
        v = str(r.get(f"useful_{L}", "")).strip().lower()
        k = key[(key["id"] == r["id"]) & (key["reviewer"] == L)]
        if v in ("useful", "partly useful", "not useful") and len(k):
            U.append({"id": r["id"], "model": k["model"].iloc[0], "useful": v == "useful", "pass": P[r["id"]]})
U = pd.DataFrame(U)
uf = U.groupby(["model", "pass"])["useful"].mean().unstack().mul(100)
uall = U.groupby("model")["useful"].mean().mul(100)
ordu = sorted(models, key=lambda m: uall[m])
y = np.arange(len(ordu))
fig, ax = plt.subplots(figsize=(COL, 2.6), constrained_layout=True)
ax.barh(y + 0.19, [uf.loc[m, False] for m in ordu], height=0.36, color=BLUE, label="papers the author failed (7)")
ax.barh(y - 0.19, [uf.loc[m, True] for m in ordu], height=0.36, color=ORANGE, label="papers the author passed (13)")
ax.set_yticks(y, [SHORT[m] for m in ordu]); ax.set_xlim(0, 100)
ax.set_xlabel("% of papers where the feedback was rated useful"); ax.grid(axis="y", visible=False)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, -0.5), ncol=1)
fig.savefig(FIG / "fig_usefulness.pdf")
plt.close(fig)

# ---- check-level tracking -------------------------------------------------------------------------
pc = {}
for d in sorted((REPO / "results").glob("study_*")):
    if not (d / "review.xlsx").exists():
        continue
    book = pd.ExcelFile(d / "review.xlsx")
    mid = book.parse("Run accounting")["model_id"].dropna().iloc[0]
    c = book.parse("All checks", keep_default_na=False)
    c = c[c["bucket"] == "deep"].copy()
    c["grade"] = pd.to_numeric(c["grade"], errors="coerce")
    c["id"] = c["paper"].astype(str).map(lambda p: next((i for i in ids if id2paper[i].startswith(p) or id2paper[i] == p), None))
    F = c.dropna(subset=["id", "grade"]).groupby(["id", "check"])["grade"].mean().unstack().reindex(ids)
    for ck in F.columns:
        if F[ck].notna().sum() >= 15:
            pc.setdefault(ck, {})[mid] = spearmanr(F[ck], Y, nan_policy="omit").statistic
med = pd.DataFrame(pc).T.median(axis=1).sort_values()
show = pd.concat([med.head(6), med.tail(6)])
fig, ax = plt.subplots(figsize=(COL, 2.8), constrained_layout=True)
ax.barh(range(len(show)), show.values, color=[ORANGE if v < 0 else BLUE for v in show.values], height=0.6)
ax.axvline(0, color=INK, linewidth=0.6)
ax.set_yticks(range(len(show)), show.index); ax.set_xlim(-0.3, 0.5)
ax.set_xlabel("Median Spearman with the author's grade (8 models)"); ax.grid(axis="y", visible=False)
fig.savefig(FIG / "fig_checks.pdf")
plt.close(fig)

# ---- LaTeX tables ----------------------------------------------------------------------------------
cost, ppr = {}, {}
for d in sorted((REPO / "results").glob("study_*")):
    if (d / "review.xlsx").exists():
        acct = pd.read_excel(d / "review.xlsx", sheet_name="Run accounting")
        mid = acct["model_id"].dropna().iloc[0]
        acct = acct[acct["paper"] != "TOTAL"]
        cost[mid] = acct["cost USD"].sum() / len(acct)
mc = pd.read_csv(GT / "main_concerns.csv").fillna("")
caught = {}
for d in sorted((REPO / "results").glob("study_*")):
    if not (d / "review.xlsx").exists():
        continue
    book = pd.ExcelFile(d / "review.xlsx")
    mid = book.parse("Run accounting")["model_id"].dropna().iloc[0]
    c = book.parse("All checks", keep_default_na=False)
    c = c[c["bucket"].isin(["deep", "quality"])].copy()
    c["verdict"] = c["verdict"].replace("WARNING", "WARN")
    c["id"] = c["paper"].astype(str).map(lambda p: next((i for i in ids if id2paper[i].startswith(p) or id2paper[i] == p), None))
    hits = []
    for _, r in mc.iterrows():
        chks = [x.strip() for x in r["related_checks"].split(";") if x.strip()]
        hits.append((c[(c["id"] == r["id"]) & c["check"].isin(chks)]["verdict"] == "FAIL").any())
    caught[mid] = np.mean(hits) * 100

rows = []
for m in models:
    xm = DGT[m]
    rows.append(f"{SHORT[m]} & {study[m]['deep'].mean():.1f} & {(study[m]['deep'] >= PASS_LINE).mean() * 100:.0f}\\% & "
                f"{spearmanr(xm, Y).statistic:.2f} & {kappa(P, xm >= PASS_LINE):.2f} & {caught[m]:.0f}\\% & "
                f"{uall[m]:.0f}\\% & \\${cost[m]:.2f} \\\\")
W = (lambda R, n, k: 12 * ((R.sum(axis=1) - k * (n + 1) / 2) ** 2).sum() / (k ** 2 * (n ** 3 - n)))(D92.rank(), *D92.shape)
cons = DGT.mean(axis=1)
tier_rows = []
for b, lab in [("compliance", "Tier 1: Compliance"), ("quality", "Tier 2: Writing quality"), ("deep", "Tier 3: Deep review")]:
    T = pd.DataFrame({m: gt_scores[m][b] for m in models})
    rhos = [spearmanr(T[m], Y).statistic for m in models]
    aucs = [auc(T[m].to_numpy(float)) for m in models]
    tier_rows.append(f"{lab} & {spearmanr(T.mean(axis=1), Y).statistic:.2f} & {min(rhos):.2f} to {max(rhos):.2f} & "
                     f"{auc(T.mean(axis=1).to_numpy(float)):.2f} & {min(aucs):.2f} to {max(aucs):.2f} \\\\")
tex = rf"""% Tables generated from the study data (paper_figures.py). Paste where needed.
\begin{{table*}}[!t]
\renewcommand{{\arraystretch}}{{1.2}}
\caption{{Model Scores on the 92 Dissertations and Agreement With the Author on the 20 Ground-Truth Papers}}
\label{{tab:models}}
\centering
\begin{{tabular}}{{@{{}}lrrrrrrr@{{}}}}
\toprule
Model & Mean deep score & Pass rate (60+) & $\rho$ with author & $\kappa$ pass/fail & Concerns caught & Feedback useful & Cost/paper \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{table}}[!t]
\renewcommand{{\arraystretch}}{{1.25}}
\caption{{Agreement of Each Rubric Tier With the Author's Holistic Grade (20 Papers)}}
\label{{tab:agreement}}
\centering
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
 & \multicolumn{{2}}{{c}}{{Spearman $\rho$}} & \multicolumn{{2}}{{c}}{{AUC, pass vs.\ fail}} \\
Rubric tier & Consensus & Range (8 models) & Consensus & Range \\
\midrule
{chr(10).join(tier_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
% Between-model agreement on the deep score: Kendall's W = {W:.2f} (8 models, {D92.shape[0]} papers).
"""
(OUT / "tables.tex").write_text(tex, encoding="utf-8")
print("figures:", ", ".join(p.name for p in sorted(FIG.glob("*.pdf"))))
print(f"tables.tex written; W = {W:.2f}")
print(tex)
