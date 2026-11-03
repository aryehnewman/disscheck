"""Rank-based scoring: map each model's percentile (within its own 92 study-paper scores) onto the author's
grade distribution, leave-one-out (the author's quantiles come from the other 19 papers). Same for the blind
holistic agents (percentile within their 20 grades). Compared with the raw scores.
usage: python gt_rank_mapping.py REPO AGENT_CSV"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO, AG = Path(sys.argv[1]), Path(sys.argv[2])
GT = REPO / "results" / "ground_truth"
PASS_LINE = 60
s = pd.read_csv(GT / "sample.csv")
s["paper"] = s["pdf"].str.replace(r"\.pdf$", "", regex=True)
ga = pd.read_csv(GT / "grades_author.csv", dtype=str).fillna("")
ga["grade"] = pd.to_numeric(ga["grade_0_100"], errors="coerce")
ga = ga.dropna(subset=["grade"]).merge(s[["id", "paper"]], on="id")
ids = list(ga["id"])
id2paper = dict(zip(ga["id"], ga["paper"]))
Y = ga.set_index("id")["grade"].reindex(ids)
P = ga.set_index("id")["verdict_PASS_WARN_FAIL"].isin(["PASS", "WARN"]).reindex(ids)


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def metrics(pred):
    pred = pd.Series(pred).reindex(ids).astype(float)
    mp = pred >= PASS_LINE
    return {"spearman": spearmanr(pred, Y).statistic, "MAE": (pred - Y).abs().mean(),
            "within 10": (np.abs(pred - Y) <= 10).mean() * 100, "pass/fail": f"{int((mp == P).sum())}/{len(ids)}",
            "kappa": kappa(P, mp)}


def rank_map(score_of, population):
    # score_of: {id: score}; population: scores defining the model's own distribution
    pop = np.sort(np.asarray(population, float))
    out = {}
    for i in ids:
        pct = (np.searchsorted(pop, score_of[i], side="left") + np.searchsorted(pop, score_of[i], side="right")) / 2 / len(pop)
        train = Y.drop(i).to_numpy()
        out[i] = float(np.quantile(train, min(max(pct, 0.0), 1.0)))
    return out


rows = {}
allscores = {}
for d in sorted((REPO / "results").glob("study_*")):
    if not (d / "review.xlsx").exists():
        continue
    book = pd.ExcelFile(d / "review.xlsx")
    mid = book.parse("Run accounting")["model_id"].dropna().iloc[0]
    sm = book.parse("Summary")
    sm["p"] = sm["paper"].str.replace(r"__[A-Za-z][\w.-]*$", "", regex=True)
    deep = sm.set_index("p")["deep"]
    allscores[mid] = deep
    sc = {i: deep.get(id2paper[i], np.nan) for i in ids}
    rows[(mid, "raw score")] = metrics(sc)
    rows[(mid, "rank mapped to author's scale")] = metrics(rank_map(sc, deep.dropna()))
cons_all = pd.concat(allscores, axis=1).mean(axis=1)
sc = {i: cons_all.get(id2paper[i], np.nan) for i in ids}
rows[("pipeline consensus", "raw score")] = metrics(sc)
rows[("pipeline consensus", "rank mapped to author's scale")] = metrics(rank_map(sc, cons_all.dropna()))
ag = pd.read_csv(AG).set_index("id")["grade"].astype(float)
sc = {i: ag[i] for i in ids}
rows[("blind holistic agents", "raw score")] = metrics(sc)
loo = {}
for i in ids:                       # agents: percentile among the other 19 agent grades
    others = ag.drop(i).to_numpy()
    pct = ((others < ag[i]).sum() + 0.5 * (others == ag[i]).sum()) / len(others)
    loo[i] = float(np.quantile(Y.drop(i).to_numpy(), pct))
rows[("blind holistic agents", "rank mapped to author's scale")] = metrics(loo)
T = pd.DataFrame(rows).T
T.index.names = ["grader", "method"]
for c in ["spearman", "MAE", "within 10", "kappa"]:
    T[c] = T[c].astype(float).round(2)
print(f"{len(ids)} papers; author passes {int(P.sum())}/{len(ids)}\n")
print(T.sort_values(["method", "kappa"], ascending=[True, False]).to_string())
