"""Sensitivity check: model-vs-author agreement on all ground-truth papers vs without the papers whose model
scores were shown (by name) before blinding was added. If exposure pulled the author's grades toward the
models, agreement would drop without them.
usage: python gt_sensitivity_exposed.py REPO ID [ID ...]      e.g. ... REPO GT04 GT05"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO, EXPOSED = Path(sys.argv[1]), set(sys.argv[2:])
GT = REPO / "results" / "ground_truth"
PASS_LINE = 60
s = pd.read_csv(GT / "sample.csv")
s["paper"] = s["pdf"].str.replace(r"\.pdf$", "", regex=True)
ga = pd.read_csv(GT / "grades_author.csv", dtype=str).fillna("")
ga["grade"] = pd.to_numeric(ga["grade_0_100"], errors="coerce")
ga = ga.dropna(subset=["grade"]).merge(s[["id", "paper"]], on="id")
id2paper = dict(zip(ga["id"], ga["paper"]))
Y = ga.set_index("id")["grade"]
P = ga.set_index("id")["verdict_PASS_WARN_FAIL"].isin(["PASS", "WARN"])

deep = {}
for d in sorted((REPO / "results").glob("study_*")):
    if not (d / "review.xlsx").exists():
        continue
    book = pd.ExcelFile(d / "review.xlsx")
    mid = book.parse("Run accounting")["model_id"].dropna().iloc[0]
    sm = book.parse("Summary")
    sm["p"] = sm["paper"].str.replace(r"__[A-Za-z][\w.-]*$", "", regex=True)
    deep[mid] = pd.Series({i: sm.set_index("p")["deep"].get(id2paper[i], np.nan) for i in Y.index})
D = pd.DataFrame(deep)
D["consensus (mean of models)"] = D.mean(axis=1)


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def stats(ids):
    out = {}
    for m in D.columns:
        x = D.loc[ids, m].dropna()
        out[m] = (spearmanr(x, Y[x.index]).statistic, kappa(P[x.index], x >= PASS_LINE))
    return out


all_ids = list(Y.index)
kept = [i for i in all_ids if i not in EXPOSED]
a, b = stats(all_ids), stats(kept)
t = pd.DataFrame({f"rho, all {len(all_ids)}": {m: v[0] for m, v in a.items()},
                  f"rho, without {len(EXPOSED)} ({len(kept)})": {m: v[0] for m, v in b.items()},
                  f"kappa, all {len(all_ids)}": {m: v[1] for m, v in a.items()},
                  f"kappa, without ({len(kept)})": {m: v[1] for m, v in b.items()}}).round(2)
print(f"Excluded: {', '.join(sorted(EXPOSED))}. The author passes {int(P[kept].sum())} of {len(kept)} kept papers "
      f"({int(P.sum())} of {len(all_ids)} in all).\n")
print(t.to_string())
diff = t.iloc[:, 1] - t.iloc[:, 0]
print(f"\nrho change without the exposed papers: median {diff.drop('consensus (mean of models)').median():+.2f} "
      f"(range {diff.min():+.2f} to {diff.max():+.2f}); exposure biasing the author toward the models would show as "
      "a drop.")
