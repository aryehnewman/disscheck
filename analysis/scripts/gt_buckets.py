"""Which of the three scores (compliance, writing quality, deep) tracks the author's grades and pass/fail?
usage: python gt_buckets.py REPO"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(sys.argv[1])
GT = REPO / "results" / "ground_truth"
rng = np.random.default_rng(3)
s = pd.read_csv(GT / "sample.csv")
s["paper"] = s["pdf"].str.replace(r"\.pdf$", "", regex=True)
ga = pd.read_csv(GT / "grades_author.csv", dtype=str).fillna("")
ga["grade"] = pd.to_numeric(ga["grade_0_100"], errors="coerce")
ga = ga.dropna(subset=["grade"]).merge(s[["id", "paper"]], on="id")
ids = list(ga["id"])
id2paper = dict(zip(ga["id"], ga["paper"]))
Y = ga.set_index("id")["grade"].reindex(ids)
P = ga.set_index("id")["verdict_PASS_WARN_FAIL"].isin(["PASS", "WARN"]).reindex(ids)


def auc(x):
    pos, neg = x[P.to_numpy()], x[~P.to_numpy()]
    return np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])


S = {}
for d in sorted((REPO / "results").glob("study_*")):
    if not (d / "review.xlsx").exists():
        continue
    book = pd.ExcelFile(d / "review.xlsx")
    mid = book.parse("Run accounting")["model_id"].dropna().iloc[0]
    sm = book.parse("Summary")
    sm["p"] = sm["paper"].str.replace(r"__[A-Za-z][\w.-]*$", "", regex=True)
    sm = sm.set_index("p")
    S[mid] = pd.DataFrame({b: [sm[b].get(id2paper[i], np.nan) for i in ids] for b in ["compliance", "quality", "deep"]}, index=ids)
S["consensus (mean of 8)"] = sum(S.values()) / len(S)

rows = []
for m, t in S.items():
    for b in ["compliance", "quality", "deep"]:
        x = t[b].to_numpy(float)
        rows.append({"model": m, "score": b, "spearman vs author": spearmanr(x, Y).statistic, "AUC pass vs fail": auc(x)})
R = pd.DataFrame(rows)
print(f"{len(ids)} papers; author passes {int(P.sum())}, fails {int((~P).sum())}. AUC 0.5 = chance, 1.0 = perfect separation.\n")
print(R.pivot(index="model", columns="score", values="spearman vs author").round(2).rename(columns=lambda c: f"rho {c}").join(
      R.pivot(index="model", columns="score", values="AUC pass vs fail").round(2).rename(columns=lambda c: f"AUC {c}")).to_string())

x = S["consensus (mean of 8)"]["compliance"].to_numpy(float)
obs = auc(x)
null = []
for _ in range(5000):
    perm = rng.permutation(P.to_numpy())
    pos, neg = x[perm], x[~perm]
    null.append(np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg]))
print(f"\nconsensus compliance AUC {obs:.2f}; permutation p (one-sided) = {np.mean(np.array(null) >= obs):.3f}")
c = S["consensus (mean of 8)"]
print("\nconsensus compliance by the author's verdict:")
print(pd.DataFrame({"author": Y, "author pass": P, "compliance": c["compliance"].round(1), "quality": c["quality"].round(1),
                    "deep": c["deep"].round(1)}).sort_values("compliance", ascending=False).to_string())
