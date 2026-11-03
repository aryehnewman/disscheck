"""Blind holistic agent grades vs the author and vs the 8 pipeline models (deep score), on the GT papers.
usage: python gt_compare_holistic.py REPO AGENT_CSV"""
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
id2paper = dict(zip(ga["id"], ga["paper"]))
author = ga.set_index("id")["grade"]
apass = ga.set_index("id")["verdict_PASS_WARN_FAIL"].isin(["PASS", "WARN"])
agent = pd.read_csv(AG).set_index("id")["grade"].astype(float)
ids = [i for i in author.index if i in agent.index]

deep = {}
for d in sorted((REPO / "results").glob("study_*")):
    if not (d / "review.xlsx").exists():
        continue
    book = pd.ExcelFile(d / "review.xlsx")
    mid = book.parse("Run accounting")["model_id"].dropna().iloc[0]
    sm = book.parse("Summary")
    sm["p"] = sm["paper"].str.replace(r"__[A-Za-z][\w.-]*$", "", regex=True)
    deep[mid] = pd.Series({i: sm.set_index("p")["deep"].get(id2paper[i], np.nan) for i in ids})
D = pd.DataFrame(deep)
D["pipeline consensus"] = D.mean(axis=1)


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def compare(x, y, ypass):
    xp = x >= PASS_LINE
    return {"spearman": spearmanr(x, y).statistic, "mean |diff|": (x - y).abs().mean(),
            "pass/fail agree": f"{int((xp == ypass).sum())}/{len(x)}", "kappa": kappa(ypass, xp)}


A, Y, P = agent[ids], author[ids], apass[ids]
cons = D.loc[ids, "pipeline consensus"]
rows = {"blind agent vs AUTHOR": compare(A, Y, P),
        "blind agent vs PIPELINE consensus": compare(A, cons, cons >= PASS_LINE),
        "pipeline consensus vs AUTHOR (baseline)": compare(cons, Y, P)}
print(f"{len(ids)} papers\n")
print(pd.DataFrame(rows).T.round(2).to_string())
per_model = pd.Series({m: spearmanr(A, D.loc[ids, m]).statistic for m in deep}).sort_values(ascending=False).round(2)
print("\nSpearman, blind agent vs each pipeline model's deep score:")
print(per_model.to_string())
print(f"median {per_model.median():.2f}")
top, bot = Y[Y >= 90].index, Y[Y <= 40].index
print(f"\nmean grade on the author's 90+ papers ({len(top)}) vs <=40 papers ({len(bot)}):")
print(pd.DataFrame({"author": [Y[top].mean(), Y[bot].mean()], "blind agent": [A[top].mean(), A[bot].mean()],
                    "pipeline consensus": [cons[top].mean(), cons[bot].mean()]},
                   index=["author's 90+", "author's <=40"]).round(1).to_string())
print(f"\nblind agent: mean {A.mean():.1f}, range {A.min():.0f}-{A.max():.0f}, passes {(A >= PASS_LINE).sum()}/{len(A)}; "
      f"author passes {P.sum()}/{len(P)}; pipeline consensus passes {(cons >= PASS_LINE).sum()}/{len(cons)}")
print("\nper paper (sorted by the author's grade):")
t = pd.DataFrame({"author": Y, "blind agent": A, "pipeline consensus": cons.round(0)}).sort_values("author", ascending=False)
print(t.to_string())
