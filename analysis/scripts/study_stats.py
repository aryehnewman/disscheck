"""Between-model statistics on the 92-paper study set (8 models) and cost per model, for the results summary.
usage: python study_stats.py REPO"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(sys.argv[1])
deep, comp, qual, cost, papers = {}, {}, {}, {}, {}
for d in sorted((REPO / "results").glob("study_*")):
    if not (d / "review.xlsx").exists():
        continue
    book = pd.ExcelFile(d / "review.xlsx")
    acct = book.parse("Run accounting")
    mid = acct["model_id"].dropna().iloc[0]
    acct = acct[acct["paper"] != "TOTAL"]
    cost[mid] = acct["cost USD"].sum()
    sm = book.parse("Summary")
    sm["p"] = sm["paper"].str.replace(r"__[A-Za-z][\w.-]*$", "", regex=True)
    sm = sm.set_index("p")
    deep[mid], comp[mid], qual[mid] = sm["deep"], sm["compliance"], sm["quality"]
    papers[mid] = len(sm)
D = pd.DataFrame(deep).dropna()
n, k = D.shape
R = D.rank()
W = 12 * ((R.sum(axis=1) - k * (n + 1) / 2) ** 2).sum() / (k ** 2 * (n ** 3 - n))
pr = [spearmanr(D[a], D[b]).statistic for a, b in itertools.combinations(D.columns, 2)]


def band(x):
    return np.where(x >= 70, "PASS", np.where(x >= 60, "WARN", "FAIL"))


same = [np.mean(band(D[a]) == band(D[b])) * 100 for a, b in itertools.combinations(D.columns, 2)]
pf = [np.mean((D[a] >= 60) == (D[b] >= 60)) * 100 for a, b in itertools.combinations(D.columns, 2)]
print(f"papers scored by all {k} models: {n}")
print(f"Kendall's W (deep) = {W:.2f}; pairwise Spearman median {np.median(pr):.2f} (range {min(pr):.2f}-{max(pr):.2f})")
print(f"same 3-band verdict: median {np.median(same):.0f}% (range {min(same):.0f}-{max(same):.0f}); "
      f"same pass/fail at 60: median {np.median(pf):.0f}% (range {min(pf):.0f}-{max(pf):.0f})")
t = pd.DataFrame({"papers": papers, "cost $": pd.Series(cost).round(2),
                  "deep mean": D.mean().round(1), "deep sd": D.std().round(1),
                  "pass % (60+)": (D >= 60).mean().mul(100).round(0), "PASS band % (70+)": (D >= 70).mean().mul(100).round(0),
                  "compliance mean": pd.DataFrame(comp).mean().round(1), "quality mean": pd.DataFrame(qual).mean().round(1)})
t["cost per paper $"] = (t["cost $"] / t["papers"]).round(2)
print(t.sort_values("deep mean", ascending=False).to_string())
print(f"total cost {t['cost $'].sum():.2f}")
cons = D.mean(axis=1)
print(f"consensus deep: pass 60+ {(cons >= 60).mean() * 100:.0f}%, PASS 70+ {(cons >= 70).mean() * 100:.0f}%")
