"""Which rubric checks track the author's grades? For every deep/quality check: the Spearman correlation between
each model's grade on that check (mean per paper) and the author's grade over the graded GT papers, then the
median across models. Also each model's overall rank agreement and how compressed its scale is.
usage: python gt_check_alignment.py REPO"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(sys.argv[1])
GT = REPO / "results" / "ground_truth"
s = pd.read_csv(GT / "sample.csv")
s["paper"] = s["pdf"].str.replace(r"\.pdf$", "", regex=True)
g = pd.read_csv(GT / "grades_author.csv")
g["grade"] = pd.to_numeric(g["grade_0_100"], errors="coerce")
g = g.dropna(subset=["grade"]).merge(s[["id", "paper"]], on="id")
truth = g.set_index("paper")["grade"]
top, bottom = truth[truth >= 90].index, truth[truth <= 40].index

overall, per_check = [], {}
for d in sorted((REPO / "results").glob("study_*")):
    if not (d / "review.xlsx").exists():
        continue
    book = pd.ExcelFile(d / "review.xlsx")
    mid = book.parse("Run accounting")["model_id"].dropna().iloc[0]
    sm = book.parse("Summary")
    sm["p"] = sm["paper"].str.replace(r"__[A-Za-z][\w.-]*$", "", regex=True)
    deep = sm.set_index("p")["deep"].reindex(truth.index)
    overall.append({"model": mid, "spearman (deep vs author)": spearmanr(deep, truth, nan_policy="omit").statistic,
                    "mean on author's 90+ papers": deep[top].mean(), "mean on author's <=40 papers": deep[bottom].mean()})
    c = book.parse("All checks", keep_default_na=False)
    c = c[c["bucket"].isin(["deep", "quality"])].copy()
    c["grade"] = pd.to_numeric(c["grade"], errors="coerce")
    c["p"] = c["paper"].astype(str).map(lambda p: next((t for t in truth.index if t.startswith(p) or t == p), None))
    c = c.dropna(subset=["p", "grade"])
    m = c.groupby(["check", "p"])["grade"].mean().unstack()
    for chk, row in m.iterrows():
        x = row.reindex(truth.index)
        ok = x.notna()
        if ok.sum() >= max(8, len(truth) - 3):
            per_check.setdefault(chk, {})[mid] = spearmanr(x[ok], truth[ok]).statistic
o = pd.DataFrame(overall).set_index("model").sort_values("spearman (deep vs author)", ascending=False).round(2)
print(f"{len(truth)} graded papers; author's 90+: {len(top)}, <=40: {len(bottom)}")
print(o.to_string())
pc = pd.DataFrame(per_check).T
res = pd.DataFrame({"median rho across models": pc.median(axis=1), "models": pc.notna().sum(axis=1)}).sort_values(
    "median rho across models", ascending=False).round(2)
print("\nchecks that track the author best:")
print(res.head(10).to_string())
print("\nchecks that track the author worst:")
print(res.tail(10).to_string())
