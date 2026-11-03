"""Coarse (segment) agreement between the models' ranking and the author's grades on the 20 GT papers.
1. author's grades by the sampling fifth (models' consensus rank over all 92 study papers)
2. top-k / bottom-k overlap vs chance (hypergeometric)
3. AUC: does a model score the author's PASS papers above the author's FAIL papers?
4. extremes: author's 90+ vs <=40 papers
usage: python gt_segments.py REPO AGENT_CSV"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr

REPO, AG = Path(sys.argv[1]), Path(sys.argv[2])
GT = REPO / "results" / "ground_truth"
rng = np.random.default_rng(7)
s = pd.read_csv(GT / "sample.csv")
s["paper"] = s["pdf"].str.replace(r"\.pdf$", "", regex=True)
ga = pd.read_csv(GT / "grades_author.csv", dtype=str).fillna("")
ga["grade"] = pd.to_numeric(ga["grade_0_100"], errors="coerce")
ga = ga.dropna(subset=["grade"]).merge(s[["id", "paper"]], on="id")
ids = list(ga["id"])
id2paper = dict(zip(ga["id"], ga["paper"]))
Y = ga.set_index("id")["grade"].reindex(ids)
P = ga.set_index("id")["verdict_PASS_WARN_FAIL"].isin(["PASS", "WARN"]).reindex(ids)

all_deep = {}
for d in sorted((REPO / "results").glob("study_*")):
    if not (d / "review.xlsx").exists():
        continue
    book = pd.ExcelFile(d / "review.xlsx")
    mid = book.parse("Run accounting")["model_id"].dropna().iloc[0]
    sm = book.parse("Summary")
    sm["p"] = sm["paper"].str.replace(r"__[A-Za-z][\w.-]*$", "", regex=True)
    all_deep[mid] = sm.set_index("p")["deep"]
A92 = pd.concat(all_deep, axis=1)
models = list(A92.columns)
seven = [m for m in models if "haiku" not in m]          # the sample was drawn before Haiku finished
cons7 = A92[seven].rank(ascending=False).mean(axis=1).rank()  # consensus rank over all 92 (1 = best)
fifth = pd.Series({i: int(np.ceil(cons7[id2paper[i]] / len(cons7) * 5)) for i in ids})

print("=== 1. author's grades by the models' consensus fifth (1 = models' top fifth of 92)")
t = pd.DataFrame({"fifth": fifth, "author": Y, "pass": P})
g = t.groupby("fifth").agg(papers=("author", "size"), mean_grade=("author", "mean"), grades=("author", lambda v: sorted(v.astype(int), reverse=True)),
                           author_passes=("pass", "sum"))
g["papers (id: author grade)"] = t.groupby("fifth").apply(
    lambda d: ", ".join(f"{i}: {int(v)}" for i, v in d["author"].sort_values(ascending=False).items()))
print(g.to_string())
rho = spearmanr(t["fifth"], t["author"]).statistic
null = [spearmanr(t["fifth"], rng.permutation(t["author"])).statistic for _ in range(5000)]
print(f"Spearman(fifth, author grade) = {rho:.2f} (negative = agreement); permutation p (one-sided) = {np.mean(np.array(null) <= rho):.2f}")

scores = {m: pd.Series({i: A92[m].get(id2paper[i], np.nan) for i in ids}) for m in models}
scores["pipeline consensus"] = pd.DataFrame(scores).mean(axis=1)
scores["blind holistic agents"] = pd.read_csv(AG).set_index("id")["grade"].astype(float).reindex(ids)


def topk_overlap(x, k, top=True):
    a = set(Y.sort_values(ascending=not top).index[:k])
    b = set(x.sort_values(ascending=not top).index[:k])
    ov = len(a & b)
    p = hypergeom.sf(ov - 1, len(ids), k, k)          # P(overlap >= ov) by chance
    return ov, p


def auc(x):
    pos, neg = x[P], x[~P]
    return np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])


rows = []
top, bot = Y[Y >= 90].index, Y[Y <= 40].index
for name, x in scores.items():
    o5, p5 = topk_overlap(x, 5)
    b5, q5 = topk_overlap(x, 5, top=False)
    o10, p10 = topk_overlap(x, 10)
    ext = np.mean([(x[a] > x[b]) + 0.5 * (x[a] == x[b]) for a in top for b in bot])
    rows.append({"grader": name, "top-5 overlap (chance 1.25)": f"{o5}/5 (p={p5:.2f})",
                 "bottom-5 overlap": f"{b5}/5 (p={q5:.2f})", "top-10 overlap (chance 5)": f"{o10}/10 (p={p10:.2f})",
                 "AUC pass vs fail": round(auc(x), 2), "author's 90+ above author's <=40": f"{ext * 100:.0f}%"})
print("\n=== 2-4. segment agreement (chance: AUC 0.50, 'above' 50%)")
print(pd.DataFrame(rows).set_index("grader").to_string())

# permutation p for the consensus AUC
x = scores["pipeline consensus"]
obs = auc(x)
nullauc = []
for _ in range(5000):
    perm = pd.Series(rng.permutation(P.to_numpy()), index=ids)
    pos, neg = x[perm], x[~perm]
    nullauc.append(np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg]))
print(f"\npipeline consensus AUC {obs:.2f}; permutation p (one-sided) = {np.mean(np.array(nullauc) >= obs):.2f}")
