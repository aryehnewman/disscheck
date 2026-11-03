"""Final ground-truth analysis on all graded papers (no paper names printed).
1. each model vs the author: rank, error, pass/fail (60+), with leave-one-out (LOO) calibrations
2. re-weighting test: LOO pick the K deep checks that track the author best, average them, calibrate
3. which checks track the author
4. feedback usefulness and "caught the main concern", and whether the two go together
usage: python gt_final_analysis.py REPO"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(sys.argv[1])
GT = REPO / "results" / "ground_truth"
PASS_LINE, K = 60, 5
pd.set_option("display.width", 220)

s = pd.read_csv(GT / "sample.csv")
s["paper"] = s["pdf"].str.replace(r"\.pdf$", "", regex=True)
ga = pd.read_csv(GT / "grades_author.csv", dtype=str).fillna("")
ga["grade"] = pd.to_numeric(ga["grade_0_100"], errors="coerce")
ga = ga.dropna(subset=["grade"]).merge(s[["id", "paper"]], on="id")
ids = list(ga["id"])
y = ga.set_index("id")["grade"]
apass = ga.set_index("id")["verdict_PASS_WARN_FAIL"].isin(["PASS", "WARN"])
id2paper = dict(zip(ga["id"], ga["paper"]))


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def evaluate(pred):
    p = pd.Series(pred).reindex(ids)
    mp = p >= PASS_LINE
    return {"spearman": spearmanr(p, y).statistic, "MAE": (p - y).abs().mean(),
            "pass/fail agree": int((mp == apass).sum()), "kappa": kappa(apass, mp)}


def loo_linear(x):
    # fit y = a + b x on the other papers, predict the held-out one
    out = {}
    for i in ids:
        tr = [j for j in ids if j != i]
        b, a = np.polyfit(x[tr], y[tr], 1)
        out[i] = a + b * x[i]
    return out


deep, feats, checks_by_model = {}, {}, {}
for d in sorted((REPO / "results").glob("study_*")):
    if not (d / "review.xlsx").exists():
        continue
    book = pd.ExcelFile(d / "review.xlsx")
    mid = book.parse("Run accounting")["model_id"].dropna().iloc[0]
    sm = book.parse("Summary")
    sm["p"] = sm["paper"].str.replace(r"__[A-Za-z][\w.-]*$", "", regex=True)
    deep[mid] = pd.Series({i: sm.set_index("p")["deep"].get(id2paper[i], np.nan) for i in ids})
    c = book.parse("All checks", keep_default_na=False)
    c["grade"] = pd.to_numeric(c["grade"], errors="coerce")
    c["verdict"] = c["verdict"].replace("WARNING", "WARN")
    c["id"] = c["paper"].astype(str).map(lambda p: next((i for i in ids if id2paper[i].startswith(p) or id2paper[i] == p), None))
    c = c.dropna(subset=["id"])
    checks_by_model[mid] = c
    dc = c[(c["bucket"] == "deep") & c["grade"].notna()]
    feats[mid] = dc.groupby(["id", "check"])["grade"].mean().unstack().reindex(ids)
models = sorted(deep)
D = pd.DataFrame(deep)
D["consensus (mean of 8)"] = D.mean(axis=1)
feats["consensus (mean of 8)"] = pd.concat([feats[m] for m in models]).groupby(level=0).mean().reindex(ids)

# 1 + 2: raw, LOO shift, LOO linear, LOO re-weighted (top-K checks) + linear
rows, chosen = [], {}
for m in list(models) + ["consensus (mean of 8)"]:
    x = D[m]
    shift = {i: x[i] + (y.drop(i) - x.drop(i)).mean() for i in ids}
    F = feats[m]
    rw_raw, picks = {}, []
    for i in ids:
        tr = [j for j in ids if j != i]
        rho = {ck: spearmanr(F.loc[tr, ck], y[tr], nan_policy="omit").statistic
               for ck in F.columns if F.loc[tr, ck].notna().sum() >= 12}
        top = sorted((k for k in rho if pd.notna(rho[k])), key=lambda k: -rho[k])[:K]
        picks += top
        Ft = F[top].fillna(F.loc[tr, top].mean())
        rw_raw[i] = Ft.mean(axis=1)            # the score of every paper under this fold's weights
    # calibrate each fold's re-weighted score linearly on that fold's training papers
    rw = {}
    for i in ids:
        tr = [j for j in ids if j != i]
        b, a = np.polyfit(rw_raw[i][tr], y[tr], 1)
        rw[i] = a + b * rw_raw[i][i]
    chosen[m] = pd.Series(picks).value_counts().head(6)
    for name, pred in [("raw deep score", x.to_dict()), ("+ shift (LOO)", shift),
                       ("+ slope & shift (LOO)", loo_linear(x)), (f"re-weighted top-{K} checks (LOO)", rw)]:
        rows.append({"model": m, "method": name, **evaluate(pred)})
R = pd.DataFrame(rows)
print(f"=== 1-2. Each model vs the author on {len(ids)} papers (author passes {int(apass.sum())}, fails {int((~apass).sum())}; pass = {PASS_LINE}+)")
for meth in R["method"].unique():
    t = R[R["method"] == meth].set_index("model").drop(columns="method").round(2).sort_values("spearman", ascending=False)
    print(f"\n-- {meth}")
    print(t.to_string())
print("\nchecks picked most often by the re-weighting (out of 20 folds x 5):")
for m in ["consensus (mean of 8)"] + models:
    print(f"  {m:26s} " + ", ".join(f"{k} ({v})" for k, v in chosen[m].items()))

top, bottom = y[y >= 90].index, y[y <= 40].index
comp = pd.DataFrame({"author": [y[top].mean(), y[bottom].mean()]}, index=["author's 90+ papers", "author's <=40 papers"])
for m in models:
    comp[m] = [D.loc[top, m].mean(), D.loc[bottom, m].mean()]
print(f"\n=== compression: mean deep score on the author's best ({len(top)}) and worst ({len(bottom)}) papers")
print(comp.T.round(1).assign(gap=lambda t: (t.iloc[:, 0] - t.iloc[:, 1]).round(1)).to_string())

# 3: which checks track the author (median over models of per-model Spearman)
pc = {}
for m in models:
    F = feats[m]
    for ck in F.columns:
        if F[ck].notna().sum() >= 15:
            pc.setdefault(ck, {})[m] = spearmanr(F[ck], y, nan_policy="omit").statistic
pc = pd.DataFrame(pc).T
al = pd.DataFrame({"median rho": pc.median(axis=1), "min": pc.min(axis=1), "max": pc.max(axis=1)}).sort_values("median rho", ascending=False).round(2)
print("\n=== 3. deep checks: how well each tracks the author's grade (Spearman, over models)")
print(al.to_string())

# 4: usefulness, concerns caught, and whether they go together
key = pd.read_csv(GT / "reports_key.csv")
U = []
for _, r in ga.iterrows():
    for L in "ABCDEFGH":
        v = r.get(f"useful_{L}", "").strip().lower()
        k = key[(key["id"] == r["id"]) & (key["reviewer"] == L)]
        if v and len(k):
            U.append({"id": r["id"], "model": k["model"].iloc[0], "rating": v})
U = pd.DataFrame(U)
U["score"] = U["rating"].map({"useful": 2, "partly useful": 1, "not useful": 0})
ut = pd.crosstab(U["model"], U["rating"]).reindex(columns=["useful", "partly useful", "not useful"], fill_value=0)
ut["papers"] = ut.sum(axis=1)
ut["useful %"] = (ut["useful"] / ut["papers"] * 100).round(0)
U["author verdict"] = U["id"].map(lambda i: "pass" if apass[i] else "fail")
print("\n=== 4a. usefulness per model (overall rating per paper)")
print(ut.sort_values("useful %", ascending=False).to_string())
print("\nuseful % by the author's verdict on the paper:")
print((U.assign(u=U["rating"] == "useful").pivot_table(index="model", columns="author verdict", values="u", aggfunc="mean") * 100).round(0).to_string())

mc = pd.read_csv(GT / "main_concerns.csv").fillna("")
CC = []
for m in models:
    c = checks_by_model[m]
    c = c[c["bucket"].isin(["deep", "quality"])]
    for _, r in mc.iterrows():
        chks = [x.strip() for x in r["related_checks"].split(";") if x.strip()]
        v = c[(c["id"] == r["id"]) & c["check"].isin(chks)]["verdict"]
        CC.append({"model": m, "id": r["id"], "result": "caught" if (v == "FAIL").any() else "raised" if (v == "WARN").any() else "missed"})
CC = pd.DataFrame(CC)
ct = pd.crosstab(CC["model"], CC["result"]).reindex(columns=["caught", "raised", "missed"], fill_value=0)
ct["caught %"] = (ct["caught"] / ct.sum(axis=1) * 100).round(0)
print(f"\n=== 4b. main concerns ({len(mc)} on {mc['id'].nunique()} papers): caught (FAIL) / raised (WARN) / missed")
print(ct.sort_values("caught %", ascending=False).to_string())

share = CC.assign(c=CC["result"] == "caught").groupby(["id", "model"])["c"].mean().rename("share caught").reset_index()
J = U.merge(share, on=["id", "model"])
print(f"\n=== 4c. do caught concerns and useful feedback go together? ({len(J)} paper x model pairs)")
print(f"Spearman(share of the paper's concerns caught, usefulness 0-2) = {spearmanr(J['share caught'], J['score']).statistic:.2f}")
print("useful % when the model caught all / some / none of the paper's concerns:")
J["caught"] = pd.cut(J["share caught"], [-0.01, 0.0, 0.999, 1.0], labels=["none", "some", "all"])
print((J.groupby("caught", observed=True)["rating"].apply(lambda r: (r == "useful").mean() * 100).round(0)).to_string())
pp = U.groupby("id")["score"].mean()
gap = (D[models].median(axis=1) - y).abs()
print(f"per paper: Spearman(mean usefulness, |author - median model deep score|) = {spearmanr(pp, gap.reindex(pp.index)).statistic:.2f}")
