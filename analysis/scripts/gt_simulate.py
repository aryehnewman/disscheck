"""How close to the author's grades can re-scoring the saved model outputs get? (no API calls, no names printed)
Every method is scored leave-one-out (LOO): anything fitted -- weights, check selection, ridge penalty,
calibration -- is fitted on the other 19 papers only. Then:
  * an in-sample ceiling (fit on all 20) shows how much fitting flatters itself;
  * a permutation test re-runs the WHOLE search on shuffled grades, so picking the best of many
    methods is judged against how good the best of many methods looks by chance.
usage: python gt_simulate.py REPO [N_PERMUTATIONS]"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
REPO = Path(sys.argv[1])
NPERM = int(sys.argv[2]) if len(sys.argv) > 2 else 100
GT = REPO / "results" / "ground_truth"
PASS_LINE = 60
ALPHAS = [1.0, 10.0, 100.0, 1000.0]
rng = np.random.default_rng(20261027)

s = pd.read_csv(GT / "sample.csv")
s["paper"] = s["pdf"].str.replace(r"\.pdf$", "", regex=True)
ga = pd.read_csv(GT / "grades_author.csv", dtype=str).fillna("")
ga["grade"] = pd.to_numeric(ga["grade_0_100"], errors="coerce")
ga = ga.dropna(subset=["grade"]).merge(s[["id", "paper"]], on="id")
ids = list(ga["id"])
id2paper = dict(zip(ga["id"], ga["paper"]))
Y = ga.set_index("id")["grade"].reindex(ids).to_numpy(float)
APASS = ga.set_index("id")["verdict_PASS_WARN_FAIL"].isin(["PASS", "WARN"]).reindex(ids).to_numpy()
n = len(ids)


def match(p):
    return next((i for i in ids if id2paper[i].startswith(str(p)) or id2paper[i] == str(p)), None)


# ---------- features per model ----------
SIG = ["Practical Utility", "Contribution Significance", "Problem Prioritization", "Field Alignment", "Novelty vs Prior Work"]
VALIDITY = ["Rival Explanations", "Internal Validity", "Statistical Soundness", "Generalizability", "Construct Validity",
            "Sample Adequacy", "Analytical Depth"]
deep, checks = {}, {}
for d in sorted((REPO / "results").glob("study_*")):
    if not (d / "review.xlsx").exists():
        continue
    book = pd.ExcelFile(d / "review.xlsx")
    mid = book.parse("Run accounting")["model_id"].dropna().iloc[0]
    sm = book.parse("Summary")
    sm["id"] = sm["paper"].str.replace(r"__[A-Za-z][\w.-]*$", "", regex=True).map(match)
    sm = sm.dropna(subset=["id"]).set_index("id")
    deep[mid] = sm[["compliance", "quality", "deep"]].reindex(ids)
    c = book.parse("All checks", keep_default_na=False)
    c["grade"] = pd.to_numeric(c["grade"], errors="coerce")
    c["id"] = c["paper"].astype(str).map(match)
    c = c.dropna(subset=["id", "grade"])
    c = c[c["bucket"].isin(["deep", "quality"])]
    checks[mid] = c.groupby(["id", "check"])["grade"].mean().unstack().reindex(ids)
models = sorted(deep)
STRONG = [m for m in models if any(k in m for k in ("opus", "sol", "deepseek"))]
checks["consensus"] = pd.concat([checks[m] for m in models]).groupby(level=0).mean().reindex(ids)
deep["consensus"] = pd.concat([deep[m] for m in models]).groupby(level=0).mean().reindex(ids)

# paper facts (no LLM): length, citations, figures, design
pf = pd.read_csv(REPO / "corpus" / "paper_features.csv")
pf["id"] = pf["paper"].map(match)
pf = pf.dropna(subset=["id"]).drop_duplicates("id").set_index("id")
PFC = [c for c in ["in-text citations", "citations per 1k words", "words (Ch1-5)", "figures", "tables"] if c in pf]
P = pf[PFC].reindex(ids)
meta = REPO / "corpus" / "proquest_metadata.csv"
if meta.exists():
    m_ = pd.read_csv(meta).dropna(subset=["paper"])
    m_["id"] = m_["paper"].map(match)
    m_ = m_.dropna(subset=["id"]).drop_duplicates("id").set_index("id")
    if "design" in m_:
        dz = pd.get_dummies(m_["design"].fillna("unknown").astype(str).str.lower()).astype(float).reindex(ids)
        P = P.join(dz)


# ---------- methods: each returns LOO predictions for y ----------
def zfit(Xtr):
    mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    return mu, sd


def ztr(X, mu, sd):
    Z = (X - mu) / sd
    Z[~np.isfinite(Z)] = 0.0
    return Z


def ridge_fit(X, y, a):
    Xc = np.c_[np.ones(len(X)), X]
    I = np.eye(Xc.shape[1]); I[0, 0] = 0
    return np.linalg.solve(Xc.T @ Xc + a * I, Xc.T @ y)


def ridge_pred(w, X):
    return np.c_[np.ones(len(X)), X] @ w


def loo_ridge(X, y, alphas=ALPHAS):
    X = np.asarray(X, float)
    out = np.zeros(n)
    for i in range(n):
        tr = np.r_[0:i, i + 1:n]
        mu, sd = zfit(X[tr])
        Ztr, Zte = ztr(X[tr], mu, sd), ztr(X[i:i + 1], mu, sd)
        best, besterr = alphas[0], np.inf          # inner LOO for the penalty
        for a in alphas:
            err = 0.0
            for j in range(len(tr)):
                t2 = np.r_[0:j, j + 1:len(tr)]
                w = ridge_fit(Ztr[t2], y[tr][t2], a)
                err += (ridge_pred(w, Ztr[j:j + 1])[0] - y[tr][j]) ** 2
            if err < besterr:
                best, besterr = a, err
        out[i] = ridge_pred(ridge_fit(Ztr, y[tr], best), Zte)[0]
    return out


def loo_linear(x, y):
    x = np.asarray(x, float)
    out = np.zeros(n)
    for i in range(n):
        tr = np.r_[0:i, i + 1:n]
        ok = np.isfinite(x[tr])
        b, a = np.polyfit(x[tr][ok], y[tr][ok], 1)
        out[i] = a + b * (x[i] if np.isfinite(x[i]) else np.nanmean(x[tr]))
    return out


def loo_topk(F, y, k):
    F = np.asarray(F, float)
    out = np.zeros(n)
    for i in range(n):
        tr = np.r_[0:i, i + 1:n]
        rho = []
        for j in range(F.shape[1]):
            ok = np.isfinite(F[tr, j])
            rho.append(spearmanr(F[tr, j][ok], y[tr][ok]).statistic if ok.sum() >= 12 else -9)
        top = np.argsort(rho)[::-1][:k]
        mu = np.nanmean(F[tr][:, top], 0)
        G = np.where(np.isfinite(F[:, top]), F[:, top], mu)
        sc = G.mean(1)
        b, a = np.polyfit(sc[tr], y[tr], 1)
        out[i] = a + b * sc[i]
    return out


def subscore(F, cols):
    cols = [c for c in cols if c in F.columns]
    return F[cols].mean(axis=1).to_numpy(float)


def all_methods(y):
    res = {}
    for m in models + ["consensus"]:
        F = checks[m]
        res[(m, "current deep score")] = deep[m]["deep"].to_numpy(float)
        res[(m, "significance checks only")] = loo_linear(subscore(F, SIG), y)
        res[(m, "deep minus validity checks")] = loo_linear(subscore(F[[c for c in F.columns if c not in VALIDITY]], list(F.columns)), y)
        res[(m, "best 5 checks (picked LOO)")] = loo_topk(F, y, 5)
        res[(m, "ridge on all checks")] = loo_ridge(F.to_numpy(float), y)
    strong = pd.concat([checks[m].add_prefix(m[:6] + ":") for m in STRONG], axis=1)
    res[("Opus+Sol+DeepSeek", "ridge on all checks")] = loo_ridge(strong.to_numpy(float), y)
    res[("consensus", "ridge on checks + paper facts")] = loo_ridge(pd.concat([checks["consensus"], P], axis=1).to_numpy(float), y)
    res[("no LLM", "paper facts only (ridge)")] = loo_ridge(P.to_numpy(float), y)
    return res


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def score(pred, y=Y, apass=APASS):
    pred = np.asarray(pred, float)
    mp = pred >= PASS_LINE
    return {"spearman": spearmanr(pred, y).statistic, "MAE": np.abs(pred - y).mean(),
            "within 10": (np.abs(pred - y) <= 10).mean() * 100, "pass/fail agree": int((mp == apass).sum()),
            "kappa": kappa(apass, mp)}


res = all_methods(Y)
T = pd.DataFrame({k: score(v) for k, v in res.items()}).T
T.index.names = ["model", "method"]
T = T.round(2)
print(f"{n} papers; author passes {APASS.sum()}, fails {(~APASS).sum()}. Leave-one-out results.\n")
for meth in T.index.get_level_values(1).unique():
    t = T.xs(meth, level=1).sort_values("spearman", ascending=False)
    print(f"-- {meth}")
    print(t.head(4).to_string())
    print()
best = T["spearman"].astype(float).idxmax()
print(f"BEST (by LOO Spearman): {best} -> {T.loc[best].to_dict()}")

# bootstrap CI for the best method's LOO Spearman
bp = np.asarray(res[best], float)
bs = [spearmanr(bp[ix], Y[ix]).statistic for ix in (rng.integers(0, n, n) for _ in range(2000))]
print(f"  95% bootstrap interval for its Spearman: {np.nanpercentile(bs, 2.5):.2f} to {np.nanpercentile(bs, 97.5):.2f}")

# in-sample ceiling: ridge on consensus checks fitted on all 20 (what over-fitting would claim)
F = checks["consensus"].to_numpy(float)
mu, sd = zfit(F)
w = ridge_fit(ztr(F, mu, sd), Y, 1.0)
ins = ridge_pred(w, ztr(F, mu, sd))
print(f"\nIN-SAMPLE ceiling (consensus ridge fitted on all {n}, light penalty): {score(ins)}")

# permutation test of the whole search
obs = float(T["spearman"].astype(float).max())
null = []
for b in range(NPERM):
    yp = rng.permutation(Y)
    r = all_methods(yp)
    null.append(max(spearmanr(np.asarray(v, float), yp).statistic for v in r.values()))
    if (b + 1) % 10 == 0:
        print(f"  permutations {b + 1}/{NPERM}", flush=True)
null = np.array(null)
if len(null):
    print(f"\nPERMUTATION TEST: best LOO Spearman {obs:.2f}; on shuffled grades the best method reaches "
      f"{np.median(null):.2f} (median), {np.percentile(null, 95):.2f} (95th pct). "
      f"p = {(1 + (null >= obs).sum()) / (1 + len(null)):.2f}")
