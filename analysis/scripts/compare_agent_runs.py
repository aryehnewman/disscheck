"""Run 1 (blind holistic brief) vs run 2 (the skill's committee-reviewer brief) on the same 20 papers.
usage: python compare_agent_runs.py RUN1_CSV RUN2_CSV"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

a = pd.read_csv(sys.argv[1]).set_index("id")["grade"].astype(float)
b = pd.read_csv(sys.argv[2]).set_index("id")["grade"].astype(float)
ids = sorted(set(a.index) & set(b.index))
a, b = a[ids], b[ids]


def band(x):
    return np.where(x >= 70, "PASS", np.where(x >= 60, "WARN", "FAIL"))


print(f"{len(ids)} papers")
print(f"Spearman run1 vs run2: {spearmanr(a, b).statistic:.2f}; Pearson {np.corrcoef(a, b)[0, 1]:.2f}")
print(f"mean |diff| {np.abs(a - b).mean():.1f} points; max {np.abs(a - b).max():.0f}; mean run1 {a.mean():.1f}, run2 {b.mean():.1f}")
print(f"same 3-band verdict {np.mean(band(a) == band(b)) * 100:.0f}%; same pass/fail (60+) {np.mean((a >= 60) == (b >= 60)) * 100:.0f}%")
X = np.c_[a, b]
n, k = X.shape
gm = X.mean()
ssr = k * ((X.mean(1) - gm) ** 2).sum()
ssc = n * ((X.mean(0) - gm) ** 2).sum()
sse = ((X - gm) ** 2).sum() - ssr - ssc
msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
print(f"ICC(2,1) absolute agreement = {(msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n):.2f}")
print(pd.DataFrame({"run1": a, "run2 (skill)": b, "diff": b - a}).to_string())
