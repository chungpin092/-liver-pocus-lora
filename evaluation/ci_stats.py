"""95% confidence intervals and significance tests: generated vs real PubMedCLIP scores.

Usage: python ci_stats.py <generated.csv> <real.csv>   (both need a `clip_score` column)
"""
import csv
import sys

import numpy as np
from scipy import stats

gen = np.array([float(r["clip_score"]) for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))])
real = np.array([float(r["clip_score"]) for r in csv.DictReader(open(sys.argv[2], encoding="utf-8"))])


def ci(x):
    m, se = x.mean(), stats.sem(x)
    lo, hi = stats.t.interval(0.95, len(x) - 1, loc=m, scale=se)
    return m, lo, hi


for name, x in (("GEN ", gen), ("REAL", real)):
    m, lo, hi = ci(x)
    print(f"{name} N={len(x)} mean={m:.4f} 95%CI=[{lo:.4f}, {hi:.4f}]")

# 95% CI of the mean difference (Welch)
t, p = stats.ttest_ind(gen, real, equal_var=False)
d = gen.mean() - real.mean()
va, vb = gen.var(ddof=1) / len(gen), real.var(ddof=1) / len(real)
se = np.sqrt(va + vb)
df = (va + vb) ** 2 / (va ** 2 / (len(gen) - 1) + vb ** 2 / (len(real) - 1))
q = stats.t.ppf(0.975, df)
print(f"DIFF gen-real={d:.4f} 95%CI=[{d - q * se:.4f}, {d + q * se:.4f}] Welch t={t:.3f} df={df:.1f} p={p:.3e}")
u, pu = stats.mannwhitneyu(gen, real)
print(f"Mann-Whitney U p={pu:.3e}")
pooled = np.sqrt((gen.var(ddof=1) + real.var(ddof=1)) / 2)
print(f"Cohen d={d / pooled:.3f}")

# Share of generated images inside the real images' 95% range (2.5th-97.5th percentile)
lo, hi = np.percentile(real, [2.5, 97.5])
inside = ((gen >= lo) & (gen <= hi)).mean()
print(f"REAL 95% range=[{lo:.4f}, {hi:.4f}]  GEN inside={inside * 100:.1f}%  "
      f"below={(gen < lo).mean() * 100:.1f}%  above={(gen > hi).mean() * 100:.1f}%")
