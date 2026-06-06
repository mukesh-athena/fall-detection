"""
feature_selection.py
====================
DIAGNOSTIC ONLY — shows which features are most discriminative.
Does NOT modify X_features.npy. Feature selection now happens
inside each LOSO fold in train.py (via SelectKBest).

This script is useful for understanding your data and writing reports,
but it is NOT a required step in the pipeline.

Run:
    python feature_selection.py

Previous behavior (REMOVED — caused data leakage):
    Old version ran RF importance across all folds, selected top 50%,
    and overwrote X_features.npy. This leaked test information into
    the feature selection decision because ALL participants (including
    future test participants) influenced which features were kept.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import ttest_ind
from feature_extractor import feature_names

DATA_DIR   = Path("data")
OUTPUT_DIR = Path("models")
OUTPUT_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────

print("Loading features...")
X      = np.load(DATA_DIR / "X_features.npy")
y      = np.load(DATA_DIR / "y_labels.npy")
groups = np.load(DATA_DIR / "groups.npy")
X      = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
names  = feature_names()

n_features = X.shape[1]
print(f"  X={X.shape}  Risk={int(y.sum())}  Non-Risk={int((y==0).sum())}")
print(f"  Features: {n_features}")

# ── 1. Univariate t-test (same as SelectKBest f_classif) ─────────────────────

print(f"\n{'=' * 65}")
print("UNIVARIATE ANALYSIS (t-test, Risk vs Non-Risk)")
print(f"{'=' * 65}")

risk_X   = X[y == 1]
norisk_X = X[y == 0]

results = []
for i in range(n_features):
    t_stat, p_val = ttest_ind(risk_X[:, i], norisk_X[:, i], equal_var=False)
    results.append({
        "feature":     names[i],
        "index":       i,
        "risk_mean":   float(risk_X[:, i].mean()),
        "norisk_mean": float(norisk_X[:, i].mean()),
        "abs_diff":    float(abs(risk_X[:, i].mean() - norisk_X[:, i].mean())),
        "t_stat":      float(t_stat),
        "p_value":     float(p_val),
    })

df = pd.DataFrame(results).sort_values("p_value")

print(f"\n  Top 20 features by statistical significance:")
print(f"  {'Rank':<5} {'Feature':<35} {'p-value':<12} {'t-stat':<10} "
      f"{'Risk mean':<12} {'Non-Risk mean'}")
print(f"  {'─'*5} {'─'*35} {'─'*12} {'─'*10} {'─'*12} {'─'*14}")

for rank, (_, row) in enumerate(df.head(20).iterrows(), 1):
    sig = "***" if row["p_value"] < 0.001 else "**" if row["p_value"] < 0.01 \
          else "*" if row["p_value"] < 0.05 else ""
    print(f"  {rank:<5} {row['feature']:<35} {row['p_value']:<12.6f} "
          f"{row['t_stat']:<10.3f} {row['risk_mean']:<12.4f} "
          f"{row['norisk_mean']:<14.4f} {sig}")

# ── 2. Features with zero variance (useless) ─────────────────────────────────

zero_var = [names[i] for i in range(n_features) if X[:, i].std() == 0]
if zero_var:
    print(f"\n  Zero-variance features (useless): {zero_var}")
else:
    print(f"\n  No zero-variance features found.")

# ── 3. Highly correlated pairs ──────────────────────────────────────────────

print(f"\n{'=' * 65}")
print("HIGHLY CORRELATED PAIRS (|r| > 0.95)")
print(f"{'=' * 65}")

corr = np.corrcoef(X, rowvar=False)
np.fill_diagonal(corr, 0)
corr = np.nan_to_num(corr)

pairs = []
for i in range(n_features):
    for j in range(i + 1, n_features):
        if abs(corr[i, j]) > 0.95:
            pairs.append((names[i], names[j], corr[i, j]))

pairs.sort(key=lambda x: -abs(x[2]))
if pairs:
    print(f"  Found {len(pairs)} highly correlated pairs:")
    for a, b, r in pairs[:15]:
        print(f"    {a:<30s} ↔ {b:<30s}  r={r:.3f}")
    if len(pairs) > 15:
        print(f"    ... and {len(pairs) - 15} more")
else:
    print("  No pairs with |r| > 0.95")

# ── 4. Recommendation ────────────────────────────────────────────────────────

n_significant = len(df[df["p_value"] < 0.05])
n_participants = len(np.unique(groups))
recommended_k  = min(max(3, n_participants // 7), 10)

print(f"\n{'=' * 65}")
print("RECOMMENDATION")
print(f"{'=' * 65}")
print(f"  Significant features (p<0.05) : {n_significant} / {n_features}")
print(f"  Participants                   : {n_participants}")
print(f"  Recommended K for SelectKBest  : {recommended_k}")
print(f"  (Rule of thumb: ~{n_participants}÷7 ≈ {n_participants//7} features max)")
print(f"\n  train.py now handles feature selection INSIDE each LOSO fold.")
print(f"  This script is for diagnostics only — no files are modified.")

# ── 5. Plot ──────────────────────────────────────────────────────────────────

top_n = min(20, n_features)
top_df = df.head(top_n)

fig, ax = plt.subplots(figsize=(10, 8))
colors = ["#E74C3C" if p < 0.05 else "#95A5A6" for p in top_df["p_value"]]
ax.barh(range(top_n),
        -np.log10(top_df["p_value"].values)[::-1],
        color=colors[::-1], alpha=0.85)
ax.set_yticks(range(top_n))
ax.set_yticklabels(top_df["feature"].values[::-1], fontsize=9)
ax.set_xlabel("-log10(p-value)")
ax.axvline(x=-np.log10(0.05), color="red", linestyle="--", alpha=0.5,
           label="p=0.05")
ax.set_title(f"Top {top_n} features by univariate significance (t-test)")
ax.legend()
plt.tight_layout()

path = OUTPUT_DIR / "feature_significance.png"
plt.savefig(path, dpi=150)
plt.close()
print(f"\n  Significance plot -> {path}")

# Save analysis as CSV for reference
df.to_csv(OUTPUT_DIR / "feature_analysis.csv", index=False)
print(f"  Full analysis    -> {OUTPUT_DIR / 'feature_analysis.csv'}")
print(f"\n{'=' * 65}")
