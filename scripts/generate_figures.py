#!/usr/bin/env python3
"""
Generate all paper figures for ML-based PPA predictor paper.
Run: python3 generate_figures.py sweep_clean.csv
Outputs: fig1_passrate_heatmap.pdf, fig2_feat_importance_clf.pdf, etc.
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold, train_test_split
from sklearn.metrics import (confusion_matrix, classification_report,
                              mean_absolute_error, r2_score, mean_squared_error)
import warnings
warnings.filterwarnings("ignore")

# ── style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})
PALETTE = ["#2196F3", "#F44336", "#4CAF50", "#FF9800"]
DESIGN_COLORS = {"spm": "#2196F3", "picorv32": "#F44336", "ai_accel": "#4CAF50"}

def save(fig, name):
    fig.savefig(name, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}")

# ── load ───────────────────────────────────────────────────────────────────
path = sys.argv[1] if len(sys.argv) > 1 else "sweep_clean.csv"
df = pd.read_csv(path)
for d in ["spm", "picorv32", "ai_accel"]:
    df[f"design_{d}"] = (df["design"] == d).astype(int)

INPUT_COLS   = ["clock_period", "freq_mhz", "core_util", "density", "synth_strategy"]
FEAT_OHE     = INPUT_COLS + ["design_spm", "design_picorv32", "design_ai_accel"]
FEAT_NO_D    = INPUT_COLS

# ══════════════════════════════════════════════════════════════════════════
# FIG 1 — Pass-rate heatmap (design × clock_period)
# ══════════════════════════════════════════════════════════════════════════
print("Fig 1: Pass-rate heatmap")
pivot = df.groupby(["design", "clock_period"])["feasible"].mean().unstack(level=0) * 100
pivot = pivot[["spm", "picorv32", "ai_accel"]]
pivot.columns = ["SPM", "PicoRV32", "ai_accel"]

fig, ax = plt.subplots(figsize=(7, 4))
sns.heatmap(pivot, annot=True, fmt=".0f", cmap="RdYlGn",
            vmin=0, vmax=100, linewidths=0.5, linecolor="white",
            cbar_kws={"label": "Pass Rate (%)"},
            ax=ax, annot_kws={"size": 11})
ax.set_xlabel("Design")
ax.set_ylabel("Clock Period (ns)")
ax.set_title("Fig. 1: Feasibility Pass Rate (%) Across Designs and Clock Periods")
save(fig, "fig1_passrate_heatmap.pdf")

# ══════════════════════════════════════════════════════════════════════════
# FIG 2 — Stage 1 Feature Importance (Classifier)
# ══════════════════════════════════════════════════════════════════════════
print("Fig 2: Feature importance (classifier)")
X_all = df[FEAT_OHE].fillna(0)
y_all = df["feasible"]
clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
clf.fit(X_all, y_all)

feat_labels = {
    "density":         "PL Density",
    "core_util":       "FP Core Util",
    "design_spm":      "Design: SPM",
    "design_picorv32": "Design: PicoRV32",
    "clock_period":    "Clock Period",
    "freq_mhz":        "Frequency",
    "synth_strategy":  "Synth Strategy",
    "design_ai_accel": "Design: ai_accel",
}
fi_clf = pd.Series(clf.feature_importances_, index=FEAT_OHE).sort_values(ascending=True)
fi_clf.index = [feat_labels.get(i, i) for i in fi_clf.index]

fig, ax = plt.subplots(figsize=(7, 4))
colors = ["#2196F3" if "Design" not in l else "#FF9800" for l in fi_clf.index]
bars = ax.barh(fi_clf.index, fi_clf.values * 100, color=colors, edgecolor="white", height=0.6)
ax.set_xlabel("Feature Importance (%)")
ax.set_title("Fig. 2: Feature Importance — Feasibility Classifier (Stage 1)")
ax.axvline(x=0, color="black", linewidth=0.8)
for bar, val in zip(bars, fi_clf.values):
    ax.text(val * 100 + 0.3, bar.get_y() + bar.get_height()/2,
            f"{val*100:.1f}%", va="center", fontsize=9)
patch1 = mpatches.Patch(color="#2196F3", label="Flow Parameter")
patch2 = mpatches.Patch(color="#FF9800", label="Design Identity")
ax.legend(handles=[patch1, patch2], loc="lower right")
ax.set_xlim(0, 38)
save(fig, "fig2_feat_importance_clf.pdf")

# ══════════════════════════════════════════════════════════════════════════
# FIG 3 — Classifier: within-design vs cross-design accuracy + F1
# ══════════════════════════════════════════════════════════════════════════
print("Fig 3: Classifier performance comparison")

# Within-design 5-fold CV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
acc_within = cross_val_score(clf, X_all, y_all, cv=cv, scoring="accuracy").mean()
f1_within  = cross_val_score(clf, X_all, y_all, cv=cv, scoring="f1").mean()

# Cross-design: train SPM → test PicoRV32
spm_df  = df[df["design"] == "spm"]
pico_df = df[df["design"] == "picorv32"]
clf_xd = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
clf_xd.fit(spm_df[FEAT_NO_D].fillna(0), spm_df["feasible"])
y_pred_pico = clf_xd.predict(pico_df[FEAT_NO_D].fillna(0))
from sklearn.metrics import accuracy_score, f1_score
acc_xd = accuracy_score(pico_df["feasible"], y_pred_pico)
f1_xd  = f1_score(pico_df["feasible"], y_pred_pico, zero_division=0)

# Cross-design: train SPM+ai_accel → test PicoRV32
train2 = df[df["design"] != "picorv32"]
clf_xd2 = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
clf_xd2.fit(train2[FEAT_NO_D].fillna(0), train2["feasible"])
y_pred2 = clf_xd2.predict(pico_df[FEAT_NO_D].fillna(0))
acc_xd2 = accuracy_score(pico_df["feasible"], y_pred2)
f1_xd2  = f1_score(pico_df["feasible"], y_pred2, zero_division=0)

labels   = ["Within-Design\n(5-fold CV)", "Cross-Design\n(SPM→PicoRV32)", "Cross-Design\n(SPM+ai_accel\n→PicoRV32)"]
accs     = [acc_within, acc_xd, acc_xd2]
f1s      = [f1_within,  f1_xd,  f1_xd2]
x        = np.arange(len(labels))
w        = 0.35

fig, ax = plt.subplots(figsize=(8, 5))
b1 = ax.bar(x - w/2, [a*100 for a in accs], w, label="Accuracy (%)", color="#2196F3", edgecolor="white")
b2 = ax.bar(x + w/2, [f*100 for f in f1s],  w, label="F1 Score (%)",  color="#F44336", edgecolor="white")
ax.axhline(y=100, color="green", linestyle="--", linewidth=1, alpha=0.5, label="Perfect (100%)")
ax.axhline(y=50,  color="gray",  linestyle=":",  linewidth=1, alpha=0.7, label="Random baseline (50%)")
for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylim(0, 115)
ax.set_ylabel("Score (%)")
ax.set_title("Fig. 3: Feasibility Classifier — Within-Design vs. Cross-Design Performance")
ax.legend(loc="upper right")
save(fig, "fig3_classifier_performance.pdf")

# ══════════════════════════════════════════════════════════════════════════
# FIG 4 — Confusion matrices: within-design vs cross-design
# ══════════════════════════════════════════════════════════════════════════
print("Fig 4: Confusion matrices")
_, X_te_wd, _, y_te_wd = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
clf.fit(X_all, y_all)
y_pr_wd = clf.predict(X_te_wd)

cm_wd = confusion_matrix(y_te_wd, y_pr_wd)
cm_xd = confusion_matrix(pico_df["feasible"], y_pred_pico)

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, cm, title in zip(axes,
                          [cm_wd, cm_xd],
                          ["(a) Within-Design (20% hold-out)", "(b) Cross-Design (SPM→PicoRV32)"]):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["FAIL","PASS"], yticklabels=["FAIL","PASS"],
                linewidths=0.5, linecolor="white", cbar=False)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title)
fig.suptitle("Fig. 4: Confusion Matrices — Feasibility Classifier", y=1.02)
save(fig, "fig4_confusion_matrices.pdf")

# ══════════════════════════════════════════════════════════════════════════
# FIG 5 — Stage 2 regression R² bar chart (within-design)
# ══════════════════════════════════════════════════════════════════════════
print("Fig 5: Stage 2 regression R²")
pass_df = df[df["feasible"] == 1].copy()

targets = {
    "wns":              "WNS (ns)",
    "core_area_um2":    "Core Area (µm²)",
    "cell_count":       "Cell Count",
    "power_total_uW":   "Total Power (µW)",
    "critical_path_ns": "Critical Path (ns)",
}
r2_vals = {}
mae_vals = {}
for col, label in targets.items():
    if col not in pass_df.columns: continue
    sub = pass_df.dropna(subset=[col])
    X = sub[FEAT_OHE].fillna(0)
    y = sub[col]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rfr = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    r2v = cross_val_score(rfr, X, y, cv=kf, scoring="r2")
    maev = -cross_val_score(rfr, X, y, cv=kf, scoring="neg_mean_absolute_error")
    r2_vals[label]  = r2v.mean()
    mae_vals[label] = maev.mean()

fig, ax = plt.subplots(figsize=(8, 4))
labels_r2 = list(r2_vals.keys())
vals_r2   = [r2_vals[l]*100 for l in labels_r2]
colors_r2 = ["#4CAF50" if v > 95 else "#FF9800" if v > 80 else "#F44336" for v in vals_r2]
bars = ax.bar(labels_r2, vals_r2, color=colors_r2, edgecolor="white", width=0.5)
ax.axhline(y=99, color="green", linestyle="--", linewidth=1, alpha=0.6, label="R²=99%")
ax.axhline(y=90, color="orange", linestyle=":",  linewidth=1, alpha=0.6, label="R²=90%")
for bar, val in zip(bars, vals_r2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f"{val:.2f}%", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, 105)
ax.set_ylabel("R² (%)")
ax.set_title("Fig. 5: Stage 2 PPA Regressor — Within-Design R² (5-fold CV)")
ax.legend()
plt.xticks(rotation=15, ha="right")
save(fig, "fig5_regression_r2.pdf")

# ══════════════════════════════════════════════════════════════════════════
# FIG 6 — Cross-design regression: predicted vs actual (core_area_um2)
# ══════════════════════════════════════════════════════════════════════════
print("Fig 6: Cross-design regression scatter")
spm_pass  = df[(df["design"] == "spm")      & (df["feasible"] == 1)].dropna(subset=["core_area_um2"])
pico_pass = df[(df["design"] == "picorv32") & (df["feasible"] == 1)].dropna(subset=["core_area_um2"])

rfr_xd = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rfr_xd.fit(spm_pass[FEAT_NO_D].fillna(0), spm_pass["core_area_um2"])
pico_pred = rfr_xd.predict(pico_pass[FEAT_NO_D].fillna(0))

# Also within-design for comparison
rfr_wd = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
X_sp = spm_pass[FEAT_NO_D].fillna(0)
y_sp = spm_pass["core_area_um2"]
_, Xte, _, yte = train_test_split(X_sp, y_sp, test_size=0.2, random_state=42)
rfr_wd.fit(X_sp, y_sp)
spm_pred = rfr_wd.predict(Xte)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

# Within-design
axes[0].scatter(yte/1e3, spm_pred/1e3, alpha=0.7, color="#2196F3", s=40, edgecolors="white")
mn = min(yte.min(), spm_pred.min())/1e3
mx = max(yte.max(), spm_pred.max())/1e3
axes[0].plot([mn, mx], [mn, mx], "r--", linewidth=1.5, label="Perfect fit")
axes[0].set_xlabel("Actual Core Area (×10³ µm²)")
axes[0].set_ylabel("Predicted Core Area (×10³ µm²)")
axes[0].set_title(f"(a) Within-Design (SPM)\nR²={r2_score(yte, spm_pred):.4f}")
axes[0].legend()

# Cross-design
actual = pico_pass["core_area_um2"].values
axes[1].scatter(actual/1e3, pico_pred/1e3, alpha=0.7, color="#F44336", s=40, edgecolors="white")
mn2 = min(actual.min(), pico_pred.min())/1e3
mx2 = max(actual.max(), pico_pred.max())/1e3
axes[1].plot([mn2, mx2], [mn2, mx2], "r--", linewidth=1.5, label="Perfect fit")
axes[1].set_xlabel("Actual Core Area (×10³ µm²)")
axes[1].set_ylabel("Predicted Core Area (×10³ µm²)")
axes[1].set_title(f"(b) Cross-Design (SPM→PicoRV32)\nR²={r2_score(actual, pico_pred):.4f}")
axes[1].legend()

fig.suptitle("Fig. 6: Core Area Prediction — Within vs. Cross-Design Regression", y=1.02)
save(fig, "fig6_regression_scatter.pdf")

# ══════════════════════════════════════════════════════════════════════════
# FIG 7 — DSE speedup curve
# ══════════════════════════════════════════════════════════════════════════
print("Fig 7: DSE speedup curve")
spm_df2 = df[df["design"] == "spm"]
pico_df2 = df[df["design"] == "picorv32"]
clf_sp = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
clf_sp.fit(spm_df2[FEAT_NO_D].fillna(0), spm_df2["feasible"])
y_prob = clf_sp.predict_proba(pico_df2[FEAT_NO_D].fillna(0))[:, 1]
y_true = pico_df2["feasible"].values
n_pass = y_true.sum()
order  = np.argsort(y_prob)[::-1]
y_sorted = y_true[order]

fracs     = np.linspace(0.01, 1.0, 100)
recalls   = []
reductions = []
for f in fracs:
    top_n = max(1, int(len(y_true) * f))
    recalls.append(y_sorted[:top_n].sum() / n_pass * 100)
    reductions.append((1 - f) * 100)

fig, ax1 = plt.subplots(figsize=(8, 5))
ax2 = ax1.twinx()

ax1.plot([f*100 for f in fracs], recalls, color="#2196F3", linewidth=2, label="PASS Recall (%)")
ax2.plot([f*100 for f in fracs], reductions, color="#F44336", linewidth=2,
         linestyle="--", label="Runtime Saved (%)")

# mark key points
for pct, col in [(30, "#4CAF50"), (50, "#FF9800")]:
    idx  = int(pct / 100 * 100) - 1
    ax1.axvline(x=pct, color=col, linestyle=":", alpha=0.7)
    ax1.scatter([pct], [recalls[idx]], color=col, s=80, zorder=5)
    ax1.annotate(f"Top {pct}%:\n{recalls[idx]:.0f}% recall\n{reductions[idx]:.0f}% saved",
                 xy=(pct, recalls[idx]), xytext=(pct+3, recalls[idx]-12),
                 fontsize=8.5, color=col,
                 arrowprops=dict(arrowstyle="->", color=col, lw=1.2))

ax1.set_xlabel("Fraction of Configs Evaluated (%)")
ax1.set_ylabel("PASS Configuration Recall (%)", color="#2196F3")
ax2.set_ylabel("Runtime Reduction (%)",         color="#F44336")
ax1.set_xlim(0, 100); ax1.set_ylim(0, 110)
ax2.set_ylim(0, 110)
ax1.tick_params(axis="y", labelcolor="#2196F3")
ax2.tick_params(axis="y", labelcolor="#F44336")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1+lines2, labels1+labels2, loc="lower right")
ax1.set_title("Fig. 7: DSE Speedup — Classifier-Guided Config Prioritization\n(Trained on SPM, Evaluated on PicoRV32)")
ax1.grid(alpha=0.3)
save(fig, "fig7_dse_speedup.pdf")

# ══════════════════════════════════════════════════════════════════════════
# FIG 8 — Why cross-design fails: area distribution comparison
# ══════════════════════════════════════════════════════════════════════════
print("Fig 8: Design area distribution")
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

pass_df2 = df[df["feasible"] == 1]
for ax, col, label, unit in [
    (axes[0], "core_area_um2", "Core Area", "µm²"),
    (axes[1], "cell_count",    "Cell Count", "cells"),
]:
    for dname, color in [("spm","#2196F3"), ("picorv32","#F44336")]:
        sub = pass_df2[pass_df2["design"] == dname][col].dropna()
        ax.hist(sub, bins=18, alpha=0.65, color=color,
                label=f"{dname} (n={len(sub)})", edgecolor="white")
    ax.set_xlabel(f"{label} ({unit})")
    ax.set_ylabel("Count")
    ax.set_title(f"{label} Distribution by Design")
    ax.legend()

fig.suptitle("Fig. 8: PPA Metric Distributions — Scale Mismatch Explains Cross-Design Regression Failure", y=1.02)
save(fig, "fig8_distribution_mismatch.pdf")

print("\nAll figures saved.")
