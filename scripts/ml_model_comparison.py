#!/usr/bin/env python3
"""
Multi-model ML comparison for PPA prediction paper.
Models: Random Forest, XGBoost, LightGBM, CatBoost, MLP Neural Network
Fixed: CatBoost constant label error, constant target skip
Usage: python3 ml_model_comparison_fixed.py sweep_clean.csv
"""

import sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import (cross_val_score, StratifiedKFold,
                                     KFold, train_test_split)
from sklearn.metrics import (accuracy_score, f1_score, r2_score,
                              mean_absolute_error)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor

pd.set_option("display.float_format", "{:.4f}".format)
plt.rcParams.update({
    "font.family": "serif", "font.size": 11,
    "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10, "figure.dpi": 150,
    "savefig.bbox": "tight", "savefig.dpi": 300,
})

DESIGNS      = ["spm", "picorv32", "ai_accel"]
INPUT_COLS   = ["clock_period", "freq_mhz", "core_util", "density", "synth_strategy"]
FEAT_OHE     = INPUT_COLS + [f"design_{d}" for d in DESIGNS]
FEAT_NO_D    = INPUT_COLS
PRIMARY_TGTS = ["wns", "core_area_um2", "cell_count"]
MODEL_COLORS = {
    "Random Forest": "#2196F3",
    "XGBoost":       "#F44336",
    "LightGBM":      "#4CAF50",
    "CatBoost":      "#FF9800",
    "MLP":           "#9C27B0",
}

def save(fig, name):
    fig.savefig(name, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}")

# ── classifiers ─────────────────────────────────────────────────────────
def get_classifiers():
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=None,
            min_samples_leaf=2, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=42, verbosity=0),
        "LightGBM": LGBMClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbose=-1),
        "CatBoost": CatBoostClassifier(
            iterations=200, depth=6, learning_rate=0.1,
            random_seed=42, verbose=0),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                activation="relu", max_iter=500,
                random_state=42, early_stopping=True)),
        ]),
    }

def get_regressors():
    return {
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=None,
            min_samples_leaf=2, random_state=42, n_jobs=-1),
        "XGBoost": XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0),
        "LightGBM": LGBMRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbose=-1),
        "CatBoost": CatBoostRegressor(
            iterations=200, depth=6, learning_rate=0.1,
            random_seed=42, verbose=0,
            loss_function="RMSE", eval_metric="RMSE",
            allow_const_label=True),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPRegressor(
                hidden_layer_sizes=(128, 64, 32),
                activation="relu", max_iter=500,
                random_state=42, early_stopping=True)),
        ]),
    }

# ── load ────────────────────────────────────────────────────────────────
path = sys.argv[1] if len(sys.argv) > 1 else "sweep_clean.csv"
df = pd.read_csv(path)
for d in DESIGNS:
    df[f"design_{d}"] = (df["design"] == d).astype(int)
print(f"Loaded {len(df)} rows | PASS={df['feasible'].sum()} FAIL={(df['feasible']==0).sum()}")

model_names = list(MODEL_COLORS.keys())
colors      = list(MODEL_COLORS.values())

# ══════════════════════════════════════════════════════════════════════════
# STAGE 1A: WITHIN-DESIGN CLASSIFIER (5-fold CV)
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STAGE 1A: Within-Design Classifier (5-fold CV)")
print("="*60)

X_all = df[FEAT_OHE].fillna(0)
y_all = df["feasible"]
cv5   = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

clf_within = {}
for name, clf in get_classifiers().items():
    acc = cross_val_score(clf, X_all, y_all, cv=cv5, scoring="accuracy")
    f1  = cross_val_score(clf, X_all, y_all, cv=cv5, scoring="f1")
    clf_within[name] = {
        "acc_mean": acc.mean(), "acc_std": acc.std(),
        "f1_mean":  f1.mean(),  "f1_std":  f1.std()
    }
    print(f"  {name:15s}  Acc={acc.mean():.4f}±{acc.std():.4f}  F1={f1.mean():.4f}±{f1.std():.4f}")

# ══════════════════════════════════════════════════════════════════════════
# STAGE 1B: CROSS-DESIGN CLASSIFIER (SPM -> PicoRV32)
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STAGE 1B: Cross-Design Classifier (SPM -> PicoRV32)")
print("="*60)

spm_df  = df[df["design"] == "spm"]
pico_df = df[df["design"] == "picorv32"]
ai_df   = df[df["design"] == "ai_accel"]

X_spm_tr  = spm_df[FEAT_NO_D].fillna(0)
y_spm_tr  = spm_df["feasible"]
X_pico_te = pico_df[FEAT_NO_D].fillna(0)
y_pico_te = pico_df["feasible"]

clf_xd = {}
for name, clf in get_classifiers().items():
    clf.fit(X_spm_tr, y_spm_tr)
    y_pred = clf.predict(X_pico_te)
    acc = accuracy_score(y_pico_te, y_pred)
    f1  = f1_score(y_pico_te, y_pred, zero_division=0)
    clf_xd[name] = {"acc": acc, "f1": f1}
    print(f"  {name:15s}  Acc={acc:.4f}  F1={f1:.4f}")

# ══════════════════════════════════════════════════════════════════════════
# STAGE 2: PPA REGRESSOR (within-design, 5-fold CV)
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STAGE 2: PPA Regressor (within-design, 5-fold CV)")
print("="*60)

pass_df = df[df["feasible"] == 1].copy()
kf5     = KFold(n_splits=5, shuffle=True, random_state=42)
reg_results = {}

for target in PRIMARY_TGTS:
    sub = pass_df.dropna(subset=[target])
    if len(sub) < 20:
        print(f"\n  Skipping {target} — too few rows ({len(sub)})")
        continue
    if sub[target].nunique() < 2:
        print(f"\n  Skipping {target} — constant target (all values identical)")
        continue

    X = sub[FEAT_OHE].fillna(0)
    y = sub[target]
    reg_results[target] = {}
    print(f"\n  Target: {target}  (n={len(sub)})")

    for name, reg in get_regressors().items():
        try:
            r2  = cross_val_score(reg, X, y, cv=kf5, scoring="r2",
                                  error_score=np.nan)
            mae = -cross_val_score(reg, X, y, cv=kf5,
                                   scoring="neg_mean_absolute_error",
                                   error_score=np.nan)
            r2_mean  = float(np.nanmean(r2))
            r2_std   = float(np.nanstd(r2))
            mae_mean = float(np.nanmean(mae))
            mae_std  = float(np.nanstd(mae))
            reg_results[target][name] = {
                "r2_mean": r2_mean, "r2_std": r2_std,
                "mae_mean": mae_mean, "mae_std": mae_std
            }
            print(f"    {name:15s}  R2={r2_mean:.4f}+-{r2_std:.4f}  "
                  f"MAE={mae_mean:.4f}+-{mae_std:.4f}")
        except Exception as e:
            print(f"    {name:15s}  ERROR: {e}")
            reg_results[target][name] = {
                "r2_mean": 0, "r2_std": 0,
                "mae_mean": 0, "mae_std": 0
            }

# ══════════════════════════════════════════════════════════════════════════
# STAGE 3: CROSS-DESIGN REGRESSION (SPM -> PicoRV32)
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STAGE 3: Cross-Design Regression (SPM -> PicoRV32)")
print("="*60)

spm_pass  = df[(df["design"] == "spm")      & (df["feasible"] == 1)]
pico_pass = df[(df["design"] == "picorv32") & (df["feasible"] == 1)]
xd_reg_results = {}

for target in ["core_area_um2", "cell_count"]:
    sp = spm_pass.dropna(subset=[target])
    pp = pico_pass.dropna(subset=[target])
    if len(pp) < 5:
        print(f"  Skipping {target} — too few PicoRV32 PASS rows")
        continue
    xd_reg_results[target] = {}
    print(f"\n  Target: {target}")
    for name, reg in get_regressors().items():
        try:
            reg.fit(sp[FEAT_NO_D].fillna(0), sp[target])
            pred = reg.predict(pp[FEAT_NO_D].fillna(0))
            r2  = r2_score(pp[target], pred)
            mae = mean_absolute_error(pp[target], pred)
            xd_reg_results[target][name] = {"r2": r2, "mae": mae}
            print(f"    {name:15s}  R2={r2:.4f}  MAE={mae:.2f}")
        except Exception as e:
            print(f"    {name:15s}  ERROR: {e}")
            xd_reg_results[target][name] = {"r2": 0, "mae": 0}

# ══════════════════════════════════════════════════════════════════════════
# FIGURES
# ══════════════════════════════════════════════════════════════════════════
print("\nGenerating figures...")
x = np.arange(len(model_names))

# ── FIG C1: Within-design classifier accuracy + F1 ───────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, metric, label in [
    (axes[0], "acc_mean", "Accuracy (%)"),
    (axes[1], "f1_mean",  "F1 Score (%)"),
]:
    vals = [clf_within[m][metric]*100 for m in model_names]
    errs = [clf_within[m][metric.replace("mean","std")]*100 for m in model_names]
    bars = ax.bar(x, vals, color=colors, edgecolor="white", width=0.55,
                  yerr=errs, capsize=4)
    ax.axhline(y=100, color="green", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    ax.set_ylim(85, 105)
    ax.set_ylabel(label)
    ax.set_title(f"Within-Design {label}")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                f"{val:.1f}", ha="center", va="bottom", fontsize=9)
fig.suptitle("Fig. C1: Feasibility Classifier — Within-Design (5-fold CV)", y=1.02)
save(fig, "figC1_clf_within_comparison.pdf")

# ── FIG C2: Cross-design classifier ──────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, metric, label in [
    (axes[0], "acc", "Accuracy (%)"),
    (axes[1], "f1",  "F1 Score (%)"),
]:
    vals = [clf_xd[m][metric]*100 for m in model_names]
    bars = ax.bar(x, vals, color=colors, edgecolor="white", width=0.55)
    ax.axhline(y=50, color="gray", linestyle=":", linewidth=1.2,
               alpha=0.7, label="Random baseline (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    ax.set_ylim(0, 80)
    ax.set_ylabel(label)
    ax.set_title(f"Cross-Design {label} (SPM->PicoRV32)")
    ax.legend()
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                f"{val:.1f}", ha="center", va="bottom", fontsize=9)
fig.suptitle("Fig. C2: Feasibility Classifier — Cross-Design (SPM -> PicoRV32)", y=1.02)
save(fig, "figC2_clf_xd_comparison.pdf")

# ── FIG C3: Within vs Cross accuracy side by side ────────────────────────
fig, ax = plt.subplots(figsize=(11, 5))
w = 0.35
within_accs = [clf_within[m]["acc_mean"]*100 for m in model_names]
xd_accs     = [clf_xd[m]["acc"]*100           for m in model_names]
b1 = ax.bar(x-w/2, within_accs, w, label="Within-Design (5-fold CV)",
            color="#2196F3", edgecolor="white", alpha=0.9)
b2 = ax.bar(x+w/2, xd_accs,    w, label="Cross-Design (SPM->PicoRV32)",
            color="#F44336", edgecolor="white", alpha=0.9)
ax.axhline(y=50, color="gray", linestyle=":", linewidth=1.2,
           alpha=0.7, label="Random baseline (50%)")
for bar, val in list(zip(b1, within_accs)) + list(zip(b2, xd_accs)):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
            f"{val:.1f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(model_names)
ax.set_ylim(0, 115)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Fig. C3: All Models — Within-Design vs. Cross-Design Accuracy")
ax.legend()
save(fig, "figC3_clf_within_vs_xd.pdf")

# ── FIG C4: Regression R2 within-design ──────────────────────────────────
target_labels = {
    "core_area_um2": "Core Area (um2)",
    "cell_count":    "Cell Count",
}
valid_targets = [t for t in ["core_area_um2", "cell_count"] if t in reg_results]
if valid_targets:
    fig, axes = plt.subplots(1, len(valid_targets),
                             figsize=(6*len(valid_targets), 5))
    if len(valid_targets) == 1:
        axes = [axes]
    for ax, target in zip(axes, valid_targets):
        res    = reg_results[target]
        mnames = list(res.keys())
        r2vals = [res[m]["r2_mean"]*100 for m in mnames]
        mcols  = [MODEL_COLORS[m] for m in mnames]
        bars = ax.bar(range(len(mnames)), r2vals, color=mcols,
                      edgecolor="white", width=0.55,
                      yerr=[res[m]["r2_std"]*100 for m in mnames],
                      capsize=4)
        ax.axhline(y=99, color="green", linestyle="--", linewidth=1, alpha=0.6)
        ax.set_xticks(range(len(mnames)))
        ax.set_xticklabels(mnames, rotation=20, ha="right")
        ax.set_ylim(80, 105)
        ax.set_ylabel("R2 (%)")
        ax.set_title(target_labels.get(target, target))
        for bar, val in zip(bars, r2vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Fig. C4: PPA Regressor R2 — Within-Design (5-fold CV)", y=1.02)
    save(fig, "figC4_reg_r2_comparison.pdf")

# ── FIG C5: Cross-design regression R2 ───────────────────────────────────
valid_xd = [t for t in ["core_area_um2", "cell_count"] if t in xd_reg_results]
if valid_xd:
    fig, axes = plt.subplots(1, len(valid_xd), figsize=(6*len(valid_xd), 5))
    if len(valid_xd) == 1:
        axes = [axes]
    for ax, target in zip(axes, valid_xd):
        res    = xd_reg_results[target]
        mnames = list(res.keys())
        r2vals = [res[m]["r2"] for m in mnames]
        mcols  = [MODEL_COLORS[m] for m in mnames]
        bars = ax.bar(range(len(mnames)), r2vals, color=mcols,
                      edgecolor="white", width=0.55)
        ax.axhline(y=0, color="red", linestyle="--", linewidth=1.2,
                   label="Baseline (predict mean)")
        ax.set_xticks(range(len(mnames)))
        ax.set_xticklabels(mnames, rotation=20, ha="right")
        ax.set_ylabel("R2")
        ax.set_title(target_labels.get(target, target))
        ax.legend()
        for bar, val in zip(bars, r2vals):
            ypos = bar.get_height() + (0.5 if val >= 0 else -2)
            ax.text(bar.get_x()+bar.get_width()/2, ypos,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Fig. C5: Cross-Design Regression R2 — All Models (SPM -> PicoRV32)\n"
                 "R2 < 0 means worse than predicting the mean", y=1.02)
    save(fig, "figC5_reg_xd_r2_comparison.pdf")

# ── FIG C6: Radar chart ───────────────────────────────────────────────────
categories = ["Within\nAccuracy", "Within\nF1", "Cross\nAccuracy", "Cross\nF1",
              "Area R2\n(within)", "Cells R2\n(within)"]
N      = len(categories)
angles = [n/float(N)*2*np.pi for n in range(N)]
angles += angles[:1]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
for name, color in MODEL_COLORS.items():
    vals = [
        clf_within[name]["acc_mean"]*100,
        clf_within[name]["f1_mean"]*100,
        clf_xd[name]["acc"]*100,
        clf_xd[name]["f1"]*100,
        reg_results.get("core_area_um2", {}).get(name, {}).get("r2_mean", 0)*100,
        reg_results.get("cell_count",    {}).get(name, {}).get("r2_mean", 0)*100,
    ]
    vals += vals[:1]
    ax.plot(angles, vals, "o-", linewidth=2, label=name, color=color)
    ax.fill(angles, vals, alpha=0.07, color=color)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, size=10)
ax.set_ylim(0, 105)
ax.set_yticks([20, 40, 60, 80, 100])
ax.set_yticklabels(["20", "40", "60", "80", "100"], size=8)
ax.set_title("Fig. C6: Model Comparison Radar Chart\n(higher = better, all metrics %)",
             pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
save(fig, "figC6_radar_comparison.pdf")

# ── FIG C7: Summary heatmap ───────────────────────────────────────────────
rows = []
for name in model_names:
    row = {
        "Model":           name,
        "Within Acc (%)":  round(clf_within[name]["acc_mean"]*100, 2),
        "Within F1 (%)":   round(clf_within[name]["f1_mean"]*100,  2),
        "Cross Acc (%)":   round(clf_xd[name]["acc"]*100,          2),
        "Cross F1 (%)":    round(clf_xd[name]["f1"]*100,           2),
        "Area R2 (%)":     round(reg_results.get("core_area_um2", {}).get(name, {}).get("r2_mean", 0)*100, 2),
        "Cells R2 (%)":    round(reg_results.get("cell_count",    {}).get(name, {}).get("r2_mean", 0)*100, 2),
    }
    rows.append(row)

summary_df = pd.DataFrame(rows).set_index("Model")
summary_df.to_csv("ml_comparison_results.csv")
print("\nSaved: ml_comparison_results.csv")
print(summary_df.to_string())

fig, ax = plt.subplots(figsize=(12, 4))
sns.heatmap(summary_df, annot=True, fmt=".1f", cmap="RdYlGn",
            vmin=0, vmax=100, linewidths=0.5, linecolor="white",
            ax=ax, annot_kws={"size": 11},
            cbar_kws={"label": "Score (%)"})
ax.set_title("Fig. C7: Model Performance Heatmap — All Metrics Summary")
ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
save(fig, "figC7_model_heatmap.pdf")

print("\nAll done. Figures saved.")
