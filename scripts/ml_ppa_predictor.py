#!/usr/bin/env python3
"""
ML-based PPA Predictor for OpenLane Design Space Exploration
Two-stage model:
  Stage 1 - Feasibility Classifier (all 981 rows)
  Stage 2 - PPA Regressor (PASS rows only: 344)

Cross-design generalization experiments:
  A) Within-design (leave-config-out): train/test split within same design
  B) Cross-design: train on SPM, test on PicoRV32 and ai_accel

Usage:
    python3 ml_ppa_predictor.py sweep_clean.csv
"""

import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold, train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    mean_absolute_error, mean_squared_error, r2_score
)
import warnings
warnings.filterwarnings("ignore")

pd.set_option("display.float_format", "{:.4f}".format)

# ─────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────
INPUT_COLS = ["clock_period", "freq_mhz", "core_util", "density", "synth_strategy"]
DESIGN_COL = "design"

# Stage 2 targets (prefer low-missingness cols)
PRIMARY_TARGETS   = ["wns", "core_area_um2", "cell_count"]
SECONDARY_TARGETS = ["power_total_uW", "critical_path_ns"]

DESIGNS = ["spm", "picorv32", "ai_accel"]

# ─────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────
def one_hot_design(df, designs=DESIGNS):
    for d in designs:
        df[f"design_{d}"] = (df[DESIGN_COL] == d).astype(int)
    return df

def get_feature_cols(include_design_ohe=True):
    base = list(INPUT_COLS)
    if include_design_ohe:
        base += [f"design_{d}" for d in DESIGNS]
    return base

def regression_metrics(y_true, y_pred, label=""):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-9))) * 100
    print(f"  {label:30s}  MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}  MAPE={mape:.2f}%")
    return {"label": label, "MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}

def print_section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

# ─────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────
def load_data(path):
    df = pd.read_csv(path)
    df = one_hot_design(df)
    print(f"Loaded {len(df)} rows | designs: {df[DESIGN_COL].value_counts().to_dict()}")
    print(f"Feasible: {df['feasible'].sum()} PASS  |  {(df['feasible']==0).sum()} FAIL")
    return df

# ─────────────────────────────────────────────────────────
# STAGE 1: FEASIBILITY CLASSIFIER
# ─────────────────────────────────────────────────────────
def stage1_classifier(df):
    print_section("STAGE 1: FEASIBILITY CLASSIFIER")

    feat_cols = get_feature_cols(include_design_ohe=True)
    X = df[feat_cols].fillna(0)
    y = df["feasible"]

    clf = RandomForestClassifier(n_estimators=200, max_depth=None,
                                  min_samples_leaf=2, random_state=42, n_jobs=-1)

    # 1A) 5-fold stratified CV (full dataset, all designs mixed)
    print("\n[1A] 5-fold Stratified CV — all designs mixed")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    f1_scores = cross_val_score(clf, X, y, cv=cv, scoring="f1")
    print(f"  Accuracy:  {scores.mean():.4f} ± {scores.std():.4f}")
    print(f"  F1 score:  {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

    # 1B) Cross-design: train on SPM, test on PicoRV32 and ai_accel
    print("\n[1B] Cross-design generalization: train=SPM, test=PicoRV32 & ai_accel")
    feat_cols_no_design = get_feature_cols(include_design_ohe=False)
    clf_xd = RandomForestClassifier(n_estimators=200, max_depth=None,
                                     min_samples_leaf=2, random_state=42, n_jobs=-1)

    spm_df      = df[df[DESIGN_COL] == "spm"]
    picorv32_df = df[df[DESIGN_COL] == "picorv32"]
    ai_accel_df = df[df[DESIGN_COL] == "ai_accel"]

    X_spm = spm_df[feat_cols_no_design].fillna(0)
    y_spm = spm_df["feasible"]
    clf_xd.fit(X_spm, y_spm)

    for name, test_df in [("picorv32", picorv32_df), ("ai_accel", ai_accel_df)]:
        X_test = test_df[feat_cols_no_design].fillna(0)
        y_test = test_df["feasible"]
        y_pred = clf_xd.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"\n  Test design: {name}  (n={len(test_df)}, PASS={y_test.sum()})")
        print(f"  Accuracy: {acc:.4f}")
        print(classification_report(y_test, y_pred, target_names=["FAIL","PASS"], zero_division=0))

    # 1C) Leave-one-design-out: train on SPM+ai_accel, test on PicoRV32
    print("\n[1C] Cross-design: train=SPM+ai_accel, test=PicoRV32")
    train_df = df[df[DESIGN_COL] != "picorv32"]
    X_tr = train_df[feat_cols_no_design].fillna(0)
    y_tr = train_df["feasible"]
    clf_xd2 = RandomForestClassifier(n_estimators=200, max_depth=None,
                                      min_samples_leaf=2, random_state=42, n_jobs=-1)
    clf_xd2.fit(X_tr, y_tr)
    X_te = picorv32_df[feat_cols_no_design].fillna(0)
    y_te = picorv32_df["feasible"]
    y_pr = clf_xd2.predict(X_te)
    print(f"  Accuracy: {accuracy_score(y_te, y_pr):.4f}")
    print(classification_report(y_te, y_pr, target_names=["FAIL","PASS"], zero_division=0))

    # 1D) Feature importance
    print("\n[1D] Feature importance (trained on all designs)")
    clf.fit(X, y)
    fi = pd.Series(clf.feature_importances_, index=feat_cols).sort_values(ascending=False)
    print(fi.round(4).to_string())

    return clf

# ─────────────────────────────────────────────────────────
# STAGE 2: PPA REGRESSOR (PASS rows only)
# ─────────────────────────────────────────────────────────
def stage2_regressor(df):
    print_section("STAGE 2: PPA REGRESSOR (PASS rows only)")

    pass_df = df[df["feasible"] == 1].copy()
    print(f"PASS rows: {len(pass_df)} | by design: {pass_df[DESIGN_COL].value_counts().to_dict()}")

    feat_cols = get_feature_cols(include_design_ohe=True)
    results_all = []

    for target in PRIMARY_TARGETS + SECONDARY_TARGETS:
        if target not in pass_df.columns:
            continue
        sub = pass_df.dropna(subset=[target])
        if len(sub) < 20:
            print(f"\n  Skipping {target} — only {len(sub)} rows with data")
            continue
        print(f"\n[2] Target: {target}  (n={len(sub)})")

        X = sub[feat_cols].fillna(0)
        y = sub[target]

        # 2A) 5-fold CV
        rfr = RandomForestRegressor(n_estimators=200, max_depth=None,
                                     min_samples_leaf=2, random_state=42, n_jobs=-1)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        r2_cv = cross_val_score(rfr, X, y, cv=kf, scoring="r2")
        mae_cv = -cross_val_score(rfr, X, y, cv=kf, scoring="neg_mean_absolute_error")
        print(f"  5-fold CV  R²={r2_cv.mean():.4f}±{r2_cv.std():.4f}  MAE={mae_cv.mean():.4f}±{mae_cv.std():.4f}")

        # 2B) Hold-out test (20%)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        rfr.fit(X_tr, y_tr)
        r = regression_metrics(y_te, rfr.predict(X_te), label="Hold-out 20%")
        results_all.append({"target": target, **r})

    # 2C) Cross-design: train on SPM, test on PicoRV32 (primary targets only)
    print_section("STAGE 2C: Cross-Design Regression — train=SPM, test=PicoRV32")
    feat_no_d = get_feature_cols(include_design_ohe=False)
    spm_pass  = df[(df[DESIGN_COL] == "spm")      & (df["feasible"] == 1)]
    pico_pass = df[(df[DESIGN_COL] == "picorv32") & (df["feasible"] == 1)]
    print(f"  SPM PASS: {len(spm_pass)} | PicoRV32 PASS: {len(pico_pass)}")

    for target in PRIMARY_TARGETS:
        spm_sub  = spm_pass.dropna(subset=[target])
        pico_sub = pico_pass.dropna(subset=[target])
        if len(pico_sub) < 5:
            print(f"  Skipping {target} — too few PicoRV32 PASS rows")
            continue
        rfr_xd = RandomForestRegressor(n_estimators=200, max_depth=None,
                                        min_samples_leaf=2, random_state=42, n_jobs=-1)
        rfr_xd.fit(spm_sub[feat_no_d].fillna(0), spm_sub[target])
        r = regression_metrics(
            pico_sub[target].values,
            rfr_xd.predict(pico_sub[feat_no_d].fillna(0)),
            label=f"XD→{target}"
        )
        results_all.append({"target": f"xd_{target}", **r})

    # 2D) Feature importance for core_area_um2
    print_section("STAGE 2D: Feature Importances — target=core_area_um2")
    sub = pass_df.dropna(subset=["core_area_um2"])
    rfr_fi = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rfr_fi.fit(sub[feat_cols].fillna(0), sub["core_area_um2"])
    fi = pd.Series(rfr_fi.feature_importances_, index=feat_cols).sort_values(ascending=False)
    print(fi.round(4).to_string())

    return pd.DataFrame(results_all)

# ─────────────────────────────────────────────────────────
# SPEEDUP ANALYSIS
# ─────────────────────────────────────────────────────────
def dse_speedup_analysis(df, clf):
    print_section("STAGE 3: DSE SPEEDUP ANALYSIS")
    total_configs = len(df)
    true_passes   = df["feasible"].sum()

    feat_no_d = get_feature_cols(include_design_ohe=False)
    spm_df  = df[df[DESIGN_COL] == "spm"]
    pico_df = df[df[DESIGN_COL] == "picorv32"]

    # Train classifier on SPM only
    clf_speedup = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf_speedup.fit(spm_df[feat_no_d].fillna(0), spm_df["feasible"])

    for design_name, test_df in [("picorv32", pico_df)]:
        X_test = test_df[feat_no_d].fillna(0)
        y_test = test_df["feasible"]
        y_pred = clf_speedup.predict(X_test)
        y_prob = clf_speedup.predict_proba(X_test)[:, 1]

        # Sort by predicted probability descending → evaluate top-N
        order = np.argsort(y_prob)[::-1]
        y_sorted = y_test.values[order]

        total  = len(y_test)
        n_pass = y_test.sum()

        print(f"\nDesign: {design_name}  (total={total}, true PASS={n_pass})")
        print(f"  {'Top-N configs':20s}  {'Configs run':12s}  {'PASS found':10s}  {'Reduction':10s}")

        for frac in [0.1, 0.2, 0.3, 0.5]:
            top_n     = max(1, int(total * frac))
            found     = int(y_sorted[:top_n].sum())
            reduction = (1 - frac) * 100
            recall    = found / n_pass if n_pass > 0 else 0
            print(f"  Top {int(frac*100):2d}% ({top_n:3d} configs)  {top_n:12d}  {found:5d}/{n_pass:<4d} ({recall*100:.0f}% recall)  {reduction:.0f}% saved")

# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────
def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "sweep_clean.csv"
    df   = load_data(path)

    clf         = stage1_classifier(df)
    results_df  = stage2_regressor(df)
    dse_speedup_analysis(df, clf)

    print_section("SUMMARY TABLE — Stage 2 Regression Results")
    if not results_df.empty:
        print(results_df.to_string(index=False))

    results_df.to_csv("ml_results_summary.csv", index=False)
    print("\nSaved: ml_results_summary.csv")

if __name__ == "__main__":
    main()
