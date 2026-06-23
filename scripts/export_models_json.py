#!/usr/bin/env python3
import os
import sys
import json
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

INPUT_COLS = ["clock_period", "freq_mhz", "core_util", "density", "synth_strategy"]
DESIGNS = ["spm", "picorv32", "ai_accel"]
FEATURE_NAMES = INPUT_COLS + [f"design_{d}" for d in DESIGNS]

def serialize_tree_node(tree, node_idx, is_classifier):
    left_child = int(tree.children_left[node_idx])
    right_child = int(tree.children_right[node_idx])
    
    if left_child == -1 and right_child == -1: # Leaf
        val = tree.value[node_idx].tolist()
        if is_classifier:
            # val is [[count_fail, count_pass]]
            counts = val[0]
            total = sum(counts)
            prob = counts[1] / total if total > 0 else 0.0
            return {"isLeaf": True, "value": prob}
        else:
            # val is [[mean_val]]
            return {"isLeaf": True, "value": float(val[0][0])}
    else:
        return {
            "isLeaf": False,
            "feature": int(tree.feature[node_idx]),
            "threshold": float(tree.threshold[node_idx]),
            "left": serialize_tree_node(tree, left_child, is_classifier),
            "right": serialize_tree_node(tree, right_child, is_classifier)
        }

def serialize_forest(forest, is_classifier):
    serialized_trees = []
    for estimator in forest.estimators_:
        serialized_trees.append(serialize_tree_node(estimator.tree_, 0, is_classifier))
    return serialized_trees

def main():
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    clean_csv_path = os.path.join(repo_dir, "data", "sweep_clean.csv")
    if not os.path.exists(clean_csv_path):
        print(f"Error: Clean dataset not found at {clean_csv_path}")
        sys.exit(1)
        
    df = pd.read_csv(clean_csv_path)
    
    # OHE designs
    for d in DESIGNS:
        df[f"design_{d}"] = (df["design"] == d).astype(int)
        
    print(f"Training models on {len(df)} rows...")
    
    # Prepare features
    X_full = df[FEATURE_NAMES].fillna(0)
    y_clf = df["feasible"]
    
    # 1. Feasibility Classifier
    clf = RandomForestClassifier(n_estimators=100, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1)
    clf.fit(X_full, y_clf)
    print("Feasibility Classifier trained.")
    
    # Filter for PASS rows
    pass_df = df[df["feasible"] == 1]
    print(f"Number of PASS rows for regression: {len(pass_df)}")
    
    # Targets for regression
    targets = {
        "core_area_um2": "Core Area (um²)",
        "cell_count": "Cell Count",
        "wns": "Worst Negative Slack (ns)",
        "power_total_uW": "Total Power (uW)"
    }
    
    serialized_models = {
        "feature_names": FEATURE_NAMES,
        "designs": DESIGNS,
        "classifier": {
            "trees": serialize_forest(clf, is_classifier=True)
        },
        "regressors": {},
        "stats": {}
    }
    
    # Add design-specific stats for bounds check and baseline comparison
    for d in DESIGNS:
        d_df = df[df["design"] == d]
        d_pass = pass_df[pass_df["design"] == d]
        
        serialized_models["stats"][d] = {
            "total_runs": int(len(d_df)),
            "pass_runs": int(len(d_pass)),
            "pass_rate": float(d_df["feasible"].mean() if len(d_df) > 0 else 0),
            "clock_period_range": [float(d_df["clock_period"].min()), float(d_df["clock_period"].max())] if len(d_df) > 0 else [0.0, 0.0],
            "core_util_range": [float(d_df["core_util"].min()), float(d_df["core_util"].max())] if len(d_df) > 0 else [0.0, 0.0],
            "density_range": [float(d_df["density"].min()), float(d_df["density"].max())] if len(d_df) > 0 else [0.0, 0.0]
        }
        
        # Add target means/min/max for PASS configs
        for target in targets.keys():
            if target in d_pass.columns and d_pass[target].notna().sum() > 0:
                sub_target = d_pass[target].dropna()
                serialized_models["stats"][d][target] = {
                    "mean": float(sub_target.mean()),
                    "min": float(sub_target.min()),
                    "max": float(sub_target.max())
                }
    
    # 2. Regressors
    for target, label in targets.items():
        if target not in pass_df.columns:
            print(f"Skipping {target} (not in dataset)")
            continue
            
        sub = pass_df.dropna(subset=[target])
        if len(sub) < 10:
            print(f"Skipping {target} (too few valid rows: {len(sub)})")
            continue
            
        X_reg = sub[FEATURE_NAMES].fillna(0)
        y_reg = sub[target]
        
        reg = RandomForestRegressor(n_estimators=100, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1)
        reg.fit(X_reg, y_reg)
        print(f"Regressor for {label} trained on {len(sub)} rows.")
        
        serialized_models["regressors"][target] = {
            "trees": serialize_forest(reg, is_classifier=False)
        }
        
    # Write models.json
    output_dir = os.path.join(repo_dir, "dashboard", "src", "assets")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "models.json")
    
    with open(output_path, "w") as f:
        json.dump(serialized_models, f)
        
    print(f"Saved models.json to {output_path} (size: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB)")

if __name__ == "__main__":
    main()
