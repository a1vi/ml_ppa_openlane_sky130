# ML-Based PPA Prediction in Open-Source RTL-to-GDSII Flows

> **Live Interactive Dashboard:** [https://a1vi.github.io/ml_ppa_openlane_sky130/](https://a1vi.github.io/ml_ppa_openlane_sky130/)
> 
> **Paper:** *Limitations and Opportunities of ML-Based PPA Prediction in Open-Source RTL-to-GDSII Flows: A 1,161-Run OpenLane Study on SKY130A*
> 
> **Author:** Md. Atair Rahman Alvi — BRAC University, Dhaka, Bangladesh

---

## Overview

This repository contains all code, data, and figures for a systematic study of ML-based Power-Performance-Area (PPA) prediction within the open-source [OpenLane](https://github.com/The-OpenROAD-Project/OpenLane) RTL-to-GDSII flow targeting the SkyWater [SKY130A](https://github.com/google/skywater-pdk) 130nm PDK.

**Key findings:**
- All 5 ML models (RF, XGBoost, LightGBM, CatBoost, MLP) achieve ≥96.5% within-design accuracy
- All 5 models collapse to ~51.7% accuracy in cross-design settings — **model-agnostic failure**
- Root cause: flow-parameter features cannot encode 30× physical scale differences between designs
- The `ai_accel` MAC array fails timing closure across all 201 configs (4–20 ns) — critical path > 20 ns in SKY130A
- 50–70% DSE runtime reduction via classifier-guided config prioritization

---

## Repository Structure

```
├── README.md
├── data/
│   ├── sweep_results.csv          # Raw 1,233-run sweep output
│   └── sweep_clean.csv            # Cleaned 1,161-run dataset
├── scripts/
│   ├── clean_sweep_data.py        # Data cleaning & deduplication
│   ├── sweep.py                   # Original OpenLane parameter sweep
│   ├── ml_ppa_predictor.py        # Single-model (RF) baseline
│   ├── ml_model_comparison.py     # 5-model comparison (main)
│   └── generate_figures.py        # All paper figures
├── figures/
│   ├── fig1_passrate_heatmap.pdf
│   ├── fig2_feat_importance_clf.pdf
│   ├── fig3_classifier_performance.pdf
│   ├── fig4_confusion_matrices.pdf
│   ├── fig5_regression_r2.pdf
│   ├── fig6_regression_scatter.pdf
│   ├── fig7_dse_speedup.pdf
│   ├── fig8_distribution_mismatch.pdf
│   ├── figC1_clf_within_comparison.pdf
│   ├── figC2_clf_xd_comparison.pdf
│   ├── figC3_clf_within_vs_xd.pdf
│   ├── figC4_reg_r2_comparison.pdf
│   ├── figC5_reg_xd_r2_comparison.pdf
│   ├── figC6_radar_comparison.pdf
│   └── figC7_model_heatmap.pdf
└── paper/
    └── paper.tex                  # Full IEEE-format LaTeX paper
```

---

## Dataset

| Design | Runs | PASS | FAIL | Pass Rate |
|--------|------|------|------|-----------|
| SPM | 480 | 288 | 192 | 60.0% |
| PicoRV32 | 480 | 56 | 424 | 11.7% |
| ai_accel | 201 | 0 | 201 | 0.0% |
| **Total** | **1161** | **344** | **817** | **29.6%** |

**Swept parameters:**
- `CLOCK_PERIOD`: {4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0} ns
- `FP_CORE_UTIL`: {35, 40, 45, 50, 55} %
- `PL_TARGET_DENSITY`: {0.4, 0.5, 0.6}
- `SYNTH_STRATEGY`: {0, 1, 2, 3}

---

## Results Summary

### Stage 1: Feasibility Classifier

| Model | Within-Design Acc | Within-Design F1 | Cross-Design Acc | Cross-Design F1 |
|-------|:-----------------:|:----------------:|:----------------:|:---------------:|
| Random Forest | 97.67% ± 0.75% | 95.94% ± 1.33% | 51.67% | 32.56% |
| XGBoost | 98.88% ± 0.65% | 98.08% ± 1.11% | 51.67% | 32.56% |
| LightGBM | 98.62% ± 0.32% | 97.67% ± 0.55% | 51.67% | 32.56% |
| CatBoost | 98.79% ± 0.42% | 97.96% ± 0.72% | 51.67% | 32.56% |
| MLP | 96.47% ± 0.74% | 93.85% ± 1.36% | 50.42% | 32.00% |
| Random baseline | — | — | 50.00% | — |

### Stage 2: PPA Regressor (Within-Design R²)

| Model | Core Area R² | Cell Count R² |
|-------|:------------:|:-------------:|
| Random Forest | 0.9991 | 1.0000 |
| XGBoost | 0.9997 | 1.0000 |
| LightGBM | 0.9988 | 0.9999 |
| CatBoost | 0.9997 | 0.9992 |
| MLP | −0.284 ❌ | 0.9963 |

### Stage 2: Cross-Design Regression (SPM → PicoRV32)

| Model | Core Area R² | Cell Count R² |
|-------|:------------:|:-------------:|
| All 5 models | ≈ −65.28 ❌ | ≈ −116.48 ❌ |
| Baseline (predict mean) | 0.00 | 0.00 |

### DSE Speedup

| Configs Evaluated | PASS Found | Runtime Saved |
|:-----------------:|:----------:|:-------------:|
| Top 10% (48) | 23% recall | 90% |
| Top 30% (144) | 48% recall | 70% |
| Top 50% (240) | 77% recall | 50% |

---

## Figures

### Pass Rate Heatmap
![Pass Rate Heatmap](figures/fig1_passrate_heatmap.png)

### Within vs Cross-Design Classifier Accuracy
![Classifier Comparison](figures/figC3_clf_within_vs_xd.png)

### Model Performance Heatmap
![Model Heatmap](figures/figC7_model_heatmap.png)

### Radar Chart
![Radar Chart](figures/figC6_radar_comparison.png)

### DSE Speedup Curve
![DSE Speedup](figures/fig7_dse_speedup.png)

### Distribution Mismatch (Root Cause)
![Distribution Mismatch](figures/fig8_distribution_mismatch.png)

---

## Reproducing Results

### Requirements

```bash
pip install pandas numpy scikit-learn matplotlib seaborn \
            xgboost lightgbm catboost
```

### Step 1 — Clean Data

```bash
python3 scripts/clean_sweep_data.py data/sweep_results.csv data/sweep_clean.csv
```

### Step 2 — Run ML Comparison

```bash
python3 scripts/ml_model_comparison.py data/sweep_clean.csv
```

### Step 3 — Generate Figures

```bash
python3 scripts/generate_figures.py data/sweep_clean.csv
```

### Step 4 — Compile Paper

```bash
cd paper
pdflatex paper.tex && pdflatex paper.tex
```

---

## OpenLane Sweep Setup

Designs used:
- **SPM**: included in OpenLane default designs
- **PicoRV32**: included in OpenLane default designs  
- **ai_accel**: custom 4×4 CNN MAC array accelerator (RTL in `designs/ai_accel/`)

Flow: OpenLane v1.0.2 (`ff5509f`) · PDK: SkyWater SKY130A · Docker-based execution

---

## Citation

```bibtex
@article{alvi2025ppa,
  title   = {Limitations and Opportunities of ML-Based PPA Prediction
             in Open-Source RTL-to-GDSII Flows: A 1,161-Run OpenLane
             Study on SKY130A},
  author  = {Alvi, Md. Atair Rahman},
  journal = {IEEE Access},
  year    = {2025},
  note    = {Under review}
}
```

---

## License

Code: MIT License  
Dataset: CC BY 4.0  
Paper: © Author, submitted for IEEE publication
