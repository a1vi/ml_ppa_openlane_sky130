# ML-Based PPA Prediction in Open-Source RTL-to-GDSII Flows

<p align="center">
  <a href="https://a1vi.github.io/ml_ppa_openlane_sky130/">
    <img src="https://img.shields.io/badge/Live%20Dashboard-Interactive%20Predictor%20%26%20Explorer-purple?style=for-the-badge&logo=react&logoColor=white&color=8b5cf6" alt="Live Dashboard" />
  </a>
  <img src="https://img.shields.io/badge/Paper-IEEE%20Access%20(Under%20Review)-blue?style=for-the-badge" alt="Paper Status" />
  <img src="https://img.shields.io/badge/PDK-SkyWater%20SKY130A-cyan?style=for-the-badge" alt="PDK" />
  <img src="https://img.shields.io/badge/License-MIT%20%2F%20CC%20BY%204.0-emerald?style=for-the-badge" alt="License" />
</p>

---

## 📖 Executive Summary & Abstract

This repository contains the dataset, analysis scripts, and paper source for a systematic study of Machine Learning (ML)-based Power-Performance-Area (PPA) prediction in open-source RTL-to-GDSII flows. 

> [!IMPORTANT]
> **Core Discovery (The Cross-Design Transfer Collapse):**
> While standard ML models (Random Forest, XGBoost, LightGBM, CatBoost, MLPs) achieve nearly perfect prediction scores (R² ≥ 0.99) when trained and tested within the same design, **all models fail catastrophically (R² drops to ~ -116.0)** when transferring predictions across designs. Flow-parameter features cannot encode physical scale differences between designs (which range up to 30×).

We present a lightweight **binary feasibility classifier** that guides design space exploration (DSE) by filtering out infeasible configurations, saving **50% to 70% of synthesis runtime** while retaining optimal implementations.

---

## ⚡ Interactive Exploration Dashboard

We have compiled and deployed our trained ML prediction models and sweep dataset directly to a client-side dashboard:

👉 **[Launch Deployed App: https://a1vi.github.io/ml_ppa_openlane_sky130/](https://a1vi.github.io/ml_ppa_openlane_sky130/)**

### Dashboard Features:
1. **Real-time PPA Emulator:** Input arbitrary clock periods, utilization rates, and target densities to predict design feasibility and PPA metrics instantly in your browser (no server delays).
2. **Sweep Database Explorer:** Sort, paginate, and search the complete 981 run configurations study.
3. **Interactive Charts:** Toggle plots for pass rates, speedup recall tradeoffs, and core area distribution gaps.
4. **Structured LaTeX Paper Reader:** Read the full research paper text in a clean web layout.

---

## 📊 Benchmarking & Results

### 1. Benchmark Designs
Our study sweeps a wide spectrum of physical scales:
* **SPM (Symmetric Multiprocessor):** Small design, 480 runs, 60.0% PASS rate.
* **PicoRV32 RISC-V CPU:** Medium design, 480 runs, 11.7% PASS rate.
* **ai_accel (CNN MAC Array):** Large design, 201 runs, 0.0% PASS rate (timing collapse).

### 2. ML Feasibility Classifier Performance (Stage 1)

| Model | Within-Design Accuracy | Within-Design F1 | Cross-Design Accuracy | Cross-Design F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | 97.67% ± 0.75% | 95.94% | 51.67% | 32.56% |
| **XGBoost** | 98.88% ± 0.65% | 98.08% | 51.67% | 32.56% |
| **LightGBM** | 98.62% ± 0.32% | 97.67% | 51.67% | 32.56% |
| **CatBoost** | 98.79% ± 0.42% | 97.96% | 51.67% | 32.56% |
| **MLP** | 96.47% ± 0.74% | 93.85% | 50.42% | 32.00% |

### 3. PPA Regressor Within-Design R² (Stage 2)

| Model | Core Area R² | Cell Count R² |
| :--- | :---: | :---: |
| **Random Forest** | 0.9991 | 1.0000 |
| **XGBoost** | 0.9997 | 1.0000 |
| **LightGBM** | 0.9988 | 0.9999 |
| **CatBoost** | 0.9997 | 0.9992 |
| **MLP** | -0.2840 ❌ | 0.9963 |

---

## 🎨 Figure Gallery

### Pass Rate Heatmap (Constraint vs Pass Rate)
![Pass Rate Heatmap](figures/fig1_passrate_heatmap.png)

### Distribution Mismatch (The Root Cause of Cross-Design Failure)
![Distribution Mismatch](figures/fig8_distribution_mismatch.png)

### Classifier-Guided DSE Runtime Savings
![DSE Speedup](figures/fig7_dse_speedup.png)

### Within-Design vs Cross-Design Model Accuracies
![Classifier Comparison](figures/figC3_clf_within_vs_xd.png)

---

## 🛠️ Replication & Implementation Details

<details>
<summary>📂 Click to expand repository directory structure</summary>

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
│   ├── generate_figures.py        # All paper figures
│   └── export_models_json.py      # Serializes trained models to JSON
├── figures/
│   └── [All PDF and PNG research figures]
├── paper/
│   └── paper.tex                  # IEEE LaTeX paper source
└── dashboard/
    └── [React + Vite dashboard application code]
```
</details>

<details>
<summary>💻 Click to expand environment requirements & command execution steps</summary>

### Requirements
```bash
pip install pandas numpy scikit-learn matplotlib seaborn xgboost lightgbm catboost pymupdf
```

### Step 1 — Clean Sweep Dataset
```bash
python scripts/clean_sweep_data.py data/sweep_results.csv data/sweep_clean.csv
```

### Step 2 — Run Models Evaluation
```bash
python scripts/ml_model_comparison.py data/sweep_clean.csv
```

### Step 3 — Export Models to JSON Dashboard
```bash
python scripts/export_models_json.py
```

### Step 4 — Run Local Dashboard Server
```bash
cd dashboard
npm install
npm run dev
```

### Step 5 — Compile LaTeX Paper
```bash
cd paper
pdflatex paper.tex && pdflatex paper.tex
```
</details>

---

## 📝 Citation

If you use this dataset or findings in your work, please cite:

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

## 📄 License
* Code: **MIT License**
* Dataset: **CC BY 4.0**
* Paper: **© Author (Md. Atair Rahman Alvi)**, submitted for IEEE publication.
