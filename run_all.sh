#!/bin/bash
# Run full pipeline from scratch
# Usage: bash run_all.sh

set -e
echo "=== Step 1: Clean data ==="
python3 scripts/clean_sweep_data.py data/sweep_results.csv data/sweep_clean.csv

echo "=== Step 2: Run ML comparison ==="
python3 scripts/ml_model_comparison.py data/sweep_clean.csv

echo "=== Step 3: Generate figures ==="
python3 scripts/generate_figures.py data/sweep_clean.csv

echo "=== Step 4: Convert figures to PNG ==="
python3 scripts/convert_figures.py

echo "=== Step 5: Copy figures to paper folder ==="
mkdir -p paper/figures
cp figures/*.pdf paper/figures/

echo "=== Done! ==="
echo "Figures saved to: figures/"
echo "Results saved to: ml_comparison_results.csv"
echo "Now compile paper: cd paper && pdflatex paper.tex && pdflatex paper.tex"
