Place your generated figures here (PDF and PNG):
  fig1_passrate_heatmap.pdf/png
  fig2_feat_importance_clf.pdf/png
  fig3_classifier_performance.pdf/png
  fig4_confusion_matrices.pdf/png
  fig5_regression_r2.pdf/png
  fig6_regression_scatter.pdf/png
  fig7_dse_speedup.pdf/png
  fig8_distribution_mismatch.pdf/png
  figC1_clf_within_comparison.pdf/png
  figC2_clf_xd_comparison.pdf/png
  figC3_clf_within_vs_xd.pdf/png
  figC4_reg_r2_comparison.pdf/png
  figC5_reg_xd_r2_comparison.pdf/png
  figC6_radar_comparison.pdf/png
  figC7_model_heatmap.pdf/png

To generate all figures:
  python3 scripts/generate_figures.py data/sweep_clean.csv
  python3 scripts/convert_figures.py   # PDF -> PNG for GitHub display
