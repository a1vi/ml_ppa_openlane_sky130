Place your actual data files here:
  - sweep_results.csv   (raw 1233-run sweep output from OpenLane)
  - sweep_clean.csv     (cleaned 1161-run dataset, output of clean_sweep_data.py)

To regenerate sweep_clean.csv:
  python3 scripts/clean_sweep_data.py data/sweep_results.csv data/sweep_clean.csv
