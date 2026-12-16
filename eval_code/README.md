# Evaluation code

Run from the repository root after training (`results/raw/` filled by `run_all.py experiments`).

| Script / step | What it does | Output |
|---|---|---|
| `clip_predictions.py` | clips each out-of-fold prediction to the target range of its training fold and recomputes the fold metrics | `results_clip/raw/` |
| `run_all.py summarize` | mean metrics, best models, ranks, Friedman/Nemenyi tests | `results_clip/summary.csv`, `results_clip/tables/`, `results_clip/figures/` |
| `run_all.py country` | per-country RMSE + Kruskal–Wallis, leave-one-country-out (LOCO) validation | `results_clip/location/`, `results_clip/tables/tab_country_cv_rows.tex`, `results_clip/tables/tab_loco_rows.tex` |
| `run_all.py shap` | SHAP of the best model per parameter | `results_clip/shap/` |
| `make_table_s1.py` | Supplementary Table S1 | `results_clip/supplementary/Table_S1.csv` |
| `paper_numbers.py` | prints the numbers quoted in the text | stdout |

## Paper tables and figures

All paths are relative to `results_clip/`.

| Paper | File |
|---|---|
| Table 5 (best FS+ML per parameter) | `tables/tab_best_rows.tex` |
| Table 6 (RMSE by country) | `tables/tab_country_cv_rows.tex` |
| Table 7 (LOCO) | `tables/tab_loco_rows.tex` |
| Figure 2 (spectra) | `figures/fig_spectra.pdf` |
| Figure 3 (SHAP beeswarms) | `figures/fig_shap_beeswarm_<parameter>.pdf` |
| Table S1 (Supplementary) | `supplementary/Table_S1.csv` |
