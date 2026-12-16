# Feature selection and machine learning for soil spectroscopy (LUCAS)

Code for the article "Prediction of Soil Laboratory Parameters from Visible–Near-Infrared and
Mid-Infrared Spectra Using Machine Learning and Explainable AI".

The code predicts eight soil laboratory parameters (N, P, K, OC, pH, CEC, clay and CaCO3) from
vis–NIR, MIR and fused vis–NIR+MIR spectra of 589 LUCAS 2009 topsoil samples. It compares 8 feature
selection options (7 methods and the full spectrum) with 9 regressors under nested cross-validation,
evaluates the best models by country and with leave-one-country-out validation, and explains them
with SHAP.

## Install

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The LUCAS spectra are not redistributed here. See [dataset/README.md](dataset/README.md)
for where to obtain them and where to put the files.

## Run

All commands run from the repository root.

```bash
# training: nested CV of all FS+ML combinations (resumable)
python training_code/run_all.py merge       --data-dir dataset --out-dir results
python training_code/run_all.py experiments --data-dir dataset --out-dir results

# evaluation: clip predictions to the training range, then tables, country analysis and SHAP
python eval_code/clip_predictions.py
python training_code/run_all.py summarize --data-dir dataset --out-dir results_clip
python training_code/run_all.py country   --data-dir dataset --out-dir results_clip
python training_code/run_all.py shap      --data-dir dataset --out-dir results_clip
python eval_code/make_table_s1.py
python eval_code/paper_numbers.py
```

Add `--quick` to the `run_all.py` commands for a smoke test. All settings are in
`training_code/fsml/config.py`. The results in the article were produced with Python 3.11 on CPU, seed 42.

## Layout

```
dataset/          data description (the CSV files go here)
training_code/
  run_all.py          stages: merge, experiments, summarize, country, shap
  fsml/               data loading, feature selection, regressors, metrics, country analysis, SHAP
eval_code/            clipping, Table S1 and the numbers quoted in the text (see eval_code/README.md)
```

## Citation

Prediction of Soil Laboratory Parameters from Visible–Near-Infrared and Mid-Infrared Spectra Using
Machine Learning and Explainable AI. Applied Sciences, under review.

## Licence

Apache License 2.0, see [LICENSE](LICENSE).
