"""Supplementary Table S1: mean and SD of all metrics for every parameter x input x FS x regressor."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # repository root
sys.path.insert(0, str(ROOT / "training_code"))     # the fsml package
import pandas as pd

s = pd.read_csv(ROOT / "results_clip" / "summary.csv")
assert len(s) == 8 * 3 * 70 and s["complete"].all(), "summary.csv is incomplete"
cols = ["target", "input", "fs", "model", "n_features"]
for k in ["R2", "RMSE", "MAE", "bias", "RPD", "RPIQ", "CCC"]:
    cols += [k, k + "_sd"]
o = s[cols].copy()
o["fs"] = o["fs"].fillna("None")  # "None" = full spectrum
for c in cols[5:]:
    o[c] = o[c].map(lambda v: float(f"{v:.4g}"))
o = o.rename(columns={"input": "spectral_input", "fs": "feature_selection", "model": "regressor",
                      "n_features": "n_features_mean"})
out = ROOT / "results_clip" / "supplementary" / "Table_S1.csv"
out.parent.mkdir(parents=True, exist_ok=True)
o.to_csv(out, index=False)
print("wrote", out, len(o), "rows")
