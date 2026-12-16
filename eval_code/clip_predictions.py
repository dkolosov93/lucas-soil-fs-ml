"""Recompute fold metrics with predictions clipped to the training-fold target range (no refit:
inner CV scores on the transformed scale, so clipping only the outer predictions equals a rerun)."""
import glob, os, shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # repository root
sys.path.insert(0, str(ROOT / "training_code"))     # the fsml package
import joblib, numpy as np, pandas as pd
import run_all
from fsml import data as data_mod
from fsml.experiments import outer_splits
from fsml.metrics import regression_metrics

os.chdir(ROOT)  # the dataset cache name depends on the resolved --data-dir
src, dst = Path("results"), Path("results_clip")
cfg = run_all.build_config(run_all.parse_args(["experiments", "--data-dir", "dataset", "--out-dir", "results"]))
ds = joblib.load(data_mod.dataset_path(cfg))
(dst / "raw").mkdir(parents=True, exist_ok=True)
for sub in ["cache", "data"]:
    if (src / sub).exists() and not (dst / sub).exists():
        shutil.copytree(src / sub, dst / sub)
ids = ds["meta"]["id"].to_numpy()
maxdiff, nclip, nrows, changed, ncombo = 0.0, 0, 0, 0, 0
for mf in sorted(glob.glob(str(src / "raw" / "metrics__*.csv"))):
    tag = Path(mf).name[len("metrics__"):-4]
    m = pd.read_csv(mf, keep_default_na=False, na_values=["", "nan", "NaN"])  # FS "None" is a name, not NA
    p = pd.read_csv(src / "raw" / f"predictions__{tag}.csv.gz", keep_default_na=False, na_values=["", "nan", "NaN"])
    target, repeat, fold = m["target"].iloc[0], int(m["repeat"].iloc[0]), int(m["fold"].iloc[0])
    y_all = ds["targets"][target].to_numpy(dtype=float)
    valid = np.flatnonzero(~np.isnan(y_all))
    tr_pos, te_pos = outer_splits(len(valid), cfg, repeat)[fold]
    tr, te = valid[tr_pos], valid[te_pos]
    lo, hi = y_all[tr].min(), y_all[tr].max()
    out = []
    for (fs, model), g in p.groupby(["fs", "model"], sort=False):
        assert (g["id"].astype(str).to_numpy() == ids[te].astype(str)).all(), tag
        assert np.allclose(g["y_true"].to_numpy(), y_all[te]), tag
        i = m.index[(m["fs"] == fs) & (m["model"] == model)]
        assert len(i) == 1, (tag, fs, model)
        i = i[0]; ncombo += 1
        if m.at[i, "status"] == "ok":
            old = regression_metrics(y_all[te], g["y_pred"].to_numpy())
            maxdiff = max(maxdiff, abs(old["R2"] - m.at[i, "R2"]) / max(1.0, abs(m.at[i, "R2"])))
        pc = np.clip(g["y_pred"].to_numpy(), lo, hi)
        nclip += int((pc != g["y_pred"].to_numpy()).sum()); nrows += len(pc)
        if np.all(np.isfinite(pc)):
            new = regression_metrics(y_all[te], pc)
            changed += int(m.at[i, "status"] != "ok" or abs(new["R2"] - m.at[i, "R2"]) > 1e-12)
            for k, v in new.items():
                m.at[i, k] = v
            m.at[i, "status"] = "ok"
        g = g.copy(); g["y_pred"] = pc; out.append(g)
    pd.concat(out).to_csv(dst / "raw" / f"predictions__{tag}.csv.gz", index=False)
    shutil.copy(src / "raw" / f"selected__{tag}.json", dst / "raw")
    m.to_csv(dst / "raw" / f"metrics__{tag}.csv", index=False)
assert (dst / "raw").exists()
print(f"validation max rel diff R2 (unclipped recompute vs saved): {maxdiff:.2e}")
print("combos", ncombo)
print(f"clipped predictions: {nclip}/{nrows} ({100*nclip/nrows:.2f}%), fold rows changed: {changed}")
