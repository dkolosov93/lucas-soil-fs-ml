"""Nested cross-validation of every feature-selection x regression combination.

One job = one target x input x repeat x outer fold. Each job writes its own CSV files, so a long
run can be stopped and restarted: finished jobs are skipped.
"""
from __future__ import annotations

import json
import logging
import os
import time
import traceback
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV, KFold
from threadpoolctl import threadpool_limits

from . import data as data_mod
from .config import Config
from .feature_selection import make_selector
from .metrics import METRICS, regression_metrics
from .models import make_model

log = logging.getLogger(__name__)

RESULT_COLUMNS = (["target", "input", "repeat", "fold", "fs", "model", "status", "n_features",
                   "n_train", "n_test", "fs_seconds", "fit_seconds", "params"] + METRICS)
PRED_COLUMNS = ["id", "country", "target", "input", "fs", "model", "repeat", "fold", "y_true",
                "y_pred"]


def safe(name: str) -> str:
    return name.replace("+", "-")


def raw_dir(cfg: Config) -> Path:
    return Path(cfg.out_dir) / "raw"


def n_threads_per_job(cfg: Config) -> tuple[int, int]:
    """(parallel jobs, threads per job)."""
    cpus = os.cpu_count() or 1
    n_jobs = cfg.n_jobs if cfg.n_jobs > 0 else cpus
    return n_jobs, (1 if n_jobs > 1 else cpus)


def fit_model(model_name: str, Z: np.ndarray, y: np.ndarray, cfg: Config, seed: int, threads: int):
    """Fit one regressor, tuning its grid (if any) by inner cross-validation."""
    est, grid = make_model(model_name, Z.shape[1], cfg, seed, threads)
    if grid:
        search = GridSearchCV(est, grid, scoring="neg_root_mean_squared_error", n_jobs=1, refit=True,
                              cv=KFold(cfg.inner_folds, shuffle=True, random_state=seed))
        search.fit(Z, y)
        return search.best_estimator_, search.best_params_
    return est.fit(Z, y), {}


def fit_pipeline(fs_name: str, model_name: str, X: np.ndarray, y_t: np.ndarray, cfg: Config,
                 seed: int, threads: int = 1):
    """Feature selection then regression, both on the given (training) data only."""
    fs = make_selector(fs_name, cfg, seed).fit(X, y_t)
    Z = fs.transform(X)
    model, params = fit_model(model_name, Z, y_t, cfg, seed, threads)
    return fs, model, params


def outer_splits(n_valid: int, cfg: Config, repeat: int):
    return list(KFold(cfg.outer_folds, shuffle=True, random_state=cfg.seed + repeat).split(np.arange(n_valid)))


def run_job(cfg: Config, dataset_file: str, target: str, input_name: str, repeat: int, fold: int,
            threads: int) -> str:
    tag = f"{target}__{safe(input_name)}__r{repeat}__f{fold}"
    out = raw_dir(cfg)
    done = out / f"metrics__{tag}.csv"
    if done.exists():
        return f"{tag}: already done"
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(max(1, threads))

    ds = joblib.load(dataset_file)
    X_all, info = ds["spectra"][input_name]
    y_all = ds["targets"][target].to_numpy(dtype=float)
    meta = ds["meta"]
    valid = np.flatnonzero(~np.isnan(y_all))
    tr_pos, te_pos = outer_splits(len(valid), cfg, repeat)[fold]
    tr, te = valid[tr_pos], valid[te_pos]
    forward, inverse = data_mod.transform_pair(cfg.targets[target][3])
    y_tr_t = forward(y_all[tr])
    seed = cfg.seed + 1000 * repeat + fold

    rows, preds, selected = [], [], {}
    with threadpool_limits(limits=max(1, threads)):
        for fs_name in cfg.feature_selection:
            t0 = time.time()
            try:
                fs = make_selector(fs_name, cfg, seed).fit(X_all[tr], y_tr_t)
                Z_tr, Z_te = fs.transform(X_all[tr]), fs.transform(X_all[te])
            except Exception:  # noqa: BLE001 - record and continue
                log.error("%s %s failed:\n%s", tag, fs_name, traceback.format_exc())
                continue
            fs_time = time.time() - t0
            if fs.kind == "selection":
                selected[fs_name] = info["feature"].iloc[fs.support_].tolist()
            for model_name in cfg.models:
                if (fs_name, model_name) in cfg.skip:
                    continue
                t1 = time.time()
                try:
                    model, params = fit_model(model_name, Z_tr, y_tr_t, cfg, seed, threads)
                    # clip to the training range: one extrapolated log-scale prediction explodes after expm1
                    pred = np.clip(inverse(model.predict(Z_te)), y_all[tr].min(), y_all[tr].max())
                    status = "ok" if np.all(np.isfinite(pred)) else "failed"
                except Exception:  # noqa: BLE001
                    log.error("%s %s+%s failed:\n%s", tag, fs_name, model_name, traceback.format_exc())
                    pred, params, status = np.full(len(te), np.nan), {}, "failed"
                row = {"target": target, "input": input_name, "repeat": repeat, "fold": fold,
                       "fs": fs_name, "model": model_name, "status": status,
                       "n_features": Z_tr.shape[1], "n_train": len(tr), "n_test": len(te),
                       "fs_seconds": round(fs_time, 3), "fit_seconds": round(time.time() - t1, 3),
                       "params": json.dumps(params, default=str)}
                if status == "ok":
                    row.update(regression_metrics(y_all[te], pred))
                rows.append(row)
                preds.append(pd.DataFrame({
                    "id": meta["id"].to_numpy()[te], "country": meta["country"].to_numpy()[te],
                    "target": target, "input": input_name, "fs": fs_name, "model": model_name,
                    "repeat": repeat, "fold": fold, "y_true": y_all[te], "y_pred": pred}))

    out.mkdir(parents=True, exist_ok=True)
    pred_df = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame(columns=PRED_COLUMNS)
    pred_df.to_csv(out / f"predictions__{tag}.csv.gz", index=False)
    (out / f"selected__{tag}.json").write_text(json.dumps(selected))
    pd.DataFrame(rows, columns=RESULT_COLUMNS).to_csv(done, index=False)   # last: marks the job done
    return f"{tag}: {len(rows)} combinations"


def run_all(cfg: Config) -> None:
    data_mod.load(cfg)                      # merges and caches the dataset if needed
    dataset_file = str(data_mod.dataset_path(cfg))
    jobs = [(t, i, r, f) for t in cfg.targets for i in cfg.inputs
            for r in range(cfg.repeats) for f in range(cfg.outer_folds)]
    n_jobs, threads = n_threads_per_job(cfg)
    log.info("%d jobs (%d targets x %d inputs x %d repeats x %d folds), %d in parallel",
             len(jobs), len(cfg.targets), len(cfg.inputs), cfg.repeats, cfg.outer_folds, n_jobs)
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
        delayed(run_job)(cfg, dataset_file, t, i, r, f, threads) for t, i, r, f in jobs)
    for line in results:
        log.info(line)


def load_results(cfg: Config) -> pd.DataFrame:
    files = sorted(raw_dir(cfg).glob("metrics__*.csv"))
    if not files:
        raise FileNotFoundError(f"no results in {raw_dir(cfg)}; run the experiments first")
    # fs "None" (full spectrum) must not be parsed as NaN
    frames = [f for f in (pd.read_csv(f, keep_default_na=False, na_values=["", "NA", "NaN", "nan"]) for f in files) if len(f)]
    if not frames:
        raise FileNotFoundError(f"the result files in {raw_dir(cfg)} are empty (all fits failed?)")
    df = pd.concat(frames, ignore_index=True)
    return df[df["target"].isin(list(cfg.targets)) & df["input"].isin(cfg.inputs)
              & df["fs"].isin(cfg.feature_selection) & df["model"].isin(cfg.models)]


def load_predictions(cfg: Config, target: str, input_name: str, fs: str, model: str) -> pd.DataFrame:
    """Out-of-fold predictions of one combination, all repeats and folds."""
    files = sorted(raw_dir(cfg).glob(f"predictions__{target}__{safe(input_name)}__r*__f*.csv.gz"))
    if not files:
        raise FileNotFoundError(f"no predictions for {target} / {input_name}")
    df = pd.concat([pd.read_csv(f, dtype={"id": str}, keep_default_na=False, na_values=["", "NA", "NaN", "nan"]) for f in files], ignore_index=True)
    return df[(df["fs"] == fs) & (df["model"] == model)]
