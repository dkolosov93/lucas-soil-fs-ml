"""SHAP explanations of the best FS+ML model of each parameter (refitted on all samples).

* XGB: exact TreeSHAP from XGBoost itself (pred_contribs).
* DT, RF: exact TreeSHAP from the shap package (falls back to the permutation estimator if
  shap is not installed).
* Other models: Monte Carlo Shapley values from antithetic permutations. Inputs with more than
  cfg.shap_max_groups features are explained as contiguous spectral windows.
* PCA and AE: SHAP values of the components / codes, projected back onto the wavelengths
  through the absolute loadings (PCA) or the mean absolute encoder Jacobian (AE).
SHAP values are on the scale the model was trained on (log(1+y) for log-transformed targets).
"""
from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from . import data as data_mod
from . import plotting as P
from .config import TARGET_ORDER, TARGET_PLOT, UNIT_PLOT, Config, model_label
from .experiments import fit_pipeline, n_threads_per_job
from .feature_selection import AEExtractor, PCAExtractor
from .reporting import figures_dir, load_best

log = logging.getLogger(__name__)
UNIT_TEXT = {"nm": "nm", "cm-1": "cm⁻¹"}


def shap_dir(cfg: Config) -> Path:
    return Path(cfg.out_dir) / "shap"


# feature naming
def feature_table(fs, info: pd.DataFrame) -> pd.DataFrame:
    """One row per model input: name, spectral block, position and unit (bands only)."""
    if fs.kind == "selection":
        sel = info.iloc[fs.support_].reset_index(drop=True)
        names = [f"{b} {p:g} {UNIT_TEXT.get(u, u)}" for b, p, u in
                 zip(sel["block"], sel["position"], sel["unit"])]
        return pd.DataFrame({"name": names, "block": sel["block"].to_numpy(),
                             "position": sel["position"].to_numpy(dtype=float),
                             "unit": sel["unit"].to_numpy()})
    prefix = "PC" if isinstance(fs, PCAExtractor) else "AE"
    k = fs.n_out
    return pd.DataFrame({"name": [f"{prefix}{i + 1}" for i in range(k)], "block": [""] * k,
                         "position": np.full(k, np.nan), "unit": [""] * k})


def make_groups(feat: pd.DataFrame, max_groups: int):
    """Contiguous windows of bands (within each spectral block) when there are too many inputs."""
    m = len(feat)
    if m <= max_groups or (feat["block"] == "").any():
        return [np.array([j]) for j in range(m)], list(feat["name"])
    groups, labels = [], []
    blocks = feat["block"].to_numpy()
    positions = feat["position"].to_numpy(dtype=float)
    for block in pd.unique(blocks):
        idx = np.flatnonzero(blocks == block)
        n_groups = max(1, int(round(max_groups * len(idx) / m)))
        unit = UNIT_TEXT.get(feat["unit"].iloc[idx[0]], feat["unit"].iloc[idx[0]])
        for part in np.array_split(idx, n_groups):
            if len(part) == 0:
                continue
            lo, hi = positions[part].min(), positions[part].max()
            label = f"{block} {lo:g}–{hi:g} {unit}" if len(part) > 1 else f"{block} {lo:g} {unit}"
            groups.append(part)
            labels.append(label)
    return groups, labels


# estimators
def tree_shap(model_name: str, model, Z: np.ndarray):
    """Exact per-feature SHAP values (n x M) and the base value, or None if unavailable."""
    if model_name == "XGB":
        import xgboost as xgb
        contrib = model.get_booster().predict(xgb.DMatrix(np.asarray(Z, dtype=np.float32)),
                                              pred_contribs=True)
        return np.asarray(contrib[:, :-1], dtype=float), float(contrib[0, -1])
    try:
        import shap
    except ImportError:
        log.warning("shap is not installed: %s is explained with permutation sampling", model_name)
        return None
    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(Z, check_additivity=False), dtype=float)
    if values.ndim == 3:                       # (n, M, 1) in some shap versions
        values = values[..., 0]
    return values, float(np.ravel(explainer.expected_value)[0])


def permutation_shap(predict, Z_explain: np.ndarray, background: np.ndarray, groups: list,
                     n_pairs: int, seed: int):
    """Shapley values of feature groups from antithetic permutations (Strumbelj & Kononenko).

    For each explained sample and permutation, groups are switched from background values to the
    sample's values one at a time; the mean change of the prediction over the background rows is the
    group's contribution. Each permutation is paired with its reverse.
    """
    rng = np.random.default_rng(seed)
    n_e, m = Z_explain.shape
    n_g, n_b = len(groups), len(background)
    phi = np.zeros((n_e, n_g))
    for i in range(n_e):
        x = Z_explain[i]
        contrib = np.zeros(n_g)
        for _ in range(n_pairs):
            perm = rng.permutation(n_g)
            for order in (perm, perm[::-1]):
                stack = np.broadcast_to(background, (n_g + 1, n_b, m)).copy()
                for step, g in enumerate(order, start=1):
                    stack[step:, :, groups[g]] = x[groups[g]]
                out = np.asarray(predict(stack.reshape(-1, m)), dtype=float).reshape(n_g + 1, n_b).mean(axis=1)
                contrib[order] += np.diff(out)
        phi[i] = contrib / (2 * n_pairs)
    base = float(np.mean(predict(background)))
    return phi, base


# one target
def explain_target(cfg: Config, dataset_file: str, target: str, combo: dict, threads: int) -> str:
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(max(1, threads))
    ds = joblib.load(dataset_file)
    input_name, fs_name, model_name = combo["input"], combo["fs"], combo["model"]
    X_all, info = ds["spectra"][input_name]
    y_all = ds["targets"][target].to_numpy(dtype=float)
    valid = np.flatnonzero(~np.isnan(y_all))
    X, y = X_all[valid], y_all[valid]
    forward, _inverse = data_mod.transform_pair(cfg.targets[target][3])
    seed = cfg.seed

    with threadpool_limits(limits=max(1, threads)):
        fs, model, params = fit_pipeline(fs_name, model_name, X, forward(y), cfg, seed, threads)
        Z = np.asarray(fs.transform(X), dtype=np.float32)
        feat = feature_table(fs, info)
        groups, labels = make_groups(feat, cfg.shap_max_groups)
        rng = np.random.default_rng(seed)

        exact = tree_shap(model_name, model, Z) if model_name in {"DT", "RF", "XGB"} else None
        if exact is not None:
            phi_cols, base = exact
            explained = np.arange(len(Z))
            phi = np.column_stack([phi_cols[:, g].sum(axis=1) for g in groups])
            method = "TreeSHAP"
        else:
            phi_cols = None
            n_e = min(cfg.shap_n_explain, len(Z))
            explained = np.sort(rng.choice(len(Z), n_e, replace=False))
            background = Z[rng.choice(len(Z), min(cfg.shap_n_background, len(Z)), replace=False)]
            phi, base = permutation_shap(model.predict, Z[explained], background, groups,
                                         cfg.shap_permutations, seed)
            method = "permutation (antithetic)"

        # feature values used to colour the beeswarm: group means of standardised inputs
        sd = Z.std(axis=0)
        Zs = (Z - Z.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
        values = np.column_stack([Zs[explained][:, g].mean(axis=1) for g in groups])

        # importance of every model input, then of every wavelength
        if phi_cols is not None:
            col_imp = np.abs(phi_cols).mean(axis=0)
        else:
            col_imp = np.zeros(Z.shape[1])
            group_imp = np.abs(phi).mean(axis=0)
            for g, imp in zip(groups, group_imp):
                col_imp[g] = imp / len(g)
        band_imp = spectral_importance(fs, col_imp, X)

    out = shap_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"shap_{target}.npz", shap_values=phi, feature_values=values,
                        labels=np.array(labels), explained=valid[explained], base_value=base)
    (pd.DataFrame({"feature": labels, "mean_abs_shap": np.abs(phi).mean(axis=0)})
       .sort_values("mean_abs_shap", ascending=False)
       .to_csv(out / f"importance_{target}.csv", index=False))
    band_table = info[["block", "position", "unit"]].copy()
    band_table["importance"] = band_imp
    band_table.to_csv(out / f"spectral_importance_{target}.csv", index=False)
    (out / f"best_model_{target}.json").write_text(json.dumps(
        {"target": target, "input": input_name, "fs": fs_name, "model": model_name,
         "params": {k: str(v) for k, v in params.items()}, "n_inputs": int(Z.shape[1]),
         "n_groups": len(groups), "n_explained": int(len(explained)), "method": method,
         "base_value": base, "scale": cfg.targets[target][3] or "original"}, indent=2))

    title = f"{TARGET_PLOT[target]}: {input_name}, {fs_name} + {model_label(model_name)}"
    unit = UNIT_PLOT.get(cfg.targets[target][2], "")
    xlabel = ("SHAP value (log(1+y) scale)" if cfg.targets[target][3] == "log1p"
              else "SHAP value" + (f" ({unit})" if unit else ""))
    plot_beeswarm(phi, values, labels, cfg.shap_top_features, title, xlabel,
                  figures_dir(cfg) / f"fig_shap_beeswarm_{target}.pdf", seed)
    dense = fs.kind == "extraction" or fs_name == "None"
    plot_spectral_importance(ds, input_name, info, band_imp, dense, title,
                             figures_dir(cfg) / f"fig_shap_spectrum_{target}.pdf")
    return f"{target}: {method}, {Z.shape[1]} inputs, {len(groups)} groups, {len(explained)} samples"


def spectral_importance(fs, col_imp: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Importance of every wavelength of the input (zero for bands not selected)."""
    p = X.shape[1]
    if fs.kind == "selection":
        band = np.zeros(p)
        band[fs.support_] = col_imp
        return band
    if isinstance(fs, PCAExtractor):
        return np.abs(fs.loadings_).T @ col_imp
    if isinstance(fs, AEExtractor):
        return fs.mean_abs_jacobian(X).T @ col_imp
    return np.zeros(p)


# plots
def swarm_offsets(x: np.ndarray, rng, width: float = 0.38, nbins: int = 40) -> np.ndarray:
    """Vertical offsets that spread points with similar SHAP values (simple beeswarm)."""
    if len(x) < 2 or np.ptp(x) == 0:
        return np.zeros(len(x))
    bins = np.floor((x - x.min()) / np.ptp(x) * (nbins - 1)).astype(int)
    off = np.zeros(len(x))
    for b in np.unique(bins):
        idx = rng.permutation(np.flatnonzero(bins == b))
        off[idx] = np.arange(len(idx)) - (len(idx) - 1) / 2
    biggest = np.abs(off).max()
    return off / biggest * width if biggest > 0 else off


def plot_beeswarm(phi, values, labels, top, title, xlabel, path, seed) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    P.setup()
    rng = np.random.default_rng(seed)
    order = np.argsort(-np.abs(phi).mean(axis=0))[:top][::-1]      # most important on top
    fig, ax = plt.subplots(figsize=(3.6, 0.22 * len(order) + 1.0))
    for row, j in enumerate(order):
        v = values[:, j]
        lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
        c = np.clip((v - lo) / (hi - lo), 0, 1) if hi > lo else np.full(len(v), 0.5)
        ax.scatter(phi[:, j], row + swarm_offsets(phi[:, j], rng), c=c, cmap=P.DIVERGING, vmin=0, vmax=1,
                   s=5, linewidths=0, alpha=0.9, rasterized=True)
    ax.axvline(0, color=P.GREY_LINE, linewidth=0.7)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels[j] for j in order])
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, fontsize=7, color=P.TEXT2)
    cbar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=P.DIVERGING), ax=ax, pad=0.02,
                        aspect=30, ticks=[0, 1])
    cbar.ax.set_yticklabels(["Low", "High"])
    cbar.set_label("Feature value", fontsize=6.5)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    P.save(fig, path)


def plot_spectral_importance(ds, input_name, info, band_imp, dense, title, path) -> None:
    import matplotlib.pyplot as plt
    P.setup()
    blocks = input_name.split("+")
    imp = band_imp / band_imp.max() if np.nanmax(band_imp) > 0 else band_imp
    fig, axes = plt.subplots(2, len(blocks), figsize=(3.6 if len(blocks) == 1 else 5.0, 2.4),
                             sharex="col", squeeze=False,
                             gridspec_kw={"height_ratios": [1, 1.5], "hspace": 0.08})
    for col, block in enumerate(blocks):
        mask = (info["block"] == block).to_numpy()
        x = info.loc[mask, "position"].to_numpy(dtype=float)
        spec, spec_info = ds["preprocessed"][block]
        ax_s, ax_i = axes[0, col], axes[1, col]
        ax_s.plot(spec_info["position"].to_numpy(dtype=float), spec.mean(axis=0), color=P.GREY_LINE,
                  linewidth=0.9)
        ax_s.set_ylabel("Mean spectrum" if col == 0 else "")
        ax_s.tick_params(labelbottom=False)
        ax_s.set_title(block, fontsize=7)
        values = imp[mask]
        if dense:
            ax_i.fill_between(x, 0, values, color=P.BLUE_LIGHT, linewidth=0)
            ax_i.plot(x, values, color=P.BLUE, linewidth=0.9)
        else:
            nz = values > 0
            ax_i.vlines(x[nz], 0, values[nz], color=P.BLUE, linewidth=0.9)
            ax_i.scatter(x[nz], values[nz], s=5, color=P.BLUE, zorder=3)
        ax_i.set_ylim(0, 1.05)
        ax_i.set_ylabel("Relative mean |SHAP|" if col == 0 else "")
        P.spectral_axis(ax_i, block)
    fig.suptitle(title, fontsize=7, color=P.TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    P.save(fig, path)


# run
def run(cfg: Config) -> None:
    data_mod.load(cfg)
    dataset_file = str(data_mod.dataset_path(cfg))
    best = load_best(cfg)
    jobs = []
    for t in [t for t in TARGET_ORDER if t in cfg.targets and t in set(best["target"])]:
        jobs.append((t, best[best["target"] == t].iloc[0][["input", "fs", "model"]].to_dict()))
    if not jobs:
        log.warning("no best models found: run the experiments first")
        return
    n_par, _ = n_threads_per_job(cfg)
    n_jobs = max(1, min(len(jobs), n_par))
    threads = max(1, n_par // n_jobs)
    log.info("SHAP for %d parameters, %d in parallel with %d threads each", len(jobs), n_jobs, threads)
    for line in Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
            delayed(explain_target)(cfg, dataset_file, t, combo, threads) for t, combo in jobs):
        log.info(line)
