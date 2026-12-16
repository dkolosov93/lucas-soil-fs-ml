"""Effect of location for the best FS+ML model of each parameter.

1. per-country errors of the random cross-validation (out-of-fold) and Kruskal-Wallis test;
2. leave-one-country-out (LOCO) validation;
3. location covariates: a second-stage random forest on the out-of-fold prediction alone,
   with coordinates, or with the country;
4. Moran's I of the out-of-fold residuals (inverse-distance weights, permutation test).
"""
from __future__ import annotations

import logging
import math
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from . import data as data_mod
from . import plotting as P
from .config import TARGET_ORDER, TARGET_PLOT, TARGET_TEX, UNIT_PLOT, Config
from .experiments import fit_pipeline, n_threads_per_job
from .metrics import regression_metrics
from .reporting import (figures_dir, fmt, fmt_p, fmt_sig, load_best, oof_predictions, write_rows)

log = logging.getLogger(__name__)
EARTH_RADIUS_KM = 6371.0


def location_dir(cfg: Config) -> Path:
    return Path(cfg.out_dir) / "location"


def country_groups(meta: pd.DataFrame, cfg: Config):
    counts = meta["country"].value_counts()
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    big = [c for c, n in ordered if n >= cfg.min_country_samples]
    small = [c for c, n in ordered if n < cfg.min_country_samples]
    return big, small, counts


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2))) if len(y_true) else float("nan")


# 1. per-country errors
def per_country(cfg: Config, oof: dict, big: list, small: list, counts: pd.Series) -> pd.DataFrame:
    rows = []
    for t, df in oof.items():
        groups = [(c, df["country"] == c) for c in big]
        if small:
            groups.append((f"Other ({len(small)} countries)", df["country"].isin(small)))
        groups.append(("All", pd.Series(True, index=df.index)))
        for name, mask in groups:
            d = df[mask]
            rows.append({"target": t, "country": name, "n": int(mask.sum()),
                         "rmse": rmse(d["y_true"], d["y_pred"]),
                         "bias": float((d["y_pred"] - d["y_true"]).mean()) if len(d) else np.nan})
        abs_err = [np.abs(df.loc[df["country"] == c, "y_pred"] - df.loc[df["country"] == c, "y_true"])
                   for c in big]
        p = np.nan
        if len(abs_err) >= 2 and all(len(a) > 0 for a in abs_err):
            try:
                p = float(stats.kruskal(*abs_err).pvalue)
            except ValueError:
                p = np.nan
        rows.append({"target": t, "country": "Kruskal-Wallis p", "n": np.nan, "rmse": p, "bias": np.nan})
    return pd.DataFrame(rows)


def table_country_cv(cfg: Config, table: pd.DataFrame, big: list, small: list, counts: pd.Series) -> None:
    def cell(country, t, p_value=False):
        r = table[(table["target"] == t) & (table["country"] == country)]
        if r.empty:
            return "--"
        return fmt_p(r["rmse"].iloc[0]) if p_value else fmt_sig(r["rmse"].iloc[0])

    lines = []
    for c in big:
        lines.append(f"{c} & {int(counts[c])} & " + " & ".join(cell(c, t) for t in TARGET_ORDER) + " \\\\\n")
    if small:
        name = f"Other ({len(small)} countries)"
        n_small = int(sum(counts[c] for c in small))
        lines.append(f"{name} & {n_small} & " + " & ".join(cell(name, t) for t in TARGET_ORDER) + " \\\\\n")
    lines.append("\\midrule\n")
    lines.append(f"All & {int(counts.sum())} & " + " & ".join(cell("All", t) for t in TARGET_ORDER) + " \\\\\n")
    lines.append("Kruskal--Wallis $p$ & & " +
                 " & ".join(cell("Kruskal-Wallis p", t, True) for t in TARGET_ORDER) + " \\\\\n")
    write_rows(cfg, "tab_country_cv_rows", lines, "Per-country RMSE, random CV (python run_all.py country)")


# 2. leave-one-country-out
def _loco_file(cfg: Config, target: str, country: str) -> Path:
    return location_dir(cfg) / "loco" / f"loco__{target}__{country.replace(' ', '_')}.csv"


def loco_job(cfg: Config, dataset_file: str, target: str, combo: dict, country: str, threads: int) -> str:
    out = _loco_file(cfg, target, country)
    if out.exists():
        return f"{target}/{country}: already done"
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(max(1, threads))
    ds = joblib.load(dataset_file)
    X, _info = ds["spectra"][combo["input"]]
    y = ds["targets"][target].to_numpy(dtype=float)
    meta = ds["meta"]
    valid = ~np.isnan(y)
    test = valid & (meta["country"].to_numpy() == country)
    train = valid & ~test
    forward, inverse = data_mod.transform_pair(cfg.targets[target][3])
    with threadpool_limits(limits=max(1, threads)):
        fs, model, _params = fit_pipeline(combo["fs"], combo["model"], X[train], forward(y[train]),
                                          cfg, cfg.seed, threads)
        pred = np.clip(inverse(model.predict(fs.transform(X[test]))), y[train].min(), y[train].max())
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": meta["id"].to_numpy()[test], "country": country, "target": target,
                  "y_true": y[test], "y_pred": pred}).to_csv(out, index=False)
    return f"{target}/{country}: {int(test.sum())} test samples"


def run_loco(cfg: Config, best: pd.DataFrame, big: list) -> pd.DataFrame:
    dataset_file = str(data_mod.dataset_path(cfg))
    jobs = []
    for t in [t for t in TARGET_ORDER if t in cfg.targets and t in set(best["target"])]:
        combo = best[best["target"] == t].iloc[0][["input", "fs", "model"]].to_dict()
        jobs += [(t, combo, c) for c in big]
    n_jobs, threads = n_threads_per_job(cfg)
    log.info("LOCO: %d fits (%d parameters x %d countries), %d in parallel",
             len(jobs), len(jobs) // max(1, len(big)), len(big), n_jobs)
    for line in Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
            delayed(loco_job)(cfg, dataset_file, t, combo, c, threads) for t, combo, c in jobs):
        log.info(line)
    files = [_loco_file(cfg, t, c) for t, _combo, c in jobs]
    frames = [pd.read_csv(f, dtype={"id": str}) for f in files if f.exists()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["id", "country", "target", "y_true", "y_pred"])


def loco_summary(oof: dict, loco: pd.DataFrame, big: list) -> pd.DataFrame:
    rows = []
    for t, df in oof.items():
        for c in big:
            lo = loco[(loco["target"] == t) & (loco["country"] == c)]
            cv = df[df["country"] == c]
            r_loco, r_cv = rmse(lo["y_true"], lo["y_pred"]), rmse(cv["y_true"], cv["y_pred"])
            rows.append({"target": t, "country": c, "n": len(lo), "rmse_cv": r_cv, "rmse_loco": r_loco,
                         "ratio": r_loco / r_cv if r_cv > 0 else np.nan,
                         "r2_loco": regression_metrics(lo["y_true"], lo["y_pred"])["R2"] if len(lo) > 1 else np.nan,
                         "bias_loco": float((lo["y_pred"] - lo["y_true"]).mean()) if len(lo) else np.nan})
    return pd.DataFrame(rows)


def table_loco(cfg: Config, summary: pd.DataFrame, big: list, counts: pd.Series) -> None:
    lines = []
    for c in big:
        cells = []
        for t in TARGET_ORDER:
            r = summary[(summary["target"] == t) & (summary["country"] == c)]
            if r.empty or not np.isfinite(r["rmse_loco"].iloc[0]):
                cells.append("--")
            else:
                cells.append(f"{fmt_sig(r['rmse_loco'].iloc[0])} ({fmt(r['ratio'].iloc[0], 2)})")
        lines.append(f"{c} & {int(counts[c])} & " + " & ".join(cells) + " \\\\\n")
    means = []
    for t in TARGET_ORDER:
        r = summary.loc[summary["target"] == t, "ratio"].dropna()
        means.append(fmt(r.mean(), 2) if len(r) else "--")
    lines.append("\\midrule\nMean ratio & & " + " & ".join(means) + " \\\\\n")
    write_rows(cfg, "tab_loco_rows", lines, "Leave-one-country-out RMSE and ratio (python run_all.py country)")


# 3-4. location covariates and Moran's I
def haversine_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    phi, lam = np.radians(lat), np.radians(lon)
    dphi = phi[:, None] - phi[None, :]
    dlam = lam[:, None] - lam[None, :]
    a = np.sin(dphi / 2) ** 2 + np.cos(phi)[:, None] * np.cos(phi)[None, :] * np.sin(dlam / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def morans_i(values: np.ndarray, lat: np.ndarray, lon: np.ndarray, permutations: int, seed: int):
    """Moran's I with weights 1/max(d, 1 km); one-sided permutation p-value (positive autocorrelation)."""
    ok = np.isfinite(values) & np.isfinite(lat) & np.isfinite(lon)
    z = values[ok] - values[ok].mean()
    n = len(z)
    if n < 3 or np.allclose(z, 0):
        return np.nan, np.nan
    w = 1.0 / np.maximum(haversine_matrix(lat[ok], lon[ok]), 1.0)
    np.fill_diagonal(w, 0.0)
    s0 = w.sum()
    denom = z @ z

    def stat(v):
        return n / s0 * (v @ (w @ v)) / denom

    observed = stat(z)
    rng = np.random.default_rng(seed)
    greater = sum(stat(z[rng.permutation(n)]) >= observed for _ in range(permutations))
    return float(observed), float((greater + 1) / (permutations + 1))


def stage2(cfg: Config, features: np.ndarray, y: np.ndarray, threads: int) -> np.ndarray:
    pred = np.zeros(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=cfg.seed + 7).split(features):
        rf = RandomForestRegressor(n_estimators=cfg.stage2_trees, min_samples_leaf=cfg.stage2_min_leaf,
                                   random_state=cfg.seed, n_jobs=threads)
        rf.fit(features[tr], y[tr])
        pred[te] = rf.predict(features[te])
    return pred


def location_effect(cfg: Config, oof: dict, meta: pd.DataFrame) -> pd.DataFrame:
    threads, _ = n_threads_per_job(cfg)   # runs in the main process: use all allowed cores
    rows = []
    coords = meta[["id", "lat", "lon"]].copy()
    coords["id"] = coords["id"].astype(str)
    for t, df in oof.items():
        d = df.merge(coords, on="id", how="left")
        y = d["y_true"].to_numpy(dtype=float)
        yhat = d["y_pred"].to_numpy(dtype=float)
        lat = d["lat"].to_numpy(dtype=float)
        lon = d["lon"].to_numpy(dtype=float)
        moran, p = morans_i(yhat - y, lat, lon, cfg.moran_permutations, cfg.seed)
        lat_f = np.where(np.isfinite(lat), lat, np.nanmean(lat))
        lon_f = np.where(np.isfinite(lon), lon, np.nanmean(lon))
        onehot = pd.get_dummies(d["country"]).to_numpy(dtype=float)
        variants = {"recal": yhat[:, None],
                    "coord": np.column_stack([yhat, lat_f, lon_f]),
                    "country": np.column_stack([yhat, onehot])}
        res = {"target": t, "moran_I": moran, "moran_p": p,
               "R2_spectra": regression_metrics(y, yhat)["R2"], "RMSE_spectra": rmse(y, yhat)}
        for name, feats in variants.items():
            pred = stage2(cfg, feats, y, threads)
            res[f"R2_{name}"] = regression_metrics(y, pred)["R2"]
            res[f"RMSE_{name}"] = rmse(y, pred)
        rows.append(res)
        log.info("location effect %s: Moran's I = %.3f (p = %.3f)", t, moran, p)
    return pd.DataFrame(rows)


def table_location(cfg: Config, loc: pd.DataFrame) -> None:
    lines = []
    for t in TARGET_ORDER:
        r = loc[loc["target"] == t]
        if r.empty:
            lines.append(f"{TARGET_TEX[t]} & " + " & ".join(["--"] * 9) + " \\\\\n")
            continue
        r = r.iloc[0]
        lines.append(" & ".join([TARGET_TEX[t], fmt(r["moran_I"], 3), fmt_p(r["moran_p"]),
                                 fmt(r["R2_spectra"], 2), fmt(r["R2_recal"], 2), fmt(r["R2_coord"], 2),
                                 fmt(r["R2_country"], 2), fmt_sig(r["RMSE_spectra"]),
                                 fmt_sig(r["RMSE_coord"]), fmt_sig(r["RMSE_country"])]) + " \\\\\n")
    write_rows(cfg, "tab_location_rows", lines, "Location effect (python run_all.py country)")


# figures
def _group_labels(df: pd.DataFrame, big: list, small: list):
    labels = list(big) + (["Other"] if small else [])
    groups = [df[df["country"] == c] for c in big]
    if small:
        groups.append(df[df["country"].isin(small)])
    return labels, groups


def _boxplots(cfg: Config, data: dict, big: list, small: list, value, ylabel, name: str, zero_line: bool):
    import matplotlib.pyplot as plt
    P.setup()
    targets = [t for t in TARGET_ORDER if t in data]
    if not targets:
        return
    ncols = 4
    nrows = int(math.ceil(len(targets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0, 2.3 * nrows + 0.3), squeeze=False)
    for ax in axes.ravel()[len(targets):]:
        ax.set_visible(False)
    for ax, letter, t in zip(axes.ravel(), "abcdefghijkl", targets):
        labels, groups = _group_labels(data[t], big, small)
        values = [value(g).dropna().to_numpy() for g in groups]
        keep = [i for i, v in enumerate(values) if len(v)]
        ax.boxplot([values[i] for i in keep], patch_artist=True, widths=0.6, showfliers=True,
                   medianprops={"color": P.BLUE, "linewidth": 1.2},
                   boxprops={"facecolor": P.BLUE_LIGHT, "edgecolor": P.BLUE, "linewidth": 0.6},
                   whiskerprops={"color": P.BLUE, "linewidth": 0.6},
                   capprops={"color": P.BLUE, "linewidth": 0.6},
                   flierprops={"marker": "o", "markersize": 2, "markerfacecolor": P.GREY_LINE,
                               "markeredgecolor": "none"})
        ax.set_xticks(range(1, len(keep) + 1))
        ax.set_xticklabels([labels[i] for i in keep], rotation=45, ha="right")
        if zero_line:
            ax.axhline(0, color=P.GREY_LINE, linewidth=0.8, linestyle=(0, (4, 3)))
        elif cfg.targets[t][3] == "log1p":
            ax.set_yscale("symlog", linthresh=1.0)
        unit = UNIT_PLOT.get(cfg.targets[t][2], "")
        ax.set_ylabel(ylabel(t, unit))
        ax.set_title(TARGET_PLOT[t])
        ax.grid(axis="x", visible=False)
        P.panel_label(ax, letter)
    fig.tight_layout()
    P.save(fig, figures_dir(cfg) / name)


def fig_country_targets(cfg: Config, ds: dict, big: list, small: list) -> None:
    data = {}
    for t in [t for t in TARGET_ORDER if t in cfg.targets]:
        data[t] = pd.DataFrame({"country": ds["meta"]["country"].to_numpy(),
                                "y": ds["targets"][t].to_numpy(dtype=float)})
    _boxplots(cfg, data, big, small, lambda g: g["y"],
              lambda t, unit: f"{TARGET_PLOT[t]}" + (f" ({unit})" if unit else ""),
              "fig_country_targets.pdf", zero_line=False)


def fig_country_errors(cfg: Config, oof: dict, big: list, small: list) -> None:
    _boxplots(cfg, oof, big, small, lambda g: g["y_pred"] - g["y_true"],
              lambda t, unit: "Error" + (f" ({unit})" if unit else ""),
              "fig_country_errors.pdf", zero_line=True)


def fig_loco(cfg: Config, summary: pd.DataFrame, big: list) -> None:
    import matplotlib.pyplot as plt
    P.setup()
    targets = [t for t in TARGET_ORDER if t in set(summary["target"])]
    if not targets:
        return
    ncols = 4
    nrows = int(math.ceil(len(targets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0, 2.3 * nrows + 0.4), squeeze=False)
    for ax in axes.ravel()[len(targets):]:
        ax.set_visible(False)
    x = np.arange(len(big))
    width = 0.38
    for ax, letter, t in zip(axes.ravel(), "abcdefghijkl", targets):
        s = summary[summary["target"] == t].set_index("country").reindex(big)
        ax.bar(x - width / 2 - 0.01, s["rmse_cv"].to_numpy(), width, color=P.BLUE, label="Random CV")
        ax.bar(x + width / 2 + 0.01, s["rmse_loco"].to_numpy(), width, color=P.ORANGE,
               label="Leave-one-country-out")
        ax.set_xticks(x)
        ax.set_xticklabels(big, rotation=45, ha="right")
        unit = UNIT_PLOT.get(cfg.targets[t][2], "")
        ax.set_ylabel("RMSE" + (f" ({unit})" if unit else ""))
        ax.set_title(TARGET_PLOT[t])
        ax.grid(axis="x", visible=False)
        P.panel_label(ax, letter)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    P.save(fig, figures_dir(cfg) / "fig_loco_vs_cv.pdf")


# run
def run(cfg: Config) -> None:
    ds = data_mod.load(cfg)
    meta = ds["meta"]
    best = load_best(cfg)
    big, small, counts = country_groups(meta, cfg)
    log.info("countries with >= %d samples: %s", cfg.min_country_samples, big)
    outdir = location_dir(cfg)
    outdir.mkdir(parents=True, exist_ok=True)

    oof = {}
    for t in [t for t in TARGET_ORDER if t in cfg.targets and t in set(best["target"])]:
        row = best[best["target"] == t].iloc[0]
        oof[t] = oof_predictions(cfg, t, row["input"], row["fs"], row["model"])

    per = per_country(cfg, oof, big, small, counts)
    per.to_csv(outdir / "per_country_cv.csv", index=False)
    table_country_cv(cfg, per, big, small, counts)

    loco = run_loco(cfg, best, big)
    loco.to_csv(outdir / "loco_predictions.csv", index=False)
    loco_sum = loco_summary(oof, loco, big)
    loco_sum.to_csv(outdir / "loco_summary.csv", index=False)
    table_loco(cfg, loco_sum, big, counts)

    loc = location_effect(cfg, oof, meta)
    loc.to_csv(outdir / "location_effect.csv", index=False)
    table_location(cfg, loc)

    fig_country_targets(cfg, ds, big, small)
    fig_country_errors(cfg, oof, big, small)
    fig_loco(cfg, loco_sum, big)
