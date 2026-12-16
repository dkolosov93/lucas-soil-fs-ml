"""Summaries, rankings, statistical tests, LaTeX table rows and figures of the main experiment.

The LaTeX files written to results/tables/ hold the table rows used in the paper.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import data as data_mod
from . import plotting as P
from .config import (FS_ORDER, INPUT_ORDER, MODEL_ORDER, TARGET_ORDER, TARGET_PLOT, TARGET_TEX,
                     UNIT_PLOT, UNIT_TEX, Config, model_label)
from .experiments import load_predictions, load_results
from .metrics import METRICS, regression_metrics

log = logging.getLogger(__name__)

# Nemenyi critical values q_0.05 for k = 2..10 methods (Demsar, 2006, Table 5a)
Q_ALPHA_005 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
               10: 3.164}


def tables_dir(cfg: Config) -> Path:
    return Path(cfg.out_dir) / "tables"


def figures_dir(cfg: Config) -> Path:
    return Path(cfg.out_dir) / "figures"


def summary_dir(cfg: Config) -> Path:
    return Path(cfg.out_dir) / "summary"


# number formatting for LaTeX
def _clean(s: str) -> str:
    if s.startswith("-"):
        if float(s) == 0:              # "-0.00" -> "0.00"
            return s[1:]
        return "$-$" + s[1:]
    return s


def _finite(x) -> bool:
    try:
        return x is not None and bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def fmt(x, decimals: int = 2) -> str:
    return _clean(f"{float(x):.{decimals}f}") if _finite(x) else "--"


def fmt_sig(x, sig: int = 3) -> str:
    """Round to `sig` significant figures without scientific notation (e.g. 0.712, 12.3, 145)."""
    if not _finite(x):
        return "--"
    x = float(x)
    if x == 0:
        return "0"
    decimals = max(0, sig - 1 - int(math.floor(math.log10(abs(x)))))
    return _clean(f"{x:.{decimals}f}")


def fmt_p(p) -> str:
    if not _finite(p):
        return "--"
    return "$<$0.001" if float(p) < 0.001 else f"{float(p):.3f}"


def plain_sig(x, sig: int = 3) -> str:
    """Like fmt_sig, for figure text (no LaTeX)."""
    return fmt_sig(x, sig).replace("$-$", "-")


def write_rows(cfg: Config, name: str, lines: list[str], note: str) -> Path:
    path = tables_dir(cfg) / f"{name}.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"% {note}\n" + "".join(lines), encoding="utf-8")
    log.info("wrote %s", path)
    return path


# summaries
def expected_folds(cfg: Config) -> int:
    return cfg.outer_folds * cfg.repeats


def make_summary(cfg: Config) -> pd.DataFrame:
    """Mean and SD over the outer test folds of every target x input x FS x model."""
    df = load_results(cfg)
    keys = ["target", "input", "fs", "model"]
    ok = df[df["status"] == "ok"]
    if ok.empty:
        raise FileNotFoundError("the results contain no successful model fits")
    g = ok.groupby(keys)
    mean = g[METRICS + ["n_features", "fs_seconds", "fit_seconds"]].mean()
    sd = g[METRICS].std(ddof=1).add_suffix("_sd")
    n = g.size().rename("n_folds")
    summary = pd.concat([mean, sd, n], axis=1).reset_index()
    failed = df[df["status"] != "ok"].groupby(keys).size()
    summary["n_failed"] = [int(failed.get(tuple(k), 0)) for k in summary[keys].itertuples(index=False)]
    summary["complete"] = summary["n_folds"] >= expected_folds(cfg)
    order = {k: {v: i for i, v in enumerate(o)} for k, o in
             (("target", TARGET_ORDER), ("input", INPUT_ORDER), ("fs", FS_ORDER), ("model", MODEL_ORDER))}
    summary = summary.sort_values(keys, key=lambda s: s.map(order[s.name]).fillna(99)).reset_index(drop=True)
    return summary


def best_by_input(summary: pd.DataFrame) -> pd.DataFrame:
    s = summary[summary["complete"] & summary["R2"].notna()]
    idx = s.groupby(["target", "input"])["R2"].idxmax()
    return s.loc[idx.to_numpy()].reset_index(drop=True)


def best_overall(summary: pd.DataFrame) -> pd.DataFrame:
    b = best_by_input(summary)
    idx = b.groupby("target")["R2"].idxmax()
    return b.loc[idx.to_numpy()].reset_index(drop=True)


def load_best(cfg: Config) -> pd.DataFrame:
    """Best FS+ML combination (and input) of each target, from the raw results."""
    best = best_overall(make_summary(cfg))
    missing = [t for t in cfg.targets if t not in set(best["target"])]
    if missing:
        log.warning("no complete results for %s", missing)
    return best


def oof_predictions(cfg: Config, target: str, input_name: str, fs: str, model: str) -> pd.DataFrame:
    """Out-of-fold predictions per sample (averaged over repeats)."""
    pr = load_predictions(cfg, target, input_name, fs, model)
    return (pr.groupby("id", as_index=False, sort=False)
              .agg(country=("country", "first"), y_true=("y_true", "first"), y_pred=("y_pred", "mean")))


# rankings
def rank_blocks(summary: pd.DataFrame, method_col: str, block_cols: list[str], order: list[str]):
    """Blocks x methods matrix of mean R2, keeping only blocks in which every method was run."""
    s = summary[summary["complete"]]
    piv = s.pivot_table(index=block_cols, columns=method_col, values="R2", aggfunc="mean")
    cols = [m for m in order if m in piv.columns]
    return piv[cols].dropna(how="any")


def critical_value(k: int) -> float:
    if k in Q_ALPHA_005:
        return Q_ALPHA_005[k]
    try:
        return float(stats.studentized_range.ppf(0.95, k, 1e6) / np.sqrt(2))
    except Exception:  # noqa: BLE001
        return float("nan")


def friedman(piv: pd.DataFrame) -> dict:
    k, n = piv.shape[1], piv.shape[0]
    ranks = piv.rank(axis=1, ascending=False, method="average")
    out = {"mean_rank": ranks.mean(), "k": k, "N": n, "chi2": np.nan, "p": np.nan, "cd": np.nan}
    if k >= 3 and n >= 2:
        try:
            res = stats.friedmanchisquare(*[piv[c].to_numpy() for c in piv.columns])
            out["chi2"], out["p"] = float(res.statistic), float(res.pvalue)
        except Exception as exc:  # noqa: BLE001
            log.warning("Friedman test failed: %s", exc)
    if k >= 2 and n >= 1:
        out["cd"] = critical_value(k) * math.sqrt(k * (k + 1) / (6.0 * n))
    return out


def rankings(summary: pd.DataFrame, cfg: Config) -> dict:
    """Friedman/Nemenyi analysis for FS methods and for regressors, per input and overall."""
    result = {}
    specs = {"fs": ("fs", ["target", "input", "model"], FS_ORDER),
             "model": ("model", ["target", "input", "fs"], MODEL_ORDER)}
    for kind, (col, blocks, order) in specs.items():
        piv = rank_blocks(summary, col, blocks, order)
        scopes = {}
        for inp in INPUT_ORDER + ["All"]:
            sub = piv if inp == "All" else piv[piv.index.get_level_values("input") == inp]
            scopes[inp] = friedman(sub) if len(sub) else None
        result[kind] = {"matrix": piv, "scopes": scopes}
    return result


# LaTeX tables
def table_descriptive(cfg: Config, ds: dict) -> None:
    lines = []
    for t in [t for t in TARGET_ORDER if t in cfg.targets]:
        y = ds["targets"][t].dropna()
        unit = UNIT_TEX.get(cfg.targets[t][2], cfg.targets[t][2])
        if len(y) == 0:
            lines.append(f"{TARGET_TEX[t]} & {unit} & 0 & -- & -- & -- & -- & -- & -- & -- \\\\\n")
            continue
        cv = 100 * y.std() / y.mean() if y.mean() != 0 else np.nan
        lines.append(" & ".join([TARGET_TEX[t], unit, str(len(y)), fmt_sig(y.min()), fmt_sig(y.mean()),
                                 fmt_sig(y.median()), fmt_sig(y.max()), fmt_sig(y.std()), fmt(cv, 1),
                                 fmt(y.skew(), 2)]) + " \\\\\n")
    write_rows(cfg, "tab_descriptive_rows", lines, "Descriptive statistics (python run_all.py summarize)")


def table_countries(cfg: Config, ds: dict) -> None:
    counts = ds["meta"]["country"].value_counts()
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    half = (len(items) + 1) // 2
    lines = []
    for i in range(half):
        a = items[i]
        b = items[i + half] if i + half < len(items) else ("", "")
        lines.append(f"{a[0]} & {a[1]} & {b[0]} & {b[1]} \\\\\n")
    lines.append(f"\\midrule\n\\multicolumn{{3}}{{l}}{{Total ({len(items)} countries)}} & {int(counts.sum())} \\\\\n")
    write_rows(cfg, "tab_countries_rows", lines, "Samples per country (python run_all.py summarize)")


def table_r2(cfg: Config, summary: pd.DataFrame) -> None:
    for t in [t for t in TARGET_ORDER if t in cfg.targets]:
        blocks = []
        for inp in INPUT_ORDER:
            sub = summary[(summary["target"] == t) & (summary["input"] == inp)]
            vals = {(r.fs, r.model): r.R2 for r in sub.itertuples()}
            best = max((v for v in vals.values() if _finite(v)), default=None)
            rows = []
            for i, fs in enumerate(FS_ORDER):
                first = f"\\multirow[m]{{{len(FS_ORDER)}}}{{*}}{{{inp}}}" if i == 0 else ""
                cells = []
                for m in MODEL_ORDER:
                    v = vals.get((fs, m))
                    if (fs, m) in cfg.skip or not _finite(v):
                        cells.append("--")
                    else:
                        # one diverged outer fold (log1p back-transform) can drive the mean to -1e13
                        cell = "$<-1$" if v < -1 else fmt(v, 2)
                        cells.append(f"\\textbf{{{cell}}}" if best is not None and v == best else cell)
                rows.append(f"{first} & {fs} & " + " & ".join(cells) + " \\\\\n")
            blocks.append("".join(rows))
        write_rows(cfg, f"tab_r2_{t}_rows", ["\\midrule\n".join(blocks)],
                   f"Mean R2 of all FS+ML combinations for {t} (python run_all.py summarize)")


def table_best(cfg: Config, summary: pd.DataFrame) -> None:
    best = best_by_input(summary)
    blocks = []
    for t in [t for t in TARGET_ORDER if t in cfg.targets]:
        bt = best[best["target"] == t]
        top_r2 = bt["R2"].max() if len(bt) else None
        rows = []
        for i, inp in enumerate(INPUT_ORDER):
            first = f"\\multirow[m]{{{len(INPUT_ORDER)}}}{{*}}{{{TARGET_TEX[t]}}}" if i == 0 else ""
            r = bt[bt["input"] == inp]
            if r.empty:
                rows.append(f"{first} & {inp} & -- & -- & -- & -- & -- & -- & -- & -- & -- \\\\\n")
                continue
            r = r.iloc[0]
            none = summary[(summary["target"] == t) & (summary["input"] == inp) &
                           (summary["fs"] == "None") & (summary["model"] == r["model"])]
            r2_none = none["R2"].iloc[0] if len(none) else None
            r2 = fmt(r["R2"], 2)
            if top_r2 is not None and r["R2"] == top_r2:
                r2 = f"\\textbf{{{r2}}}"
            rows.append(" & ".join([first, inp, r["fs"], model_label(r["model"]),
                                    str(int(round(r["n_features"]))), r2, fmt_sig(r["RMSE"]),
                                    fmt(r["RPD"], 2), fmt(r["RPIQ"], 2), fmt(r["CCC"], 2),
                                    fmt(r2_none, 2)]) + " \\\\\n")
        blocks.append("".join(rows))
    write_rows(cfg, "tab_best_rows", ["\\midrule\n".join(blocks)],
               "Best FS+ML combination per parameter and input (python run_all.py summarize)")


def table_ranks(cfg: Config, ranks: dict) -> None:
    scopes = INPUT_ORDER + ["All"]
    lines = []
    titles = {"fs": "Feature selection (blocks: parameter $\\times$ input $\\times$ model)",
              "model": "Regression model (blocks: parameter $\\times$ input $\\times$ FS)"}
    for kind, order in (("fs", FS_ORDER), ("model", MODEL_ORDER)):
        info = ranks[kind]["scopes"]
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{titles[kind]}}}}} \\\\\n")
        best_rank = {s: (info[s]["mean_rank"].min() if info[s] is not None else None) for s in scopes}
        for name in order:
            cells = []
            for s in scopes:
                if info[s] is None or name not in info[s]["mean_rank"].index:
                    cells.append("--")
                    continue
                v = info[s]["mean_rank"][name]
                cell = fmt(v, 2)
                cells.append(f"\\textbf{{{cell}}}" if v == best_rank[s] else cell)
            label = model_label(name) if kind == "model" else name
            lines.append(f"{label} & " + " & ".join(cells) + " \\\\\n")
        fr = [f"{fmt(info[s]['chi2'], 1)} ({fmt_p(info[s]['p'])})" if info[s] else "--" for s in scopes]
        cd = [fmt(info[s]["cd"], 2) if info[s] else "--" for s in scopes]
        lines.append("Friedman $\\chi^2_F$ ($p$) & " + " & ".join(fr) + " \\\\\n")
        lines.append("CD ($\\alpha=0.05$) & " + " & ".join(cd) + " \\\\\n")
        if kind == "fs":
            lines.append("\\midrule\n")
    write_rows(cfg, "tab_ranks_rows", lines, "Mean ranks, Friedman test and CD (python run_all.py summarize)")


def table_cost(cfg: Config, results: pd.DataFrame) -> None:
    per_job = (results.drop_duplicates(["target", "input", "repeat", "fold", "fs"])
                      .groupby(["fs", "input"])[["n_features", "fs_seconds"]].mean())
    lines = []
    for fs in FS_ORDER:
        p_cells, t_cells = [], []
        for inp in INPUT_ORDER:
            if (fs, inp) in per_job.index:
                p_cells.append(str(int(round(per_job.loc[(fs, inp), "n_features"]))))
                t_cells.append(fmt_sig(per_job.loc[(fs, inp), "fs_seconds"], 2))
            else:
                p_cells.append("--")
                t_cells.append("--")
        lines.append(f"{fs} & " + " & ".join(p_cells + t_cells) + " \\\\\n")
    write_rows(cfg, "tab_cost_rows", lines, "Variables after FS and FS time (python run_all.py summarize)")


# figures
def fig_spectra(cfg: Config, ds: dict) -> None:
    import matplotlib.pyplot as plt
    P.setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    absorb = "Absorbance, log$_{10}$(1/R)" if cfg.vnir_to_absorbance else "Reflectance"
    panels = [("VNIR", "absorbance", absorb), ("MIR", "absorbance", "Absorbance")]
    for ax, letter, (block, kind, ylabel) in zip(axes, "ab", panels):
        X, info = ds[kind][block]
        x = info["position"].to_numpy()
        mean, sd = X.mean(axis=0), X.std(axis=0)
        ax.fill_between(x, mean - sd, mean + sd, color=P.BLUE_LIGHT, linewidth=0, label="$\\pm$1 SD")
        ax.plot(x, mean, color=P.BLUE, linewidth=1.0, label="Mean")
        ax.set_ylabel(ylabel)
        P.spectral_axis(ax, block)
        P.panel_label(ax, letter)
    axes[0].legend(loc="best")
    fig.tight_layout()
    P.save(fig, figures_dir(cfg) / "fig_spectra.pdf")


def fig_obs_pred(cfg: Config, best: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    P.setup()
    targets = [t for t in TARGET_ORDER if t in set(best["target"])]
    if not targets:
        return
    ncols = 4
    nrows = int(math.ceil(len(targets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0, 1.95 * nrows + 0.3), squeeze=False)
    for ax in axes.ravel()[len(targets):]:
        ax.set_visible(False)
    for ax, letter, t in zip(axes.ravel(), "abcdefghijkl", targets):
        row = best[best["target"] == t].iloc[0]
        pr = oof_predictions(cfg, t, row["input"], row["fs"], row["model"])
        y, yhat = pr["y_true"].to_numpy(dtype=float), pr["y_pred"].to_numpy(dtype=float)
        lo, hi = float(min(y.min(), yhat.min())), float(max(y.max(), yhat.max()))
        pad = 0.04 * (hi - lo if hi > lo else 1.0)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], linestyle=(0, (4, 3)), color=P.GREY_LINE,
                linewidth=0.8)
        ax.scatter(y, yhat, s=7, color=P.BLUE, alpha=0.55, edgecolors="none")
        m = regression_metrics(y, yhat)
        ax.text(0.04, 0.96, f"$R^2$ = {m['R2']:.2f}\nRMSE = {plain_sig(m['RMSE'])}", transform=ax.transAxes,
                va="top", ha="left", fontsize=6.5, color=P.TEXT)
        unit = UNIT_PLOT.get(cfg.targets[t][2], "")
        ax.set_xlabel(f"Observed {TARGET_PLOT[t]}" + (f" ({unit})" if unit else ""))
        ax.set_ylabel("Predicted")
        ax.set_title(f"{row['input']}: {row['fs']} + {model_label(row['model'])}", fontsize=6.5,
                     color=P.TEXT2)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        P.panel_label(ax, letter)
    fig.tight_layout()
    P.save(fig, figures_dir(cfg) / "fig_obs_pred_best.pdf")


def fig_heatmap(cfg: Config, summary: pd.DataFrame, best: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    P.setup()
    targets = [t for t in TARGET_ORDER if t in set(best["target"])]
    if not targets:
        return
    fs_list = [f for f in FS_ORDER if f in cfg.feature_selection]
    models = [m for m in MODEL_ORDER if m in cfg.models]
    nrows = int(math.ceil(len(targets) / 2))
    fig, axes = plt.subplots(nrows, 2, figsize=(7.0, 2.6 * nrows + 0.2), squeeze=False)
    for ax in axes.ravel()[len(targets):]:
        ax.set_visible(False)
    cmap = P.SEQUENTIAL.copy()
    cmap.set_bad(P.NEUTRAL)
    for ax, letter, t in zip(axes.ravel(), "abcdefghijkl", targets):
        inp = best.loc[best["target"] == t, "input"].iloc[0]
        sub = summary[(summary["target"] == t) & (summary["input"] == inp)]
        mat = sub.pivot_table(index="fs", columns="model", values="R2").reindex(index=fs_list, columns=models)
        vals = mat.to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        vmax = float(finite.max()) if finite.size else 1.0
        vmin = float(max(min(finite.min(), vmax - 0.05), 0.0)) if finite.size else 0.0
        if vmin >= vmax:
            vmin = vmax - 0.05
        ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                if np.isfinite(v):
                    dark = (v - vmin) / (vmax - vmin) > 0.55
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if dark else P.TEXT)
                else:
                    ax.text(j, i, "\u2013", ha="center", va="center", fontsize=7, color=P.TEXT2)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([model_label(m) for m in models], rotation=40, ha="right")
        ax.set_yticks(range(len(fs_list)))
        ax.set_yticklabels(fs_list)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{TARGET_PLOT[t]} ({inp})")
        P.panel_label(ax, letter)
    fig.tight_layout()
    P.save(fig, figures_dir(cfg) / "fig_heatmap_r2.pdf")


def fig_ranks(cfg: Config, ranks: dict) -> None:
    import matplotlib.pyplot as plt
    P.setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    titles = {"fs": "Feature selection", "model": "Regression model"}
    for ax, letter, kind in zip(axes, "ab", ("fs", "model")):
        info = ranks[kind]["scopes"].get("All")
        if info is None or info["mean_rank"].empty:
            ax.set_visible(False)
            continue
        mr = info["mean_rank"].sort_values()
        labels = [model_label(m) if kind == "model" else m for m in mr.index]
        k = len(mr)
        y = np.arange(k)[::-1]
        cd = info["cd"]
        best = mr.iloc[0]
        within = (mr.to_numpy() - best) <= (cd if np.isfinite(cd) else 0)
        colors = [P.BLUE if w else P.GREY_LINE for w in within]
        ax.hlines(y, 1, mr.to_numpy(), color=P.GRID, linewidth=1.5, zorder=1)
        ax.scatter(mr.to_numpy(), y, s=28, color=colors, zorder=3)
        for xi, yi in zip(mr.to_numpy(), y):
            ax.text(xi + 0.12, yi, f"{xi:.2f}", va="center", fontsize=6, color=P.TEXT2)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlim(0.5, k + 0.9)
        ax.set_ylim(-0.7, k + 0.4)
        ax.set_xlabel("Mean rank by $R^2$ (1 = best)")
        ax.grid(axis="y", visible=False)
        if np.isfinite(cd):
            ytop = k - 0.35
            ax.plot([best, best + cd], [ytop, ytop], color=P.TEXT, linewidth=1.2)
            for xe in (best, best + cd):
                ax.plot([xe, xe], [ytop - 0.12, ytop + 0.12], color=P.TEXT, linewidth=1.0)
            ax.text(best + cd / 2, ytop + 0.18, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_title(f"{titles[kind]} (N = {info['N']} blocks)")
        P.panel_label(ax, letter)
    fig.tight_layout()
    P.save(fig, figures_dir(cfg) / "fig_ranks.pdf")


# run
def run(cfg: Config) -> None:
    ds = data_mod.load(cfg)
    table_descriptive(cfg, ds)
    table_countries(cfg, ds)
    fig_spectra(cfg, ds)
    try:
        results = load_results(cfg)
        summary = make_summary(cfg)
    except FileNotFoundError as exc:
        log.warning("%s: only the data tables and the spectra figure were written", exc)
        return

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    summary_dir(cfg).mkdir(parents=True, exist_ok=True)
    by_input = best_by_input(summary)
    by_input.to_csv(summary_dir(cfg) / "best_by_input.csv", index=False)
    best = best_overall(summary)
    best.to_csv(summary_dir(cfg) / "best_overall.csv", index=False)
    incomplete = summary[~summary["complete"]]
    if len(incomplete):
        log.warning("%d combinations have failed or missing folds (see summary.csv, n_failed)",
                    len(incomplete))

    ranks = rankings(summary, cfg)
    for kind in ("fs", "model"):
        rows = []
        for scope, info in ranks[kind]["scopes"].items():
            if info is None:
                continue
            for name, v in info["mean_rank"].items():
                rows.append({"scope": scope, "method": name, "mean_rank": v, "k": info["k"],
                             "N_blocks": info["N"], "friedman_chi2": info["chi2"], "p": info["p"],
                             "CD": info["cd"]})
        pd.DataFrame(rows).to_csv(summary_dir(cfg) / f"ranks_{kind}.csv", index=False)

    table_r2(cfg, summary)
    table_best(cfg, summary)
    table_ranks(cfg, ranks)
    table_cost(cfg, results[results["status"] == "ok"])
    fig_obs_pred(cfg, best)
    fig_heatmap(cfg, summary, best)
    fig_ranks(cfg, ranks)
    log.info("best combination per parameter:\n%s",
             best[["target", "input", "fs", "model", "R2", "RMSE", "RPD"]].to_string(index=False))
