"""Load the original OSSL LUCAS CSV files, merge them on the sample ID and prepare model inputs."""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .config import Config

KEY = "id.layer_local_c"      # sample ID shared by the four files
SCAN_KEY = "id.scan_local_c"  # scan ID in the spectra files
log = logging.getLogger(__name__)


# reading
FILE_PATTERNS = {"mir": "*mir*.csv*", "lab": "*soillab*.csv*", "site": "*soilsite*.csv*",
                 "visnir": "*visnir*.csv*"}


def find_file(data_dir: Path, name: str, key: str | None = None) -> Path:
    """The file as named (or with .gz added); otherwise the only file matching the table type,
    e.g. ossl_visnir_v1.3_im.csv for the vis-NIR table."""
    data_dir = Path(data_dir)
    for candidate in (data_dir / name, data_dir / f"{name}.gz"):
        if candidate.exists():
            return candidate
    matches = sorted(data_dir.glob(FILE_PATTERNS[key])) if key in FILE_PATTERNS else []
    if key == "mir":                                   # do not mistake vis-NIR files for MIR
        matches = [m for m in matches if "visnir" not in m.name.lower()]
    if len(matches) == 1:
        log.info("%s not found; using %s", name, matches[0].name)
        return matches[0]
    hint = (f"; candidates: {[m.name for m in matches]} - choose one with --file {key}=NAME"
            if matches else "")
    raise FileNotFoundError(f"{name} (or {name}.gz) not found in {data_dir.resolve()}{hint}")


def read_ossl(path: Path) -> pd.DataFrame:
    """Read one OSSL table. IDs stay text: 2015.34043240 would lose its last zero as a number."""
    header = pd.read_csv(path, nrows=0).columns
    dtypes = {c: str for c in (KEY, SCAN_KEY) if c in header}
    df = pd.read_csv(path, dtype=dtypes, na_values=["NA"], low_memory=False)
    if KEY not in df.columns:
        raise ValueError(f"{path.name} has no column {KEY}")
    df[KEY] = df[KEY].astype(str).str.strip()
    return df


def one_row_per_sample(spec: pd.DataFrame, cols: list[str], name: str) -> tuple[pd.DataFrame, pd.Series]:
    """Average repeated scans of the same sample (same ID on several rows)."""
    values = spec[[KEY] + cols].copy()
    values[cols] = values[cols].apply(pd.to_numeric, errors="coerce")
    groups = values.groupby(KEY, sort=False)
    counts = groups.size()
    if (counts > 1).any():
        log.info("%s: %d samples have more than one scan (up to %d); their spectra are averaged",
                 name, int((counts > 1).sum()), int(counts.max()))
    return groups[cols].mean(), counts


# merging
def merge_files(cfg: Config) -> pd.DataFrame:
    """Keep only the samples whose ID is in all four files, aligned row by row."""
    paths = {k: find_file(cfg.data_dir, v, k) for k, v in cfg.files.items()}
    tables = {k: read_ossl(p) for k, p in paths.items()}
    for k, df in tables.items():
        log.info("read %s: %d rows x %d columns", paths[k].name, *df.shape)

    for k in ("lab", "site"):
        repeated = int(tables[k][KEY].duplicated().sum())
        if repeated:
            raise ValueError(f"{paths[k].name} has {repeated} repeated {KEY} values")

    mir_cols = [c for c in tables["mir"].columns if c.startswith("scan_mir.")]
    vis_cols = [c for c in tables["visnir"].columns if c.startswith("scan_visnir.")]
    if not mir_cols or not vis_cols:
        raise ValueError("no spectral columns found (expected names like scan_mir.628_abs and "
                         "scan_visnir.400_ref)")
    mir, n_mir = one_row_per_sample(tables["mir"], mir_cols, "MIR")
    vis, n_vis = one_row_per_sample(tables["visnir"], vis_cols, "vis-NIR")
    lab = tables["lab"].set_index(KEY)
    site = tables["site"].set_index(KEY)

    common = sorted(set(mir.index) & set(vis.index) & set(lab.index) & set(site.index))
    log.info("IDs in all four files: %d (MIR %d, vis-NIR %d, lab %d, site %d)",
             len(common), len(mir), len(vis), len(lab), len(site))
    if not common:
        raise ValueError("no sample ID is present in all four files")

    lab_cols = [c for c in lab.columns if c not in site.columns]
    merged = pd.concat(
        [site.loc[common], lab.loc[common, lab_cols],
         n_mir.loc[common].rename("n_scans_mir"), n_vis.loc[common].rename("n_scans_visnir"),
         mir.loc[common], vis.loc[common]], axis=1)
    merged.index.name = KEY
    return merged.reset_index()


# preprocessing
def band_position(col: str) -> float:
    """scan_mir.628_abs -> 628; scan_visnir.400_ref -> 400."""
    return float(col.split(".")[1].split("_")[0])


def snv(X: np.ndarray) -> np.ndarray:
    sd = X.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    return (X - X.mean(axis=1, keepdims=True)) / sd


def _fill_gaps(X: np.ndarray, positions: np.ndarray, block: str) -> np.ndarray:
    """Interpolate isolated missing values along the spectrum (rare; logged)."""
    missing = np.isnan(X)
    if not missing.any():
        return X
    log.warning("%s: %d missing spectral values in %d samples are interpolated",
                block, int(missing.sum()), int(missing.any(axis=1).sum()))
    X = X.copy()
    for i in np.flatnonzero(missing.any(axis=1)):
        ok = ~missing[i]
        if ok.sum() < 2:
            raise ValueError(f"{block}: sample {i} has almost no spectral values")
        X[i, ~ok] = np.interp(positions[~ok], positions[ok], X[i, ok])
    return X


def prepare_block(df: pd.DataFrame, prefix: str, block: str, cfg: Config):
    """Return (preprocessed X, absorbance before SNV, band info)."""
    cols = [c for c in df.columns if c.startswith(prefix)]
    cols = sorted(cols, key=band_position)
    empty = [c for c in cols if df[c].isna().all()]
    if empty:
        log.info("%s: %d bands without any value are dropped", block, len(empty))
        cols = [c for c in cols if c not in empty]
    cols = cols[:: cfg.band_step.get(block, 1)]
    positions = np.array([band_position(c) for c in cols])
    X = _fill_gaps(df[cols].to_numpy(dtype=float), positions, block)
    if block == "VNIR" and cfg.vnir_to_absorbance:
        X = np.log10(1.0 / np.clip(X, 1e-6, None))
    absorbance = X.copy()
    if cfg.savgol:
        window, order, deriv = cfg.savgol
        X = savgol_filter(X, window, order, deriv=deriv, axis=1)
    if cfg.snv:
        X = snv(X)
    unit = "nm" if block == "VNIR" else "cm-1"
    info = pd.DataFrame({"feature": [f"{block}_{p:g}" for p in positions],
                         "block": block, "position": positions, "unit": unit})
    return X.astype(np.float32), absorbance.astype(np.float32), info


def build_dataset(merged: pd.DataFrame, cfg: Config) -> dict:
    """Targets in LUCAS units, spectral inputs after preprocessing, and sample metadata."""
    missing = [col for col, *_ in cfg.targets.values() if col not in merged.columns]
    if missing:
        raise KeyError(f"target columns not found in the soillab file: {missing}")
    targets = pd.DataFrame(index=merged.index)
    for name, (col, factor, _unit, _tf) in cfg.targets.items():
        targets[name] = pd.to_numeric(merged[col], errors="coerce") * factor

    # Samples with clay, silt and sand all recorded as 0 have no texture measurement.
    tex = list(cfg.texture_columns)
    if all(c in merged.columns for c in tex):
        no_texture = merged[tex].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1) == 0
        for name, (col, *_rest) in cfg.targets.items():
            if col in tex:
                targets.loc[no_texture, name] = np.nan
        log.info("texture not measured (all fractions 0) for %d samples: set to missing",
                 int(no_texture.sum()))

    if "P" in targets and cfg.p_below_lod_value is not None:
        below = targets["P"] == 0
        targets.loc[below, "P"] = cfg.p_below_lod_value
        log.info("P below the detection limit (recorded 0) for %d samples: set to %g mg/kg",
                 int(below.sum()), cfg.p_below_lod_value)

    vnir, vnir_abs, vnir_info = prepare_block(merged, "scan_visnir.", "VNIR", cfg)
    mir, mir_abs, mir_info = prepare_block(merged, "scan_mir.", "MIR", cfg)
    blocks = {"VNIR": (vnir, vnir_info), "MIR": (mir, mir_info)}
    spectra = {}
    for name in cfg.inputs:
        parts = name.split("+")
        X = np.hstack([blocks[p][0] for p in parts])
        info = pd.concat([blocks[p][1] for p in parts], ignore_index=True)
        spectra[name] = (X, info)

    def column(name):
        return merged[name] if name in merged.columns else pd.Series([np.nan] * len(merged))

    country = merged["loc.country_src_txt"] if "loc.country_src_txt" in merged.columns \
        else pd.Series(["unknown"] * len(merged))
    meta = pd.DataFrame({
        "id": merged[KEY].astype(str).to_numpy(),
        "country": country.fillna("unknown").astype(str).to_numpy(),
        "lat": pd.to_numeric(column("latitude.point_wgs84_dd"), errors="coerce").to_numpy(),
        "lon": pd.to_numeric(column("longitude.point_wgs84_dd"), errors="coerce").to_numpy(),
    })
    return {"targets": targets.reset_index(drop=True), "spectra": spectra, "meta": meta,
            "absorbance": {"VNIR": (vnir_abs, vnir_info), "MIR": (mir_abs, mir_info)},
            "preprocessed": {"VNIR": (vnir, vnir_info), "MIR": (mir, mir_info)}}


# caching
def dataset_path(cfg: Config) -> Path:
    tag = "quick_" if cfg.quick else ""
    return Path(cfg.out_dir) / "cache" / f"dataset_{tag}{cfg.data_signature()}.joblib"


def prepare(cfg: Config) -> dict:
    """Merge the files, write the merged CSV and cache the prepared dataset."""
    merged = merge_files(cfg)
    (Path(cfg.out_dir) / "data").mkdir(parents=True, exist_ok=True)
    merged.to_csv(Path(cfg.out_dir) / "data" / "merged_common_ids.csv", index=False)
    data = build_dataset(merged, cfg)
    path = dataset_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(data, path)
    log.info("prepared dataset: %d samples; inputs %s",
             len(data["meta"]), {k: v[0].shape[1] for k, v in data["spectra"].items()})
    return data


def load(cfg: Config) -> dict:
    path = dataset_path(cfg)
    if not path.exists():
        return prepare(cfg)
    return joblib.load(path)


def transform_pair(kind: str | None):
    """Forward and inverse target transform."""
    if kind == "log1p":
        return np.log1p, lambda z: np.clip(np.expm1(np.minimum(z, 50.0)), 0.0, None)
    return (lambda y: np.asarray(y, dtype=float)), (lambda z: np.asarray(z, dtype=float))
