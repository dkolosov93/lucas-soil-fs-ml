"""Experiment settings.

Edit the defaults here, or override some of them from the command line (see run_all.py).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

# Fixed order and labels used in the paper tables and figures.
TARGET_ORDER = ["N", "P", "K", "OC", "pH", "CEC", "clay", "CaCO3"]
TARGET_TEX = {"N": "N", "P": "P", "K": "K", "OC": "OC", "pH": "pH", "CEC": "CEC",
              "clay": "Clay", "CaCO3": "CaCO$_3$"}
TARGET_PLOT = {"N": "N", "P": "P", "K": "K", "OC": "OC", "pH": "pH", "CEC": "CEC",
               "clay": "Clay", "CaCO3": "CaCO$_3$"}
UNIT_TEX = {"g/kg": "g~kg$^{-1}$", "mg/kg": "mg~kg$^{-1}$", "cmol(+)/kg": "cmol(+)~kg$^{-1}$",
            "%": "\\%", "-": "--"}
UNIT_PLOT = {"g/kg": "g kg$^{-1}$", "mg/kg": "mg kg$^{-1}$", "cmol(+)/kg": "cmol(+) kg$^{-1}$",
             "%": "%", "-": ""}
INPUT_ORDER = ["VNIR", "MIR", "VNIR+MIR"]
FS_ORDER = ["None", "PCA", "LASSO", "RReliefF", "mRMR", "AE", "VIP", "CARS"]
MODEL_ORDER = ["SVR", "DT", "RF", "XGB", "PLSR", "GPR", "MLP", "DNN", "CNN1D"]
MODEL_LABEL = {"CNN1D": "1D-CNN"}


def model_label(name: str) -> str:
    return MODEL_LABEL.get(name, name)


@dataclass
class Config:
    # files
    data_dir: Path = Path("data")      # folder with the original OSSL LUCAS files (.csv or .csv.gz)
    files: dict = field(default_factory=lambda: {
        "mir": "ossl_mir_v1.3.csv",
        "lab": "ossl_soillab_v1.3.csv",
        "site": "ossl_soilsite_v1.3.csv",
        "visnir": "ossl_visnir_v1.3.csv",
    })
    out_dir: Path = Path("results")

    # targets
    # name -> (OSSL column, factor to LUCAS units, unit, transform used for training)
    # Factors: % -> g/kg (x10); K cmol(+)/kg -> mg/kg (x390.98, molar mass of K / 100)
    targets: dict = field(default_factory=lambda: {
        "N": ("n.tot_iso.11261_w.pct", 10.0, "g/kg", "log1p"),
        "P": ("p.ext_iso.11263_mg.kg", 1.0, "mg/kg", "log1p"),
        "K": ("k.ext_usda.a725_cmolc.kg", 390.98, "mg/kg", "log1p"),
        "OC": ("oc_iso.10694_w.pct", 10.0, "g/kg", "log1p"),
        "pH": ("ph.h2o_iso.10390_index", 1.0, "-", None),
        "CEC": ("cec_iso.11260_cmolc.kg", 1.0, "cmol(+)/kg", "log1p"),
        "clay": ("clay.tot_iso.11277_w.pct", 1.0, "%", None),
        "CaCO3": ("caco3_iso.10693_w.pct", 10.0, "g/kg", "log1p"),
    })
    # Particle-size columns: samples with all three recorded as 0 have no texture measurement.
    texture_columns: tuple = ("clay.tot_iso.11277_w.pct", "silt.tot_iso.11277_w.pct",
                              "sand.tot_iso.11277_w.pct")
    # P below the 10 mg/kg detection limit is recorded as 0; it is replaced by this value
    # (half the limit). Set to None to keep the zeros.
    p_below_lod_value: float | None = 5.0

    # inputs
    inputs: list = field(default_factory=lambda: list(INPUT_ORDER))
    vnir_to_absorbance: bool = True      # vis-NIR reflectance R -> absorbance log10(1/R)
    snv: bool = True                     # standard normal variate, per spectrum and per sensor
    savgol: tuple | None = None          # e.g. (11, 2, 1): window, polynomial order, derivative
    band_step: dict = field(default_factory=lambda: {"VNIR": 1, "MIR": 1})  # keep every n-th band

    # feature selection
    feature_selection: list = field(default_factory=lambda: list(FS_ORDER))
    n_selected: int = 100                # bands kept by RReliefF, mRMR, VIP and (at most) LASSO
    pca_variance: float = 0.999          # PCA keeps the components explaining this share ...
    pca_max_components: int = 50         # ... but no more than this many
    lasso_alphas: int = 30
    relieff_neighbours: int = 10
    ae_latent: int = 20
    vip_max_components: int = 15
    cars_runs: int = 50
    cars_max_components: int = 10

    # models
    models: list = field(default_factory=lambda: list(MODEL_ORDER))
    # A 1D-CNN convolves along the spectrum, so it is not run on PCA scores or AE codes.
    skip: set = field(default_factory=lambda: {("PCA", "CNN1D"), ("AE", "CNN1D")})
    rf_trees: int = 300
    xgb_trees: int = 400
    pls_max_components: int = 20

    # neural networks (AE, DNN, 1D-CNN)
    nn_max_epochs: int = 400
    nn_patience: int = 30
    nn_batch_size: int = 32
    nn_lr: float = 1e-3
    nn_weight_decay: float = 1e-4
    nn_val_fraction: float = 0.15
    # "cpu" is safe with many parallel jobs (each GPU job would hold its own CUDA context);
    # use "auto" or "cuda" when running with few parallel jobs on a GPU machine.
    nn_device: str = "cpu"

    # validation
    outer_folds: int = 5
    repeats: int = 1
    inner_folds: int = 3
    seed: int = 42
    n_jobs: int = -1                     # parallel jobs; one job = target x input x repeat x fold

    # analyses
    min_country_samples: int = 20        # countries with fewer samples are not analysed separately
    stage2_trees: int = 300              # second-stage random forest (location covariates)
    stage2_min_leaf: int = 5
    moran_permutations: int = 999
    shap_n_explain: int = 100            # samples explained by permutation SHAP (trees: all)
    shap_n_background: int = 20
    shap_permutations: int = 5           # antithetic permutation pairs per sample
    shap_max_groups: int = 60            # wider inputs are explained in contiguous band windows
    shap_top_features: int = 12          # features shown in the beeswarm plots

    quick: bool = False

    # helpers
    def data_signature(self) -> str:
        """Short hash of the settings that change the prepared dataset (used to name the cache)."""
        keys = {"files": self.files, "targets": self.targets, "texture": list(self.texture_columns),
                "p_lod": self.p_below_lod_value, "inputs": self.inputs,
                "absorbance": self.vnir_to_absorbance, "snv": self.snv,
                "savgol": list(self.savgol) if self.savgol else None, "band_step": self.band_step,
                "data_dir": str(Path(self.data_dir).resolve())}
        return hashlib.md5(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()[:10]

    def quick_version(self) -> "Config":
        """Small settings for a fast smoke test of the whole pipeline."""
        return replace(
            self, quick=True, outer_folds=2, repeats=1, inner_folds=2, n_selected=20,
            pca_max_components=10, ae_latent=5, vip_max_components=5, cars_runs=8,
            cars_max_components=5, rf_trees=30, xgb_trees=40, pls_max_components=5,
            nn_max_epochs=6, nn_patience=3, stage2_trees=30, moran_permutations=49,
            shap_n_explain=8, shap_n_background=5, shap_permutations=1, shap_max_groups=15,
            band_step={"VNIR": 10, "MIR": 10})
