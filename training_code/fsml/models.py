"""Regression models and their hyperparameter grids (tuned by inner cross-validation)."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from .config import Config
from .neural import TorchRegressor

TREE_MODELS = {"DT", "RF", "XGB"}


class PLSR(RegressorMixin, BaseEstimator):
    """PLS regression returning 1-D predictions."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y):
        self.model_ = PLSRegression(n_components=min(self.n_components, X.shape[1]), scale=True).fit(X, y)
        return self

    def predict(self, X):
        return np.ravel(self.model_.predict(X))


def make_model(name: str, n_features: int, cfg: Config, seed: int, threads: int = 1):
    """Return (estimator, parameter grid or None)."""
    nn = dict(lr=cfg.nn_lr, weight_decay=cfg.nn_weight_decay, batch_size=cfg.nn_batch_size,
              max_epochs=cfg.nn_max_epochs, patience=cfg.nn_patience,
              val_fraction=cfg.nn_val_fraction, random_state=seed, device=cfg.nn_device)
    if name == "SVR":
        return (Pipeline([("scale", StandardScaler()), ("svr", SVR(kernel="rbf", gamma="scale"))]),
                {"svr__C": [1, 10, 100], "svr__epsilon": [0.01, 0.1]})
    if name == "DT":
        return (DecisionTreeRegressor(random_state=seed),
                {"max_depth": [4, 8, None], "min_samples_leaf": [2, 5, 10]})
    if name == "RF":
        return (RandomForestRegressor(n_estimators=cfg.rf_trees, random_state=seed, n_jobs=threads),
                {"max_features": ["sqrt", 0.33], "min_samples_leaf": [1, 3]})
    if name == "XGB":
        return (XGBRegressor(n_estimators=cfg.xgb_trees, subsample=0.8, colsample_bytree=0.5,
                             tree_method="hist", random_state=seed, n_jobs=threads, verbosity=0),
                {"learning_rate": [0.03, 0.1], "max_depth": [3, 6]})
    if name == "PLSR":
        return PLSR(), {"n_components": list(range(1, min(cfg.pls_max_components, n_features) + 1))}
    if name == "GPR":
        kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * RBF(np.sqrt(n_features), (1e-2, 1e5))
                  + WhiteKernel(0.1, (1e-6, 10.0)))
        return (Pipeline([("scale", StandardScaler()),
                          ("gpr", GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                                           n_restarts_optimizer=2, random_state=seed))]),
                None)
    if name == "MLP":
        return (Pipeline([("scale", StandardScaler()),
                          ("mlp", MLPRegressor(hidden_layer_sizes=(64,), learning_rate_init=1e-3,
                                               max_iter=2000, early_stopping=True,
                                               validation_fraction=0.15, n_iter_no_change=30,
                                               random_state=seed))]),
                {"mlp__alpha": [1e-4, 1e-2]})
    if name == "DNN":
        return TorchRegressor(arch="dnn", hidden=(256, 128, 64), dropout=0.2, **nn), None
    if name == "CNN1D":
        return TorchRegressor(arch="cnn1d", dropout=0.3, **nn), None
    raise ValueError(f"unknown model {name}")
