"""Feature selection and feature extraction methods with a fit/transform interface.

Selection methods keep a subset of the original bands (returned in spectral order).
Extraction methods (PCA, autoencoder) return new features (components or codes).
All of them are fitted on the training part of a fold only.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import f_regression
from sklearn.linear_model import Lasso, LassoCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from . import pls
from .config import Config
from .neural import train_autoencoder


class Selector:
    kind = "selection"

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.support_ = None

    def fit(self, X, y):
        raise NotImplementedError

    def transform(self, X):
        return X[:, self.support_]

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)

    @property
    def n_out(self) -> int:
        return len(self.support_)


class NoSelection(Selector):
    def fit(self, X, y):
        self.support_ = np.arange(X.shape[1])
        return self


class LassoSelector(Selector):
    """Bands with non-zero LASSO coefficients (alpha by cross-validation), at most n_max."""

    def __init__(self, n_max=100, n_alphas=30, cv=3, seed=0):
        super().__init__(seed)
        self.n_max, self.n_alphas, self.cv = n_max, n_alphas, cv

    def fit(self, X, y):
        Xs = StandardScaler().fit_transform(X)
        y = np.asarray(y, dtype=float)
        # Explicit penalty grid (works with every scikit-learn version): from the smallest alpha
        # that sets all coefficients to zero down to 1/1000 of it.
        alpha_max = max(np.abs(Xs.T @ (y - y.mean())).max() / len(y), 1e-8)
        alphas = np.logspace(np.log10(alpha_max), np.log10(alpha_max * 1e-3), self.n_alphas)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = LassoCV(alphas=alphas, cv=KFold(self.cv, shuffle=True, random_state=self.seed),
                            max_iter=5000, tol=1e-3, selection="random", random_state=self.seed,
                            n_jobs=1).fit(Xs, y)
            coef = model.coef_
            if not np.any(coef):        # everything shrunk to zero: use the weakest penalty tried
                coef = Lasso(alpha=model.alphas_.min(), max_iter=5000, tol=1e-3,
                             selection="random", random_state=self.seed).fit(Xs, y).coef_
        nonzero = np.flatnonzero(coef)
        if len(nonzero) == 0:           # still nothing: fall back to the strongest correlations
            nonzero = np.argsort(-np.abs(f_regression(Xs, y)[0]))[: self.n_max]
        elif len(nonzero) > self.n_max:
            nonzero = nonzero[np.argsort(-np.abs(coef[nonzero]))[: self.n_max]]
        self.alpha_ = float(model.alpha_)
        self.support_ = np.sort(nonzero)
        return self


class ReliefFSelector(Selector):
    """RReliefF (Robnik-Sikonja and Kononenko, 2003): the n_keep bands with the largest weights."""

    def __init__(self, n_keep=100, k=10, seed=0):
        super().__init__(seed)
        self.n_keep, self.k = n_keep, k

    def fit(self, X, y):
        n, p = X.shape
        k = min(self.k, n - 1)
        lo, hi = X.min(axis=0), X.max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        Xn = (X - lo) / span
        y = np.asarray(y, dtype=float)
        yn = (y - y.min()) / ((y.max() - y.min()) or 1.0)
        D = cdist(Xn, Xn, metric="cityblock")
        np.fill_diagonal(D, np.inf)
        neighbours = np.argpartition(D, k, axis=1)[:, :k]
        n_dc, n_da, n_dcda = 0.0, np.zeros(p), np.zeros(p)
        for i in range(n):
            nb = neighbours[i]
            da = np.abs(Xn[nb] - Xn[i])            # k x p
            dc = np.abs(yn[nb] - yn[i])            # k
            n_dc += dc.sum() / k
            n_da += da.sum(axis=0) / k
            n_dcda += (dc[:, None] * da).sum(axis=0) / k
        if n_dc <= 0 or n_dc >= n:
            self.weights_ = np.zeros(p)
        else:
            self.weights_ = n_dcda / n_dc - (n_da - n_dcda) / (n - n_dc)
        self.support_ = np.sort(np.argsort(-self.weights_)[: min(self.n_keep, p)])
        return self


class MRMRSelector(Selector):
    """Greedy mRMR, F-test relevance divided by mean absolute correlation (FCQ variant)."""

    def __init__(self, n_keep=100, seed=0):
        super().__init__(seed)
        self.n_keep = n_keep

    def fit(self, X, y):
        n, p = X.shape
        relevance = np.nan_to_num(f_regression(X, y)[0])
        sd = X.std(axis=0)
        Xs = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
        selected = [int(np.argmax(relevance))]
        redundancy = np.zeros(p)
        for _ in range(min(self.n_keep, p) - 1):
            redundancy += np.abs(Xs.T @ Xs[:, selected[-1]]) / n
            score = relevance / np.maximum(redundancy / len(selected), 1e-6)
            score[selected] = -np.inf
            selected.append(int(np.argmax(score)))
        self.order_ = np.array(selected)
        self.support_ = np.sort(self.order_)
        return self


class VIPSelector(Selector):
    """The n_keep bands with the largest PLS variable-importance-in-projection scores."""

    def __init__(self, n_keep=100, max_components=15, cv=5, seed=0):
        super().__init__(seed)
        self.n_keep, self.max_components, self.cv = n_keep, max_components, cv

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        splits = list(KFold(self.cv, shuffle=True, random_state=self.seed).split(X))
        rmse = pls.cv_rmse(X, y, self.max_components, splits)
        self.n_components_ = int(np.argmin(rmse)) + 1
        W, _P, q, T = pls.nipals(X - X.mean(axis=0), y - y.mean(), self.n_components_)
        self.vip_ = pls.vip_scores(W, q, T)
        self.support_ = np.sort(np.argsort(-self.vip_)[: min(self.n_keep, X.shape[1])])
        return self


class CARSSelector(Selector):
    """Competitive adaptive reweighted sampling (Li et al., 2009) with PLS."""

    def __init__(self, n_runs=50, max_components=10, cv=5, sample_ratio=0.8, seed=0):
        super().__init__(seed)
        self.n_runs, self.max_components, self.cv, self.sample_ratio = n_runs, max_components, cv, sample_ratio

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        a = (p / 2) ** (1 / (self.n_runs - 1))
        k = np.log(p / 2) / (self.n_runs - 1)
        current = np.arange(p)
        splits = list(KFold(self.cv, shuffle=True, random_state=self.seed).split(X))
        best_rmse, best_subset = np.inf, current
        for run in range(1, self.n_runs + 1):
            rows = rng.choice(n, int(self.sample_ratio * n), replace=False)
            Xc, yc = X[rows][:, current], y[rows]
            A = min(self.max_components, len(current), len(rows) - 1)
            W, P, q, _ = pls.nipals(Xc - Xc.mean(axis=0), yc - yc.mean(), A)
            weights = np.abs(pls.coefficients(W, P, q)[:, -1])
            weights = weights / weights.sum() if weights.sum() > 0 else np.full(len(current), 1 / len(current))
            # exponentially decreasing function: share of variables kept after this run
            n_keep = max(2, int(round(a * np.exp(-k * run) * p)))
            top = np.argsort(-weights)[: min(n_keep, len(current))]
            kept, w_kept = current[top], weights[top]
            w_kept = w_kept / w_kept.sum() if w_kept.sum() > 0 else np.full(len(kept), 1 / len(kept))
            # adaptive reweighted sampling among the kept variables
            draw = rng.choice(len(kept), size=len(kept), replace=True, p=w_kept)
            current = np.sort(kept[np.unique(draw)])
            A_cv = min(self.max_components, len(current))
            rmse = pls.cv_rmse(X[:, current], y, A_cv, splits).min()
            if rmse < best_rmse:
                best_rmse, best_subset = rmse, current
        self.rmsecv_ = best_rmse
        self.support_ = best_subset
        return self


class PCAExtractor(Selector):
    kind = "extraction"

    def __init__(self, variance=0.999, max_components=50, seed=0):
        super().__init__(seed)
        self.variance, self.max_components = variance, max_components

    def fit(self, X, y=None):
        full = PCA(n_components=min(X.shape) - 1, svd_solver="full").fit(X)
        needed = int(np.searchsorted(np.cumsum(full.explained_variance_ratio_), self.variance) + 1)
        self.n_components_ = max(1, min(needed, self.max_components))
        self.pca_ = PCA(n_components=self.n_components_, svd_solver="full").fit(X)
        self.loadings_ = self.pca_.components_          # components x bands
        self.support_ = np.arange(self.n_components_)
        return self

    def transform(self, X):
        return self.pca_.transform(X)


class AEExtractor(Selector):
    kind = "extraction"

    def __init__(self, latent=20, nn_params=None, seed=0):
        super().__init__(seed)
        self.latent, self.nn_params = latent, nn_params or {}

    def fit(self, X, y=None):
        self.scaler_ = StandardScaler().fit(X)
        self.ae_, self.device_ = train_autoencoder(self.scaler_.transform(X), self.latent,
                                                   seed=self.seed, **self.nn_params)
        self.support_ = np.arange(self.latent)
        return self

    def transform(self, X):
        Xs = torch.as_tensor(self.scaler_.transform(X), dtype=torch.float32, device=self.device_)
        with torch.no_grad():
            return self.ae_.encoder(Xs).cpu().numpy()

    def mean_abs_jacobian(self, X) -> np.ndarray:
        """Mean |d code / d band| over samples (latent x bands), in the original band units."""
        Xs = torch.as_tensor(self.scaler_.transform(X), dtype=torch.float32, device=self.device_)
        total = torch.zeros(self.latent, Xs.shape[1], device=self.device_)
        for x in Xs:
            J = torch.autograd.functional.jacobian(self.ae_.encoder, x.unsqueeze(0))
            total += J.reshape(self.latent, -1).abs()
        J = (total / len(Xs)).cpu().numpy()
        return J / self.scaler_.scale_[None, :]


def make_selector(name: str, cfg: Config, seed: int) -> Selector:
    nn_params = dict(lr=cfg.nn_lr, weight_decay=cfg.nn_weight_decay, batch_size=cfg.nn_batch_size,
                     max_epochs=cfg.nn_max_epochs, patience=cfg.nn_patience,
                     val_fraction=cfg.nn_val_fraction, device=cfg.nn_device)
    return {
        "None": lambda: NoSelection(seed),
        "PCA": lambda: PCAExtractor(cfg.pca_variance, cfg.pca_max_components, seed),
        "LASSO": lambda: LassoSelector(cfg.n_selected, cfg.lasso_alphas, 3, seed),
        "RReliefF": lambda: ReliefFSelector(cfg.n_selected, cfg.relieff_neighbours, seed),
        "mRMR": lambda: MRMRSelector(cfg.n_selected, seed),
        "AE": lambda: AEExtractor(cfg.ae_latent, nn_params, seed),
        "VIP": lambda: VIPSelector(cfg.n_selected, cfg.vip_max_components, 5, seed),
        "CARS": lambda: CARSSelector(cfg.cars_runs, cfg.cars_max_components, 5, 0.8, seed),
    }[name]()
