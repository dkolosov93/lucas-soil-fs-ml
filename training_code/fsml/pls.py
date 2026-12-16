"""PLS1 (single-response) regression by NIPALS, used by the VIP and CARS feature selectors.

One fit with A components gives the regression vectors for every model with 1..A components,
which makes choosing the number of components by cross-validation cheap.
"""
from __future__ import annotations

import numpy as np


def nipals(X: np.ndarray, y: np.ndarray, n_components: int):
    """X and y must be mean-centred. Returns weights W, loadings P, y-loadings q and scores T."""
    Xk = np.array(X, dtype=float, copy=True)
    yk = np.array(y, dtype=float, copy=True)
    n, p = Xk.shape
    W, P, q, T = [], [], [], []
    for _ in range(min(n_components, n - 1, p)):
        w = Xk.T @ yk
        norm = np.linalg.norm(w)
        if norm < 1e-12:
            break
        w /= norm
        t = Xk @ w
        tt = t @ t
        if tt < 1e-12:
            break
        p_a = Xk.T @ t / tt
        q_a = (yk @ t) / tt
        Xk -= np.outer(t, p_a)
        yk -= q_a * t
        W.append(w), P.append(p_a), q.append(q_a), T.append(t)
    if not W:
        raise ValueError("PLS could not extract any component")
    return np.column_stack(W), np.column_stack(P), np.array(q), np.column_stack(T)


def coefficients(W: np.ndarray, P: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Column a-1 holds the regression vector of the model with the first a components."""
    A = W.shape[1]
    B = np.zeros((W.shape[0], A))
    for a in range(1, A + 1):
        R = W[:, :a] @ np.linalg.inv(P[:, :a].T @ W[:, :a])
        B[:, a - 1] = R @ q[:a]
    return B


def cv_rmse(X: np.ndarray, y: np.ndarray, max_components: int, splits) -> np.ndarray:
    """Cross-validated RMSE for 1..max_components components (inf where not available)."""
    sse = np.zeros(max_components)
    n_total = 0
    for tr, te in splits:
        xm, ym = X[tr].mean(axis=0), y[tr].mean()
        W, P, q, _ = nipals(X[tr] - xm, y[tr] - ym, max_components)
        B = coefficients(W, P, q)
        pred = (X[te] - xm) @ B + ym
        err = ((pred - y[te][:, None]) ** 2).sum(axis=0)
        sse[: len(err)] += err
        sse[len(err):] = np.inf
        n_total += len(te)
    return np.sqrt(sse / n_total)


def vip_scores(W: np.ndarray, q: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Variable importance in projection for a PLS1 model (W has unit-norm columns)."""
    ss = (q ** 2) * (T ** 2).sum(axis=0)
    p = W.shape[0]
    return np.sqrt(p * (W ** 2 @ ss) / ss.sum())
