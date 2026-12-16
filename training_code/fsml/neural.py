"""PyTorch models with a scikit-learn interface: DNN and 1D-CNN regressors, and an autoencoder."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler
from torch import nn


def _device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class DNN(nn.Module):
    def __init__(self, n_in: int, hidden=(256, 128, 64), dropout: float = 0.2):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)


class CNN1D(nn.Module):
    """Three convolution blocks along the spectrum, then a small dense head."""

    def __init__(self, n_in: int, dropout: float = 0.3):
        super().__init__()
        layers, length, channels = [], n_in, 1
        for out_ch, k in ((16, 7), (32, 5), (64, 3)):
            layers += [nn.Conv1d(channels, out_ch, k, padding=k // 2), nn.BatchNorm1d(out_ch), nn.ReLU()]
            if length >= 16:            # pool only while the sequence is long enough
                layers.append(nn.MaxPool1d(2))
                length //= 2
            channels = out_ch
        layers.append(nn.AdaptiveAvgPool1d(8))
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8, 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1))).squeeze(1)


def _train(model, X, y, *, lr, weight_decay, batch_size, max_epochs, patience, val_fraction,
           seed, device, loss_target=None):
    """Mini-batch Adam with early stopping on a random validation split. Returns the best model."""
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.permutation(n)
    n_val = max(2, int(round(val_fraction * n))) if n >= 20 else 0
    val, tr = idx[:n_val], idx[n_val:]
    Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y if loss_target is None else loss_target, dtype=torch.float32, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    best, best_state, wait = np.inf, None, 0
    for _epoch in range(max_epochs):
        model.train()
        order = rng.permutation(tr)
        for start in range(0, len(order), batch_size):
            b = order[start:start + batch_size]
            if len(b) < 2:              # batch normalisation needs at least two samples
                continue
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            check = val if n_val else tr
            val_loss = loss_fn(model(Xt[check]), yt[check]).item()
        if val_loss < best - 1e-6:
            best, wait = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


class TorchRegressor(RegressorMixin, BaseEstimator):
    """DNN or 1D-CNN regressor. Inputs and target are standardised inside fit."""

    def __init__(self, arch="dnn", hidden=(256, 128, 64), dropout=0.2, lr=1e-3, weight_decay=1e-4,
                 batch_size=32, max_epochs=400, patience=30, val_fraction=0.15,
                 random_state=0, device="auto"):
        self.arch = arch
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.random_state = random_state
        self.device = device

    def fit(self, X, y):
        _seed(self.random_state)
        self.device_ = _device(self.device)
        self.scaler_ = StandardScaler().fit(X)
        y = np.asarray(y, dtype=float)
        self.y_mean_, self.y_std_ = y.mean(), (y.std() or 1.0)
        Xs = self.scaler_.transform(X)
        ys = (y - self.y_mean_) / self.y_std_
        n_in = Xs.shape[1]
        net = DNN(n_in, self.hidden, self.dropout) if self.arch == "dnn" else CNN1D(n_in, self.dropout)
        self.model_ = _train(net.to(self.device_), Xs, ys, lr=self.lr, weight_decay=self.weight_decay,
                             batch_size=self.batch_size, max_epochs=self.max_epochs,
                             patience=self.patience, val_fraction=self.val_fraction,
                             seed=self.random_state, device=self.device_)
        return self

    def predict(self, X):
        Xs = torch.as_tensor(self.scaler_.transform(X), dtype=torch.float32, device=self.device_)
        out = []
        with torch.no_grad():
            for start in range(0, len(Xs), 4096):
                out.append(self.model_(Xs[start:start + 4096]).cpu().numpy())
        return np.concatenate(out) * self.y_std_ + self.y_mean_


class Autoencoder(nn.Module):
    def __init__(self, n_in: int, latent: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_in, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU(),
                                     nn.Linear(64, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, 64), nn.ReLU(), nn.Linear(64, 256), nn.ReLU(),
                                     nn.Linear(256, n_in))

    def forward(self, x):
        return self.decoder(self.encoder(x))


class _ReconstructionWrapper(nn.Module):
    """Lets the shared training loop fit an autoencoder (target = input)."""

    def __init__(self, ae):
        super().__init__()
        self.ae = ae

    def forward(self, x):
        return self.ae(x)


def train_autoencoder(X: np.ndarray, latent: int, *, lr, weight_decay, batch_size, max_epochs,
                      patience, val_fraction, seed, device="auto"):
    _seed(seed)
    dev = _device(device)
    ae = Autoencoder(X.shape[1], latent).to(dev)
    wrapper = _train(_ReconstructionWrapper(ae), X, None, lr=lr, weight_decay=weight_decay,
                     batch_size=batch_size, max_epochs=max_epochs, patience=patience,
                     val_fraction=val_fraction, seed=seed, device=dev, loss_target=X)
    return wrapper.ae, dev
