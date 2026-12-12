from __future__ import annotations

import copy
import importlib.util

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


class AutoencoderDetector:
    def __init__(self, hidden=(16, 8), latent=4, epochs=80, batch_size=256, lr=1e-3,
                 weight_decay=1e-5, patience=8, val_frac=0.1, seed=42, backend="auto"):
        self.hidden, self.latent = tuple(hidden), latent
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.weight_decay, self.patience, self.val_frac = weight_decay, patience, val_frac
        self.seed = seed
        self.backend = ("torch" if torch_available() else "sklearn") if backend == "auto" else backend
        self.history_: list[tuple[float, float]] = []

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float32)
        (self._fit_torch if self.backend == "torch" else self._fit_sklearn)(X)
        return self

    def _fit_sklearn(self, X):
        layers = (*self.hidden, self.latent, *reversed(self.hidden))
        self.net_ = MLPRegressor(hidden_layer_sizes=layers, activation="tanh", solver="adam", alpha=self.weight_decay,
                                 batch_size=self.batch_size, learning_rate_init=self.lr,
                                 max_iter=self.epochs, early_stopping=True,
                                 validation_fraction=self.val_frac, n_iter_no_change=self.patience,
                                 random_state=self.seed)
        self.net_.fit(X, X)
        self.history_ = [(l, float("nan")) for l in self.net_.loss_curve_]

    def _fit_torch(self, X):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        d = X.shape[1]

        def mlp(dims):
            layers = []
            for a, b in zip(dims[:-1], dims[1:]):
                layers += [nn.Linear(a, b), nn.ReLU()]
            return layers[:-1]

        enc_dims = [d, *self.hidden, self.latent]
        dec_dims = enc_dims[::-1]
        net = nn.Sequential(*mlp(enc_dims), nn.ReLU(), *mlp(dec_dims))

        idx = rng.permutation(len(X))
        n_val = max(1, int(len(X) * self.val_frac))
        Xv = torch.from_numpy(X[idx[:n_val]])
        Xt = torch.from_numpy(X[idx[n_val:]])
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()

        best, best_state, bad = np.inf, None, 0
        for _ in range(self.epochs):
            net.train()
            perm = torch.randperm(len(Xt))
            tot = 0.0
            for i in range(0, len(Xt), self.batch_size):
                xb = Xt[perm[i:i + self.batch_size]]
                opt.zero_grad()
                loss = loss_fn(net(xb), xb)
                loss.backward()
                opt.step()
                tot += loss.item() * len(xb)
            net.eval()
            with torch.no_grad():
                v = loss_fn(net(Xv), Xv).item()
            self.history_.append((tot / len(Xt), v))
            if v < best - 1e-5:
                best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        self.net_ = net

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if self.backend == "torch":
            import torch
            with torch.no_grad():
                return self.net_(torch.from_numpy(X)).numpy()
        return self.net_.predict(X)

    def score(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, dtype=np.float32) - self.reconstruct(X)) ** 2).mean(axis=1)


class IsolationForestDetector:
    def __init__(self, n_estimators=200, seed=42):
        self.model = IsolationForest(n_estimators=n_estimators, random_state=seed, n_jobs=-1)

    def fit(self, X):
        self.model.fit(X)
        return self

    def score(self, X):
        return -self.model.score_samples(X)


class OneClassSVMDetector:
    def __init__(self, nu=0.01, max_train=10_000, seed=42):
        self.model = OneClassSVM(kernel="rbf", gamma="scale", nu=nu)
        self.max_train, self.seed = max_train, seed

    def fit(self, X):
        if len(X) > self.max_train:
            X = X[np.random.default_rng(self.seed).choice(len(X), self.max_train, replace=False)]
        self.model.fit(X)
        return self

    def score(self, X):
        return -self.model.decision_function(X)
