from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURE_NAMES = V_COLS + ["log_amount", "hour_sin", "hour_cos"]


def load_creditcard(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"Time", "Amount", "Class", *V_COLS} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing expected columns: {sorted(missing)}")
    return df


def make_synthetic(n: int = 100_000, fraud_rate: float = 0.002, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_fraud = max(2, int(n * fraud_rate))
    n_norm = n - n_fraud

    scales = np.linspace(1.9, 0.35, 28)
    centres = rng.normal(0, 1.0, size=(3, 28)) * scales * 0.8
    seg = rng.choice(3, size=n_norm, p=[0.6, 0.3, 0.1])
    latent = rng.normal(size=(n_norm, 5))
    mix = rng.normal(size=(5, 28)) * 0.5
    Xn = centres[seg] + (latent @ mix) + rng.standard_t(8, size=(n_norm, 28)) * scales * 0.6
    Xn[:, 5] += 0.3 * Xn[:, 0] ** 2
    Xn[:, 8] += 0.3 * Xn[:, 2] * Xn[:, 3]

    risky = np.array([2, 3, 9, 11, 13, 16, 17])
    Xf = centres[rng.choice(3, size=n_fraud)] + rng.normal(size=(n_fraud, 28)) * scales * 0.8
    intensity = rng.uniform(0.4, 1.0, size=(n_fraud, 1)) ** 2 * 5.0
    for i in range(n_fraud):
        k = rng.integers(2, len(risky) + 1)
        cols = rng.choice(risky, size=k, replace=False)
        Xf[i, cols] += -intensity[i] * rng.uniform(0.6, 1.2, size=k)

    t_n = rng.uniform(0, 172_800, n_norm)
    hour = (t_n // 3600) % 24
    keep = rng.uniform(size=n_norm) < (0.35 + 0.65 * np.sin(np.pi * (hour - 6) / 18).clip(0, 1))
    t_n[~keep] = rng.uniform(8 * 3600, 22 * 3600, (~keep).sum())
    t_f = rng.uniform(0, 172_800, n_fraud)
    amt_n = rng.lognormal(3.4, 1.3, n_norm)
    amt_f = np.where(rng.uniform(size=n_fraud) < 0.5, rng.lognormal(1.0, 1.0, n_fraud),
                     rng.lognormal(5.0, 1.0, n_fraud))

    df = pd.DataFrame(np.vstack([Xn, Xf]), columns=V_COLS)
    df.insert(0, "Time", np.concatenate([t_n, t_f]))
    df["Amount"] = np.round(np.concatenate([amt_n, amt_f]), 2)
    df["Class"] = np.r_[np.zeros(n_norm, int), np.ones(n_fraud, int)]
    return df.sample(frac=1, random_state=seed).sort_values("Time").reset_index(drop=True)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    hour = (df["Time"].to_numpy() // 3600) % 24
    out = df[V_COLS].copy()
    out["log_amount"] = np.log1p(df["Amount"].clip(lower=0))
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return out[FEATURE_NAMES]


@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    scaler: StandardScaler

    def X(self, part: str) -> np.ndarray:
        return self.scaler.transform(engineer(getattr(self, part)))


def time_split(df: pd.DataFrame, train_on: str = "normal",
               frac=(0.6, 0.2, 0.2)) -> Splits:
    if train_on not in ("normal", "all"):
        raise ValueError("train_on must be 'normal' or 'all'")
    df = df.sort_values("Time").reset_index(drop=True)
    a = int(len(df) * frac[0])
    b = int(len(df) * (frac[0] + frac[1]))
    train, val, test = df.iloc[:a], df.iloc[a:b], df.iloc[b:]
    if train_on == "normal":
        train = train[train["Class"] == 0]
    scaler = StandardScaler().fit(engineer(train))
    return Splits(train.reset_index(drop=True), val.reset_index(drop=True),
                  test.reset_index(drop=True), scaler)
