"""
ffn/infer.py
------------
Volatility forecast WITHOUT PyTorch, for the deployed dashboard and chatbot.

The trained network is tiny (a few thousand weights), so its forward pass is three
matrix products. ffn/export_numpy.py copies the weights from vol_model.pt into
ffn/artifacts/vol_model.npz, and this module runs them with plain numpy. That keeps
the web app's install small (no ~1 GB torch download) and fast to start.

The numbers match the PyTorch model (checked in ffn/export_numpy.py --check).
"""

import os

import numpy as np
import pandas as pd

from ffn.vol_features import build_vol_features

NPZ_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts", "vol_model.npz")
_CACHE = {}


def _load(path: str) -> dict:
    if path not in _CACHE:
        z = np.load(path)
        n_layers = len([k for k in z.files if k.startswith("W")])
        _CACHE[path] = {
            "W": [z[f"W{i}"] for i in range(n_layers)],
            "b": [z[f"b{i}"] for i in range(n_layers)],
            "mean": z["mean"], "std": z["std"],
            "y_mean": float(z["y_mean"]), "y_std": float(z["y_std"]),
        }
    return _CACHE[path]


def forward(model: dict, x: np.ndarray) -> float:
    """x: one normalized feature vector. ReLU after every layer except the last."""
    h = x.astype(np.float32)
    last = len(model["W"]) - 1
    for i, (W, b) in enumerate(zip(model["W"], model["b"])):
        h = h @ W.T + b
        if i < last:
            h = np.maximum(h, 0.0)
    return float(h.reshape(-1)[0])


def predict_next_volatility(df: pd.DataFrame, model_path: str = "") -> float:
    """
    Expected AVERAGE DAILY RANGE over the next 3 trading days, as a fraction of price
    (0.02 means 2%). `df` needs Open/High/Low/Close/Volume columns, oldest row first.
    """
    model = _load(model_path or NPZ_PATH)
    feats = build_vol_features(df).dropna()
    if feats.empty:
        raise ValueError("Not enough price history to compute the volatility features")
    x = (feats.iloc[-1].values.astype(np.float32) - model["mean"]) / model["std"]
    x = np.clip(x, -5.0, 5.0)
    z = forward(model, x)
    return float(np.exp(z * model["y_std"] + model["y_mean"]))
