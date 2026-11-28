"""
ffn/model.py
------------
The feed-forward network for QuantAgent-India, plus helpers to save and load it
so the Decision Agent can use it later (Step 3).
"""

import os

import numpy as np
import torch
import torch.nn as nn


class FFN(nn.Module):
    """13 features -> 32 -> 16 -> 1 logit (probability the price is higher in N days)."""

    def __init__(self, n_features: int, hidden=(32, 16), dropout: float = 0.3):
        super().__init__()
        layers, prev = [], n_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


@torch.no_grad()
def predict_proba(model: FFN, X: np.ndarray) -> np.ndarray:
    """Probability of 'up' for each row of an already-normalized feature matrix."""
    model.eval()
    return torch.sigmoid(model(torch.from_numpy(X))).numpy()


def save_model(model: FFN, ds, path: str = "ffn/artifacts/ffn_model.pt") -> None:
    """Save weights together with the normalization stats they depend on."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_features": len(ds.feature_names),
            "feature_names": ds.feature_names,
            "mean": ds.mean,
            "std": ds.std,
            "horizon": ds.horizon,
        },
        path,
    )


def load_model(path: str = "ffn/artifacts/ffn_model.pt"):
    ckpt = torch.load(path, weights_only=False)
    model = FFN(ckpt["n_features"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt