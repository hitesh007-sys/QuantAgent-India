"""
ffn/export_numpy.py
-------------------
Developer tool (needs torch): copy the trained volatility network from
ffn/artifacts/vol_model.pt into ffn/artifacts/vol_model.npz so the web app can run it
with numpy only (see ffn/infer.py).

Run from the repo root after (re)training:
    python -m ffn.export_numpy            # export
    python -m ffn.export_numpy --check    # export, then compare against PyTorch on real data
"""

import argparse
import os

import numpy as np
import torch

PT_PATH = "ffn/artifacts/vol_model.pt"
NPZ_PATH = "ffn/artifacts/vol_model.npz"


def export(pt_path=PT_PATH, npz_path=NPZ_PATH):
    ckpt = torch.load(pt_path, weights_only=False)
    sd = ckpt["state_dict"]
    layers = sorted({int(k.split(".")[1]) for k in sd})        # the Linear layers, in order
    arrays = {}
    for n, idx in enumerate(layers):
        arrays[f"W{n}"] = sd[f"net.{idx}.weight"].numpy().astype(np.float32)
        arrays[f"b{n}"] = sd[f"net.{idx}.bias"].numpy().astype(np.float32)
    np.savez(npz_path, mean=np.asarray(ckpt["mean"], dtype=np.float32),
             std=np.asarray(ckpt["std"], dtype=np.float32),
             y_mean=np.float32(ckpt["y_mean"]), y_std=np.float32(ckpt["y_std"]), **arrays)
    print(f"Exported {len(layers)} layers to {npz_path} ({os.path.getsize(npz_path)} bytes)")


def check(data_dir="data"):
    """numpy forward pass vs the PyTorch model, on the latest row and 200 older rows per stock."""
    from ffn.dataset import DEFAULT_TICKERS
    from ffn.features import load_stock
    from ffn.infer import _load, forward
    from ffn.model import FFN
    from ffn.vol_features import build_vol_features

    ckpt = torch.load(PT_PATH, weights_only=False)
    net = FFN(ckpt["n_features"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    m = _load(NPZ_PATH)
    worst = 0.0
    n = 0
    for t in DEFAULT_TICKERS:
        path = os.path.join(data_dir, f"{t}_daily.csv")
        if not os.path.exists(path):
            continue
        feats = build_vol_features(load_stock(t, data_dir)).dropna().iloc[-200:]
        X = np.clip((feats.values.astype(np.float32) - m["mean"]) / m["std"], -5, 5).astype(np.float32)
        with torch.no_grad():
            ref = net(torch.from_numpy(X)).numpy()
        got = np.array([forward(m, x) for x in X])
        worst = max(worst, float(np.abs(ref - got).max()))
        n += len(X)
    print(f"Compared {n} rows: largest difference between numpy and PyTorch = {worst:.2e}")
    assert worst < 1e-4, "numpy and torch disagree"
    print("OK: the numpy forecaster matches the PyTorch model.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--data-dir", default="data")
    a = p.parse_args()
    export()
    if a.check:
        check(a.data_dir)
