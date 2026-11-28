"""
ffn/train.py
------------
Train the feed-forward network on the walk-forward split from ffn/dataset.py and
benchmark it against simple baselines on the SAME features and the SAME split.

Run from the repo root:
    python -m ffn.train
"""

import argparse
import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from ffn.dataset import build_dataset, describe
from ffn.model import FFN, predict_proba, save_model


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_ffn(ds, seed=0, epochs=200, patience=15, lr=1e-3, weight_decay=1e-3,
              batch_size=256, dropout=0.3):
    """Train with early stopping on VALIDATION loss. The test set is never used here."""
    set_seed(seed)
    model = FFN(len(ds.feature_names), dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    Xtr, ytr = torch.from_numpy(ds.train.X), torch.from_numpy(ds.train.y)
    Xva, yva = torch.from_numpy(ds.val.X), torch.from_numpy(ds.val.y)

    best_loss, best_state, bad = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss_fn(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva), yva).item()
        if val_loss < best_loss - 1e-4:
            best_loss, best_state, bad = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    return model, epoch + 1, best_loss


def score(y, proba):
    pred = (proba >= 0.5).astype(float)
    acc = float((pred == y).mean())
    try:
        auc = float(roc_auc_score(y, proba))
    except ValueError:
        auc = float("nan")
    return acc, auc


def main(data_dir="data", horizon=3, n_seeds=5, save=True):
    ds = build_dataset(data_dir=data_dir, horizon=horizon)
    describe(ds)
    yva, yte = ds.val.y, ds.test.y
    rows = []

    # ---- Baseline 1: always predict the majority class seen in TRAIN ----
    maj = float(ds.train.y.mean() >= 0.5)
    rows.append(("Majority class", *score(yva, np.full_like(yva, maj)),
                 *score(yte, np.full_like(yte, maj))))

    # ---- Baseline 2: logistic regression ----
    lr = LogisticRegression(max_iter=1000).fit(ds.train.X, ds.train.y)
    rows.append(("Logistic regression",
                 *score(yva, lr.predict_proba(ds.val.X)[:, 1]),
                 *score(yte, lr.predict_proba(ds.test.X)[:, 1])))

    # ---- Baseline 3: XGBoost (shallow, to limit overfitting) ----
    xgb = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05,
                        subsample=0.8, eval_metric="logloss", verbosity=0,
                        random_state=0).fit(ds.train.X, ds.train.y)
    rows.append(("XGBoost",
                 *score(yva, xgb.predict_proba(ds.val.X)[:, 1]),
                 *score(yte, xgb.predict_proba(ds.test.X)[:, 1])))

    # ---- FFN: several seeds, because one run on noisy data proves little ----
    accs_va, aucs_va, accs_te, aucs_te, models, val_losses = [], [], [], [], [], []
    for seed in range(n_seeds):
        model, n_ep, vloss = train_ffn(ds, seed=seed)
        a_va, u_va = score(yva, predict_proba(model, ds.val.X))
        a_te, u_te = score(yte, predict_proba(model, ds.test.X))
        accs_va.append(a_va); aucs_va.append(u_va)
        accs_te.append(a_te); aucs_te.append(u_te)
        models.append(model); val_losses.append(vloss)
        print(f"  FFN seed {seed}: {n_ep:3d} epochs | val acc {a_va:.3f} AUC {u_va:.3f} "
              f"| test acc {a_te:.3f} AUC {u_te:.3f}")
    rows.append((f"FFN (mean of {n_seeds} seeds)", np.mean(accs_va), np.mean(aucs_va),
                 np.mean(accs_te), np.mean(aucs_te)))

    print("\n" + "=" * 74)
    print(f"{'Model':30s} {'Val acc':>8s} {'Val AUC':>8s} {'Test acc':>9s} {'Test AUC':>9s}")
    print("-" * 74)
    for name, va, vu, ta, tu in rows:
        print(f"{name:30s} {va:8.3f} {vu:8.3f} {ta:9.3f} {tu:9.3f}")
    print("=" * 74)
    print(f"FFN test accuracy std across seeds: {np.std(accs_te):.3f}")
    n = len(yte)
    print(f"Test rows: {n}. One standard error on accuracy is about "
          f"{np.sqrt(0.25 / n):.3f}; real noise is larger because rows overlap in time\n"
          f"and the 25 stocks move together. Gaps smaller than ~0.02 are not meaningful.")

    if save:
        best = int(np.argmin(val_losses))   # pick by VALIDATION loss, never by test
        save_model(models[best], ds)
        print(f"Saved the seed-{best} model (lowest validation loss) to ffn/artifacts/ffn_model.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--no-save", action="store_true")
    a = p.parse_args()
    main(a.data_dir, a.horizon, a.seeds, save=not a.no_save)