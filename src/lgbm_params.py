# -*- coding: utf-8 -*-
"""Parametros LightGBM (Tabela 5, Mathematics 2025) e utilitarios compartilhados."""
from __future__ import annotations

import numpy as np

TEST_TAIL = 15
TRAIN_FRAC_OF_REST = 0.70
WINDOW = 7

LGBM_PARAMS = {
    "boosting_type": "gbdt",
    "objective": "regression",
    "metric": "mse",
    "learning_rate": 0.01,
    "n_estimators": 130,
    "num_leaves": 18,
    "max_depth": 10,
    "min_child_samples": 11,
    "subsample": 0.6,
    "subsample_freq": 0,
    "reg_lambda": 0.001,
    "reg_alpha": 0.01,
    "max_bin": 250,
    "verbosity": -1,
    "random_state": 42,
}

ALPHAS = (0.0, 0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 1.0)


def temporal_split(n: int):
    test_start = n - TEST_TAIL
    n_train = int(round(test_start * TRAIN_FRAC_OF_REST))
    n_train = max(1, min(n_train, test_start - 1))
    return np.arange(0, n_train), np.arange(n_train, test_start), np.arange(test_start, n)


def make_windows(Xf: np.ndarray, yc: np.ndarray, yd: np.ndarray, split: np.ndarray):
    n, fdim = Xf.shape
    buckets = {s: [] for s in ("train", "val", "test")}
    for t in range(WINDOW - 1, n - 1):
        tgt = t + 1
        sp = str(split[tgt])
        feat = Xf[t - WINDOW + 1 : t + 1].reshape(-1)
        buckets[sp].append((feat, yc[tgt], yd[tgt]))
    out = {}
    for sp, rows in buckets.items():
        if not rows:
            out[sp] = (np.empty((0, WINDOW * fdim)), np.empty((0,)), np.empty((0,)))
            continue
        a, b, c = zip(*rows)
        out[sp] = (np.asarray(a), np.asarray(b), np.asarray(c))
    return out


def metrics(y_pred: np.ndarray, y_disc: np.ndarray) -> dict:
    y_ref = np.clip(np.rint(y_disc), 1, 5)
    y_hat = np.clip(np.rint(y_pred), 1, 5).astype(int)
    return {
        "mae": float(np.mean(np.abs(y_pred - y_ref))),
        "accuracy": float(np.mean(y_hat == y_ref.astype(int))),
        "n": int(len(y_ref)),
    }
