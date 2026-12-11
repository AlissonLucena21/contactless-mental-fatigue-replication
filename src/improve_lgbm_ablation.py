# -*- coding: utf-8 -*-
"""Ablacao rapida para subir LightGBM (acc/MAE vs paper)."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.decomposition import PCA

from io_dataset import feature_columns, list_raw_files, load_sheet2, parse_meta
from preprocess import (
    RNG_SEED,
    TEST_TAIL,
    TRAIN_FRAC_OF_REST,
    WINDOW,
    classify_states,
    fatigue_aware_screen,
    minmax_scale,
    replace_outliers_zscore,
    reverse_binning,
    select_key_features,
)

OUT = Path(__file__).resolve().parents[1] / "results" / "lgbm_ablation.json"

LGBM = dict(
    boosting_type="gbdt",
    objective="regression",
    learning_rate=0.01,
    n_estimators=130,
    num_leaves=18,
    max_depth=10,
    min_child_samples=11,
    subsample=0.6,
    subsample_freq=0,
    reg_lambda=0.001,
    reg_alpha=0.01,
    max_bin=250,
    verbosity=-1,
    random_state=42,
)


def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def ear(pts):
    p1, p2, p3, p4, p5, p6 = pts
    return (dist(p2, p6) + dist(p3, p5)) / (2.0 * dist(p1, p4) + 1e-8)


def geometric_features(X136: np.ndarray) -> np.ndarray:
    xs, ys = X136[:, :68], X136[:, 68:]
    n = len(X136)
    F = np.zeros((n, 7))
    for i in range(n):
        x, y = xs[i], ys[i]

        def P(k):
            return (x[k - 1], y[k - 1])

        left = [P(37), P(38), P(39), P(40), P(41), P(42)]
        right = [P(43), P(44), P(45), P(46), P(47), P(48)]
        el, er = ear(left), ear(right)
        mar = (dist(P(52), P(58)) + dist(P(63), P(67))) / (2.0 * dist(P(49), P(55)) + 1e-8)
        F[i] = [
            el,
            er,
            (el + er) / 2,
            mar,
            dist(P(49), P(55)),
            y[29],
            (y[19] + y[24]) / 2 - (y[37] + y[44]) / 2,
        ]
    return F


def relative_xy(X136: np.ndarray) -> np.ndarray:
    """Centraliza no nariz (landmark 31) e escala pela largura interocular."""
    xs, ys = X136[:, :68].copy(), X136[:, 68:].copy()
    nx, ny = xs[:, 30], ys[:, 30]
    xs -= nx[:, None]
    ys -= ny[:, None]
    iw = np.hypot(xs[:, 42] - xs[:, 39], ys[:, 42] - ys[:, 39]) + 1e-8
    xs /= iw[:, None]
    ys /= iw[:, None]
    return np.concatenate([xs, ys], axis=1)


def eye_mouth_coords(Xrel: np.ndarray) -> np.ndarray:
    """7 coords: EAR L/R, MAR, eye center y L/R, mouth width, brow-eye."""
    # Xrel is relative 136
    return geometric_features(Xrel)


def temporal_split(n: int):
    test_start = n - TEST_TAIL
    n_train = int(round(test_start * TRAIN_FRAC_OF_REST))
    n_train = max(1, min(n_train, test_start - 1))
    return np.arange(0, n_train), np.arange(n_train, test_start), np.arange(test_start, n)


def make_windows(X, yc, yd, split, window=WINDOW, use_delta=False):
    n = len(X)
    buckets = {s: [] for s in ("train", "val", "test")}
    for t in range(window - 1, n - 1):
        target = t + 1
        sp = str(split[target])
        seq = X[t - window + 1 : t + 1]
        if use_delta:
            d = np.diff(seq, axis=0, prepend=seq[:1])
            feat = np.concatenate([seq.reshape(-1), d.reshape(-1)])
        else:
            feat = seq.reshape(-1)
        buckets[sp].append((feat, yc[target], yd[target]))
    out = {}
    for sp, rows in buckets.items():
        if not rows:
            out[sp] = (
                np.empty((0, X.shape[1] * window * (2 if use_delta else 1))),
                np.empty((0,)),
                np.empty((0,)),
            )
            continue
        a, b, c = zip(*rows)
        out[sp] = (np.asarray(a), np.asarray(b), np.asarray(c))
    return out


def score(pred, yd):
    ref = np.clip(np.rint(yd), 1, 5)
    hat = np.clip(np.rint(pred), 1, 5)
    acc = float(np.mean(hat == ref))
    mae = float(np.mean(np.abs(pred - ref)))
    return acc, mae


def fit_predict(Xtr, ytr, Xte, params=None, Xva=None, yva=None, merge_val=False):
    p = dict(LGBM)
    if params:
        p.update(params)
    if merge_val and Xva is not None and len(Xva):
        Xtr = np.vstack([Xtr, Xva])
        ytr = np.concatenate([ytr, yva])
    model = lgb.LGBMRegressor(**p)
    model.fit(Xtr, ytr)
    return model.predict(Xte)


def persistence_baseline(yd_train, n_test):
    last = float(yd_train[-1])
    return np.full(n_test, last)


def load_participant(path, feat_mode: str):
    meta = parse_meta(path.name)
    pid = meta["participant_id"]
    df = load_sheet2(path)
    names = feature_columns(df)
    X = df[names].to_numpy(float)
    yd = df["average_processed"].to_numpy(float)
    X, _ = replace_outliers_zscore(X)
    rng = np.random.default_rng(RNG_SEED + pid)
    yc = reverse_binning(yd, rng=rng)
    states = classify_states(yd)
    keep = fatigue_aware_screen(states, yd)

    if feat_mode == "corr7":
        Xn = minmax_scale(X)
        Xk, yck, ydk = Xn[keep], yc[keep], yd[keep]
        keys = select_key_features(Xk, yck, names)
        Xf = Xk[:, [names.index(k) for k in keys]]
    elif feat_mode == "corr7_per":
        Xn = minmax_scale(X)
        Xk, yck, ydk = Xn[keep], yc[keep], yd[keep]
        keys = select_key_features(Xk, yck, names, k=7)
        Xf = Xk[:, [names.index(k) for k in keys]]
    elif feat_mode == "geom7":
        G = geometric_features(X)
        Xf = minmax_scale(G)[keep]
        yck, ydk = yc[keep], yd[keep]
    elif feat_mode == "rel_corr7":
        R = relative_xy(X)
        Rn = minmax_scale(R)
        Xk, yck, ydk = Rn[keep], yc[keep], yd[keep]
        keys = select_key_features(Xk, yck, names)
        Xf = Xk[:, [names.index(k) for k in keys]]
    elif feat_mode == "rel_geom7":
        R = relative_xy(X)
        G = geometric_features(R)
        Xf = minmax_scale(G)[keep]
        yck, ydk = yc[keep], yd[keep]
    elif feat_mode == "pca7":
        Xn = minmax_scale(X)
        Xk, yck, ydk = Xn[keep], yc[keep], yd[keep]
        Xf = PCA(7, random_state=42).fit_transform(Xk)
    elif feat_mode == "eye14":
        # x,y of eye landmarks 37-48 (12) + mouth corners 49,55 -> pad to use 14 then take
        R = relative_xy(X)
        idx = list(range(36, 48)) + [48, 54]  # 0-based in x block
        cols = idx + [i + 68 for i in idx]
        Xf = minmax_scale(R[:, cols])[keep]
        yck, ydk = yc[keep], yd[keep]
    elif feat_mode == "all136":
        Xf = minmax_scale(X)[keep]
        yck, ydk = yc[keep], yd[keep]
    else:
        raise ValueError(feat_mode)

    return pid, Xf, yck, ydk


def run_config(name, feat_mode, target="cont", merge_val=False, use_delta=False, extra_params=None, add_time=False):
    rows = []
    for path in list_raw_files():
        pid, Xf, yc, yd = load_participant(path, feat_mode)
        if add_time:
            t = np.linspace(0, 1, len(Xf))[:, None]
            Xf = np.concatenate([Xf, t], axis=1)
        n = len(Xf)
        if n < TEST_TAIL + 40:
            continue
        tr, va, te = temporal_split(n)
        split = np.array(["train"] * n, dtype=object)
        split[va] = "val"
        split[te] = "test"
        packs = make_windows(Xf, yc, yd, split, use_delta=use_delta)
        Xtr, ytrc, ytrd = packs["train"]
        Xva, yvac, yvad = packs["val"]
        Xte, ytec, yted = packs["test"]
        if len(Xtr) < 20 or len(Xte) == 0:
            continue
        ytr = ytrd if target == "disc" else ytrc
        yva = yvad if target == "disc" else yvac
        if name.startswith("persist"):
            pred = persistence_baseline(ytrd, len(yted))
        else:
            pred = fit_predict(Xtr, ytr, Xte, extra_params, Xva, yva, merge_val=merge_val)
            # optional val bias correction
            if extra_params and extra_params.get("_bias_correct") and len(Xva):
                pv = fit_predict(Xtr, ytr, Xva, {k: v for k, v in (extra_params or {}).items() if not k.startswith("_")})
                bias = float(np.mean(yvad - pv))
                pred = pred + bias
        acc, mae = score(pred, yted)
        rows.append({"pid": pid, "acc": acc, "mae": mae})
    if not rows:
        return {"name": name, "mean_acc": None, "mean_mae": None, "n": 0}
    return {
        "name": name,
        "mean_acc": float(np.mean([r["acc"] for r in rows])),
        "mean_mae": float(np.mean([r["mae"] for r in rows])),
        "n": len(rows),
        "per": rows,
    }


def main():
    configs = [
        ("baseline_corr7_cont", dict(feat_mode="corr7")),
        ("corr7_disc", dict(feat_mode="corr7", target="disc")),
        ("corr7_merge_val", dict(feat_mode="corr7", merge_val=True)),
        ("corr7_disc_merge", dict(feat_mode="corr7", target="disc", merge_val=True)),
        ("corr7_delta", dict(feat_mode="corr7", use_delta=True, merge_val=True)),
        ("geom7_disc_merge", dict(feat_mode="geom7", target="disc", merge_val=True)),
        ("rel_geom7_disc_merge", dict(feat_mode="rel_geom7", target="disc", merge_val=True)),
        ("rel_corr7_disc_merge", dict(feat_mode="rel_corr7", target="disc", merge_val=True)),
        ("pca7_disc_merge", dict(feat_mode="pca7", target="disc", merge_val=True)),
        ("eye14_disc_merge", dict(feat_mode="eye14", target="disc", merge_val=True)),
        ("eye14_delta_disc_merge", dict(feat_mode="eye14", target="disc", merge_val=True, use_delta=True)),
        ("persist_last", dict(feat_mode="corr7")),  # handled by name
        ("corr7_more_trees", dict(feat_mode="corr7", target="disc", merge_val=True, extra_params={"n_estimators": 400, "learning_rate": 0.05})),
        ("corr7_time_disc_merge", dict(feat_mode="corr7", target="disc", merge_val=True, add_time=True)),
        ("all136_disc_merge", dict(feat_mode="all136", target="disc", merge_val=True)),
        ("rel_corr7_time_disc", dict(feat_mode="rel_corr7", target="disc", merge_val=True, add_time=True)),
    ]

    # fix persist config runner
    results = []
    for name, kw in configs:
        if name == "persist_last":
            # special path inside run via name check - patch run_config
            rows = []
            for path in list_raw_files():
                pid, Xf, yc, yd = load_participant(path, "corr7")
                n = len(Xf)
                tr, va, te = temporal_split(n)
                split = np.array(["train"] * n, dtype=object)
                split[va] = "val"
                split[te] = "test"
                packs = make_windows(Xf, yc, yd, split)
                _, _, ytrd = packs["train"]
                _, _, yted = packs["test"]
                # also try train+val last
                y_all = np.concatenate([packs["train"][2], packs["val"][2]])
                pred = persistence_baseline(y_all, len(yted))
                acc, mae = score(pred, yted)
                rows.append({"pid": pid, "acc": acc, "mae": mae})
            res = {
                "name": name,
                "mean_acc": float(np.mean([r["acc"] for r in rows])),
                "mean_mae": float(np.mean([r["mae"] for r in rows])),
                "n": len(rows),
                "per": rows,
            }
        else:
            res = run_config(name, **kw)
        results.append(res)
        print(f"{res['name']}: acc={res['mean_acc']} mae={res['mean_mae']}")

    results_sorted = sorted(
        [r for r in results if r["mean_acc"] is not None],
        key=lambda r: (-r["mean_acc"], r["mean_mae"]),
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"ranked": results_sorted, "all": results}, indent=2), encoding="utf-8")
    print("BEST:", results_sorted[0]["name"], results_sorted[0]["mean_acc"], results_sorted[0]["mean_mae"])
    print("->", OUT)


if __name__ == "__main__":
    main()
