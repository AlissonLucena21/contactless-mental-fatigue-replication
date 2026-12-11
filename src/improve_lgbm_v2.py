# -*- coding: utf-8 -*-
"""LightGBM v2: coords relativas + olhos + tempo + blend com persistencia."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from improve_lgbm_ablation import (
    LGBM,
    eye_mouth_coords,
    geometric_features,
    load_participant,
    make_windows,
    relative_xy,
    score,
    temporal_split,
)
from io_dataset import feature_columns, list_raw_files, load_sheet2, parse_meta
from preprocess import (
    RNG_SEED,
    TEST_TAIL,
    WINDOW,
    classify_states,
    fatigue_aware_screen,
    minmax_scale,
    replace_outliers_zscore,
    reverse_binning,
    select_key_features,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
PROCESSED = ROOT / "data" / "processed"


def build_Xy(path, mode: str):
    meta = parse_meta(path.name)
    pid = meta["participant_id"]
    df = load_sheet2(path)
    names = feature_columns(df)
    X = df[names].to_numpy(float)
    yd = df["average_processed"].to_numpy(float)
    X, _ = replace_outliers_zscore(X)
    R = relative_xy(X)
    rng = np.random.default_rng(RNG_SEED + pid)
    yc = reverse_binning(yd, rng=rng)
    keep = fatigue_aware_screen(classify_states(yd), yd)

    if mode == "eye14":
        idx = list(range(36, 48)) + [48, 54]
        cols = idx + [i + 68 for i in idx]
        Xf = minmax_scale(R[:, cols])[keep]
    elif mode == "rel_corr7":
        Rn = minmax_scale(R)
        Xk = Rn[keep]
        yck = yc[keep]
        keys = select_key_features(Xk, yck, names)
        Xf = Xk[:, [names.index(k) for k in keys]]
    elif mode == "rel_geom7":
        Xf = minmax_scale(geometric_features(R))[keep]
    elif mode == "eye14_geom":
        idx = list(range(36, 48)) + [48, 54]
        cols = idx + [i + 68 for i in idx]
        E = minmax_scale(R[:, cols])
        G = minmax_scale(geometric_features(R))
        Xf = np.concatenate([E, G], axis=1)[keep]
    else:
        raise ValueError(mode)

    yck, ydk = yc[keep], yd[keep]
    # session progress in [0,1] on kept series
    t = np.linspace(0, 1, len(Xf))[:, None]
    Xf = np.concatenate([Xf, t], axis=1)
    return pid, Xf, yck, ydk


def pack_one(path, mode):
    pid, Xf, yc, yd = build_Xy(path, mode)
    n = len(Xf)
    tr, va, te = temporal_split(n)
    split = np.array(["train"] * n, dtype=object)
    split[va] = "val"
    split[te] = "test"
    packs = make_windows(Xf, yc, yd, split, use_delta=False)
    return pid, packs


def blend_alpha_on_val(Xtr, ytr, Xva, yva, Xte, last_label, alphas=None):
    alphas = alphas or [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0]
    Xfit = np.vstack([Xtr, Xva]) if len(Xva) else Xtr
    yfit = np.concatenate([ytr, yva]) if len(Xva) else ytr
    # choose alpha on val only (model trained on train)
    model = lgb.LGBMRegressor(**LGBM)
    model.fit(Xtr, ytr)
    if len(Xva):
        pva = model.predict(Xva)
        best_a, best_score = 1.0, -1.0
        for a in alphas:
            blend = a * pva + (1 - a) * last_label
            acc, _ = score(blend, yva)
            # prefer higher acc, then lower mae
            if acc > best_score:
                best_score, best_a = acc, a
    else:
        best_a = 0.5
    # refit on train+val for final
    model.fit(Xfit, yfit)
    pte = model.predict(Xte)
    return best_a * pte + (1 - best_a) * last_label, best_a


def residual_to_persist(Xtr, ytr, Xva, yva, Xte, last_label):
    """Aprende y - last_label; soma de volta."""
    Xfit = np.vstack([Xtr, Xva]) if len(Xva) else Xtr
    yfit = np.concatenate([ytr, yva]) if len(Xva) else ytr
    model = lgb.LGBMRegressor(**LGBM)
    model.fit(Xfit, yfit - last_label)
    return model.predict(Xte) + last_label


def run():
    modes = ["eye14", "rel_corr7", "rel_geom7", "eye14_geom"]
    strategies = ["merge", "blend", "residual", "blend_residual"]
    summary = []

    for mode in modes:
        for strat in strategies:
            rows = []
            alphas = []
            for path in list_raw_files():
                pid, packs = pack_one(path, mode)
                Xtr, ytrc, ytrd = packs["train"]
                Xva, yvac, yvad = packs["val"]
                Xte, _, yted = packs["test"]
                if len(Xtr) < 20 or len(Xte) == 0:
                    continue
                last = float(np.concatenate([ytrd, yvad])[-1]) if len(yvad) else float(ytrd[-1])
                ytr, yva = ytrd, yvad  # discrete target

                if strat == "merge":
                    Xfit = np.vstack([Xtr, Xva]) if len(Xva) else Xtr
                    yfit = np.concatenate([ytr, yva]) if len(Xva) else ytr
                    pred = lgb.LGBMRegressor(**LGBM).fit(Xfit, yfit).predict(Xte)
                    a = None
                elif strat == "blend":
                    pred, a = blend_alpha_on_val(Xtr, ytr, Xva, yva, Xte, last)
                    alphas.append(a)
                elif strat == "residual":
                    pred = residual_to_persist(Xtr, ytr, Xva, yva, Xte, last)
                    a = None
                else:  # blend_residual
                    pred_r = residual_to_persist(Xtr, ytr, Xva, yva, Xte, last)
                    # blend residual-pred with persistence
                    if len(Xva):
                        # pick alpha using a second model on val
                        model = lgb.LGBMRegressor(**LGBM)
                        model.fit(Xtr, ytr - last)
                        pva = model.predict(Xva) + last
                        best_a, best_acc = 0.5, -1
                        for a_try in (0.0, 0.25, 0.5, 0.75, 1.0):
                            acc, _ = score(a_try * pva + (1 - a_try) * last, yva)
                            if acc > best_acc:
                                best_acc, best_a = acc, a_try
                        a = best_a
                    else:
                        a = 0.5
                    pred = a * pred_r + (1 - a) * last
                    alphas.append(a)

                acc, mae = score(pred, yted)
                rows.append({"pid": pid, "acc": acc, "mae": mae})

            mean_acc = float(np.mean([r["acc"] for r in rows]))
            mean_mae = float(np.mean([r["mae"] for r in rows]))
            entry = {
                "mode": mode,
                "strat": strat,
                "mean_acc": mean_acc,
                "mean_mae": mean_mae,
                "mean_alpha": float(np.mean(alphas)) if alphas else None,
                "per": rows,
            }
            summary.append(entry)
            print(f"{mode}/{strat}: acc={mean_acc:.4f} mae={mean_mae:.4f} alpha={entry['mean_alpha']}")

    ranked = sorted(summary, key=lambda e: (-e["mean_acc"], e["mean_mae"]))
    out = RESULTS / "lgbm_ablation_v2.json"
    out.write_text(json.dumps({"ranked": ranked}, indent=2), encoding="utf-8")
    print("BEST", ranked[0]["mode"], ranked[0]["strat"], ranked[0]["mean_acc"], ranked[0]["mean_mae"])
    return ranked[0]


if __name__ == "__main__":
    run()
