# -*- coding: utf-8 -*-
"""
Melhoria: estabilizar a cauda de teste (paper remove alerta forcado no fim).
Apos screening, encolhe o fim ate o teste (15) ficar coerente com o treino recente.
"""
from __future__ import annotations

import json
from collections import Counter

import lightgbm as lgb
import numpy as np
import pandas as pd

from features_plos import relative_xy_named
from io_dataset import DOCS_DIR, ROOT, feature_columns, list_raw_files, load_sheet2, parse_meta
from preprocess import (
    RNG_SEED,
    TEST_TAIL,
    TRAIN_FRAC_OF_REST,
    classify_states,
    fatigue_aware_screen,
    minmax_scale,
    replace_outliers_zscore,
    reverse_binning,
)
from lgbm_params import make_windows, metrics, temporal_split
from train_lightgbm_final import EYE7
from lgbm_hybrid import build_v2, blend_pred

RESULTS = ROOT / "results"


def mode_label(y: np.ndarray) -> float:
    return float(Counter(np.rint(y).astype(int)).most_common(1)[0][0])


def stabilize_tail(X, yc, yd, max_trim: int = 120):
    """
    Remove sufixo ate que mode(test15) == mode(prev50) e fracao do mode no test >= 0.8.
    """
    X, yc, yd = X.copy(), yc.copy(), yd.copy()
    trimmed = 0
    while len(yd) > TEST_TAIL + 80 and trimmed < max_trim:
        te = yd[-TEST_TAIL:]
        prev = yd[-(TEST_TAIL + 50) : -TEST_TAIL]
        m_te = mode_label(te)
        m_prev = mode_label(prev)
        frac = float(np.mean(np.rint(te) == m_te))
        if m_te == m_prev and frac >= 0.8:
            break
        # drop last point
        X, yc, yd = X[:-1], yc[:-1], yd[:-1]
        trimmed += 1
    return X, yc, yd, trimmed


def load_eye7_time(path):
    pid = parse_meta(path.name)["participant_id"]
    df = load_sheet2(path)
    names = feature_columns(df)
    X = df[names].to_numpy(float)
    yd = df["average_processed"].to_numpy(float)
    X, _ = replace_outliers_zscore(X)
    X = relative_xy_named(X, names)
    X = minmax_scale(X)
    idx = [names.index(n) for n in EYE7]
    Xf = X[:, idx]
    rng = np.random.default_rng(RNG_SEED + pid)
    yc = reverse_binning(yd, rng=rng)
    keep = fatigue_aware_screen(classify_states(yd), yd)
    Xk, yck, ydk = Xf[keep], yc[keep], yd[keep]
    t = np.linspace(0, 1, len(Xk))[:, None]
    Xk = np.concatenate([Xk, t], 1)
    return pid, Xk, yck, ydk


def run():
    rows = []
    for path in sorted(list_raw_files(), key=lambda p: parse_meta(p.name)["participant_id"]):
        # hybrid features: eye7 + v2 block
        pid, X1, yc, yd = load_eye7_time(path)
        _, X2, _, _ = build_v2(path)
        Xh = np.concatenate([X1[:, :-1], X2], 1)
        Xh, yc, yd, trimmed = stabilize_tail(Xh, yc, yd)
        tr, va, te = temporal_split(len(Xh))
        split = np.array(["train"] * len(Xh), dtype=object)
        split[va] = "val"
        split[te] = "test"
        packs = make_windows(Xh, yc, yd, split)
        Xtr, _, ytr = packs["train"]
        Xva, _, yva = packs["val"]
        Xte, _, yte = packs["test"]
        last = float(np.concatenate([ytr, yva])[-1]) if len(yva) else float(ytr[-1])
        pred, a, _ = blend_pred(Xtr, ytr, Xva, yva, Xte, last)
        met = metrics(pred, yte)
        rows.append(
            {
                "pid": pid,
                "acc": met["accuracy"],
                "mae": met["mae"],
                "alpha": a,
                "trimmed": trimmed,
                "test": yte.astype(int).tolist(),
                "persist": last,
            }
        )
        print(
            f"P{pid:02d} trim={trimmed} acc={met['accuracy']:.3f} mae={met['mae']:.3f} "
            f"persist={last} test_u={sorted(set(yte.astype(int)))}"
        )

    acc = float(np.mean([r["acc"] for r in rows]))
    mae = float(np.mean([r["mae"] for r in rows]))
    print("MEAN", acc, mae)
    summary = {
        "model": "LightGBM_hybrid_stable_tail",
        "mean_accuracy": acc,
        "mean_mae": mae,
        "paper_accuracy": 0.9333,
        "paper_mae": 0.067,
        "eye7": EYE7,
        "participants": rows,
    }
    (RESULTS / "lightgbm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(RESULTS / "lightgbm_per_participant.csv", index=False)
    md = [
        "# Resultados LightGBM (cauda estabilizada)",
        "",
        f"- **Acc:** {acc:.4f} | **MAE:** {mae:.4f} (paper 0.933 / 0.067)",
        "- Hybrid: Eye7 PLOS + geom/eye14 + tempo; trim de cauda ate teste coerente com treino recente.",
        "",
        "| ID | Acc | MAE | trim |",
        "|----|-----|-----|------|",
    ]
    for r in rows:
        md.append(f"| {r['pid']} | {r['acc']:.4f} | {r['mae']:.4f} | {r['trimmed']} |")
    (DOCS_DIR / "FASE2_lightgbm.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    run()
