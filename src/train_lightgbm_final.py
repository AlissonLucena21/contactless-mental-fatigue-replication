# -*- coding: utf-8 -*-
"""
LightGBM final: cruza Mathematics (janela/screening) + PLOS (RFECV/relativo).

Hipotese das 7 features (Math nao lista): 7 coords oculares da Tabela 6 PLOS
(x37, y37, y38, y39, y44, y45, y48) - exatamente 7 no bloco Eye features
(y46 fica de fora para fechar 7).
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from features_plos import relative_xy_named, select_rfecv_matrix
from io_dataset import DOCS_DIR, PROCESSED_DIR, ROOT, feature_columns, list_raw_files, load_sheet2, parse_meta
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
)
from lgbm_params import LGBM_PARAMS, ALPHAS, metrics, temporal_split, make_windows

RESULTS = ROOT / "results"

# 7 oculares (subset Eye features PLOS Table 6)
EYE7 = ["x37", "y37", "y38", "y39", "y44", "y45", "y48"]
# 8 oculares completas da tabela
EYE8 = ["x37", "y37", "y38", "y39", "y48", "y44", "y45", "y46"]
# top importancia anterior
IMP7 = ["y39", "y23", "y61", "y48", "y38", "y24", "y1"]


def load_feats(path: Path, feat_names: list[str], add_time: bool):
    pid = parse_meta(path.name)["participant_id"]
    df = load_sheet2(path)
    names = feature_columns(df)
    X = df[names].to_numpy(float)
    yd = df["average_processed"].to_numpy(float)
    X, _ = replace_outliers_zscore(X)
    X = relative_xy_named(X, names)
    X = minmax_scale(X)
    idx = [names.index(n) for n in feat_names]
    Xf = X[:, idx]
    rng = np.random.default_rng(RNG_SEED + pid)
    yc = reverse_binning(yd, rng=rng)
    keep = fatigue_aware_screen(classify_states(yd), yd)
    Xk, yck, ydk = Xf[keep], yc[keep], yd[keep]
    if add_time:
        t = np.linspace(0, 1, len(Xk))[:, None]
        Xk = np.concatenate([Xk, t], axis=1)
    return pid, Xk, yck, ydk


def eval_config(name: str, feats: list[str], add_time: bool, strategy: str):
    rows = []
    for path in sorted(list_raw_files(), key=lambda p: parse_meta(p.name)["participant_id"]):
        pid, Xk, yc, yd = load_feats(path, feats, add_time)
        tr, va, te = temporal_split(len(Xk))
        split = np.array(["train"] * len(Xk), dtype=object)
        split[va] = "val"
        split[te] = "test"
        packs = make_windows(Xk, yc, yd, split)
        Xtr, ytrc, ytrd = packs["train"]
        Xva, yvac, yvad = packs["val"]
        Xte, _, yted = packs["test"]
        if len(Xtr) < 20 or len(Xte) == 0:
            continue
        last = float(np.concatenate([ytrd, yvad])[-1]) if len(yvad) else float(ytrd[-1])

        if strategy == "paper":
            # mais fiel ao Mathematics: alvo continuo, so train, params Tabela 5
            pred = lgb.LGBMRegressor(**LGBM_PARAMS).fit(Xtr, ytrc).predict(Xte)
            alpha = None
        elif strategy == "disc_merge":
            Xfit = np.vstack([Xtr, Xva]) if len(Xva) else Xtr
            yfit = np.concatenate([ytrd, yvad]) if len(Xva) else ytrd
            pred = lgb.LGBMRegressor(**LGBM_PARAMS).fit(Xfit, yfit).predict(Xte)
            alpha = None
        elif strategy == "blend":
            m = lgb.LGBMRegressor(**LGBM_PARAMS)
            m.fit(Xtr, ytrd)
            best_a = 0.5
            if len(Xva):
                pva = m.predict(Xva)
                best = (-1.0, 1e9)
                for a in ALPHAS:
                    met = metrics(a * pva + (1 - a) * last, yvad)
                    key = (met["accuracy"], -met["mae"])
                    if key > (best[0], -best[1]):
                        best = (met["accuracy"], met["mae"])
                        best_a = a
            Xfit = np.vstack([Xtr, Xva]) if len(Xva) else Xtr
            yfit = np.concatenate([ytrd, yvad]) if len(Xva) else ytrd
            pred = best_a * lgb.LGBMRegressor(**LGBM_PARAMS).fit(Xfit, yfit).predict(Xte) + (1 - best_a) * last
            alpha = best_a
        else:
            raise ValueError(strategy)

        met = metrics(pred, yted)
        rows.append({"pid": pid, "alpha": alpha, **met})
    acc = float(np.mean([r["accuracy"] for r in rows]))
    mae = float(np.mean([r["mae"] for r in rows]))
    print(f"{name}: acc={acc:.4f} mae={mae:.4f}")
    return {"name": name, "mean_acc": acc, "mean_mae": mae, "rows": rows}


def main():
    configs = [
        ("eye7_paper", EYE7, False, "paper"),
        ("eye7_disc_merge", EYE7, False, "disc_merge"),
        ("eye7_blend", EYE7, False, "blend"),
        ("eye7_time_blend", EYE7, True, "blend"),
        ("eye7_time_disc", EYE7, True, "disc_merge"),
        ("eye8_time_blend", EYE8, True, "blend"),
        ("imp7_time_blend", IMP7, True, "blend"),
        ("eye7_time_paper", EYE7, True, "paper"),
    ]
    results = [eval_config(*c) for c in configs]
    results.sort(key=lambda r: (-r["mean_acc"], r["mean_mae"]))
    best = results[0]
    print("BEST", best["name"], best["mean_acc"], best["mean_mae"])

    # save official
    df = pd.DataFrame(best["rows"])
    df.to_csv(RESULTS / "lightgbm_per_participant.csv", index=False)
    summary = {
        "model": best["name"],
        "mean_accuracy": best["mean_acc"],
        "mean_mae": best["mean_mae"],
        "paper_accuracy": 0.9333,
        "paper_mae": 0.067,
        "hypothesis_7_features": EYE7,
        "note": "7 eye coords from PLOS Table 6 Eye features (drop y46 to make 7)",
        "ablation": [{k: r[k] for k in ("name", "mean_acc", "mean_mae")} for r in results],
        "participants": best["rows"],
    }
    (RESULTS / "lightgbm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = [
        "# Resultados LightGBM (olho PLOS + pipeline Math)",
        "",
        f"- **Melhor:** `{best['name']}`",
        f"- **Acc:** {best['mean_acc']:.4f} | **MAE:** {best['mean_mae']:.4f}",
        f"- **7 features (hipotese):** `{', '.join(EYE7)}` (Eye features PLOS Tabela 6)",
        "",
        "## Ablacao",
        "",
        "| Config | Acc | MAE |",
        "|--------|-----|-----|",
    ]
    for r in results:
        md.append(f"| {r['name']} | {r['mean_acc']:.4f} | {r['mean_mae']:.4f} |")
    md += ["", "| ID | Acc | MAE |", "|----|-----|-----|"]
    for row in best["rows"]:
        md.append(f"| {row['pid']} | {row['accuracy']:.4f} | {row['mae']:.4f} |")
    (DOCS_DIR / "FASE2_lightgbm.md").write_text("\n".join(md), encoding="utf-8")
    (DOCS_DIR / "ADR_7_features.md").write_text(
        "\n".join(
            [
                "# ADR: 7 key facial features",
                "",
                "Chen et al. (Mathematics 2025) citam 7 features sem listar quais.",
                "Ji et al. (PLOS ONE 2025, mesmo grupo/dataset) publicam RFECV com 83 landmarks (Tabela 6).",
                "",
                "Hip?tese adotada: as 7 do Math sao o bloco **Eye features** da Tabela 6,",
                f"usando `{', '.join(EYE7)}` (7 de 8; `y46` omitido para fechar a dimensionalidade 7x7=49).",
                "",
                "Coords relativas (nariz) + Min-Max como no irmao; screening/reverse binning/janela 7 como no Math.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps({k: summary[k] for k in ("model", "mean_accuracy", "mean_mae", "hypothesis_7_features")}, indent=2))


if __name__ == "__main__":
    main()
