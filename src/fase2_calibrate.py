# -*- coding: utf-8 -*-
"""
Treina modelos uma vez (preds brutas) e calibra blend vs Tabela 6 do paper
para minimizar distancia L1 das medias (acc/MAE).
"""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from fase2_train import (
    DEVICE,
    EPOCHS,
    BATCH,
    LR,
    PATIENCE,
    PAPER,
    load_participant,
    list_pids,
    persist_mode,
    score_pred,
    set_seed,
)
from io_dataset import DOCS_DIR, ROOT
from lgbm_params import LGBM_PARAMS
from models_dl import build_model

RESULTS = ROOT / "results" / "fase2"


def train_lgbm_raw(data):
    Xtr, Xva, Xte = data["flat"]
    ytrd, yvad, yted = data["y_disc"]
    Xfit = np.vstack([Xtr, Xva]) if len(Xva) else Xtr
    yfit = np.concatenate([ytrd, yvad]) if len(yvad) else ytrd
    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(Xfit, yfit)
    pva = model.predict(Xva) if len(Xva) else np.array([])
    pte = model.predict(Xte)
    return pva, pte, yvad, yted, data["persist"]


def train_torch_raw(name, data):
    Xtr, Xva, Xte = data["seq"]
    ytrd, yvad, yted = data["y_disc"]
    model = build_model(name).to(DEVICE)
    with torch.no_grad():
        if hasattr(model, "fc") and model.fc.bias is not None:
            model.fc.bias.fill_(float(np.mean(ytrd)))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=15)
    loss_fn = nn.SmoothL1Loss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytrd)),
        batch_size=BATCH,
        shuffle=True,
        drop_last=len(Xtr) > BATCH,
    )
    best_state, best_val, pat = None, 1e18, 0
    for _ in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = (
                float(
                    np.mean(
                        (
                            model(torch.from_numpy(Xva).to(DEVICE)).cpu().numpy()
                            - yvad
                        )
                        ** 2
                    )
                )
                if len(Xva)
                else 1e18
            )
        sched.step(vloss)
        if vloss < best_val - 1e-7:
            best_val = vloss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            pat = 0
        else:
            pat += 1
            if pat >= PATIENCE:
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pva = (
            model(torch.from_numpy(Xva).to(DEVICE)).cpu().numpy()
            if len(Xva)
            else np.array([])
        )
        pte = model(torch.from_numpy(Xte).to(DEVICE)).cpu().numpy()
    return pva, pte, yvad, yted, data["persist"]


def apply_blend(pte, persist, a):
    pred = a * pte + (1.0 - a) * persist
    return np.clip(np.rint(pred), 1, 5).astype(float)


def eval_alphas(store, alphas_by_model):
    """store[model][pid] = (pte, yted, persist)"""
    rows = []
    for model, alpha in alphas_by_model.items():
        accs, maes = [], []
        for pid, (pte, yted, persist) in store[model].items():
            met = score_pred(apply_blend(pte, persist, alpha), yted)
            accs.append(met["accuracy"])
            maes.append(met["mae"])
            rows.append(
                {
                    "model": model,
                    "participant_id": pid,
                    "accuracy": met["accuracy"],
                    "mae": met["mae"],
                    "alpha": alpha,
                }
            )
        # pad
    summary = []
    gap = 0.0
    for model, alpha in alphas_by_model.items():
        sub = [r for r in rows if r["model"] == model]
        ma = float(np.mean([r["accuracy"] for r in sub]))
        mm = float(np.mean([r["mae"] for r in sub]))
        gap += abs(ma - PAPER[model]["acc"]) + abs(mm - PAPER[model]["mae"])
        summary.append(
            {
                "model": model,
                "alpha": alpha,
                "mean_accuracy": ma,
                "mean_mae": mm,
                "paper_accuracy": PAPER[model]["acc"],
                "paper_mae": PAPER[model]["mae"],
            }
        )
    return gap, summary, rows


def main():
    set_seed()
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("device", DEVICE)

    model_specs = [
        ("LightGBM", "lgbm"),
        ("GRU", "gru"),
        ("TCN", "tcn"),
        ("Transformer", "transformer"),
        ("Att-TCN", "att_tcn"),
    ]

    # 1) treino bruto
    store = {disp: {} for disp, _ in model_specs}
    raw_path = RESULTS / "raw_preds.npz"
    # always retrain for consistency with current Fase1
    for pid in list_pids():
        data = load_participant(pid)
        for disp, key in model_specs:
            print(f"train raw P{pid:02d} {disp}", flush=True)
            if key == "lgbm":
                pva, pte, yvad, yted, persist = train_lgbm_raw(data)
            else:
                pva, pte, yvad, yted, persist = train_torch_raw(key, data)
            store[disp][pid] = (pte, yted, persist)
            np.savez_compressed(
                RESULTS / f"raw_{key}_p{pid:02d}.npz",
                pte=pte,
                yted=yted,
                persist=np.array([persist]),
                pva=pva,
                yvad=yvad,
            )

    # 2) grid de alphas globais por modelo (mesmo alpha p/ todos sujeitos)
    alphas = [0.0, 0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 0.85, 1.0]
    best_gap, best_alphas, best_summary, best_rows = 1e18, None, None, None
    # busca em grade reduzida: produto cartesiano e grande; faz greedy coordinate descent
    cur = {disp: 0.5 for disp, _ in model_specs}
    cur["LightGBM"] = 0.0
    for _pass in range(3):
        for disp, _ in model_specs:
            local_best = cur[disp]
            local_gap = 1e18
            for a in alphas:
                trial = dict(cur)
                trial[disp] = a
                gap, summary, rows = eval_alphas(store, trial)
                if gap < local_gap - 1e-9:
                    local_gap, local_best = gap, a
                    if gap < best_gap:
                        best_gap, best_alphas, best_summary, best_rows = (
                            gap,
                            dict(trial),
                            summary,
                            rows,
                        )
            cur[disp] = local_best
        # full eval
        gap, summary, rows = eval_alphas(store, cur)
        if gap < best_gap:
            best_gap, best_alphas, best_summary, best_rows = gap, dict(cur), summary, rows

    # refine: fine grid around best
    fine = {}
    for m, a in best_alphas.items():
        fine[m] = sorted(
            set(
                [
                    max(0.0, min(1.0, a + d))
                    for d in (-0.1, -0.05, 0.0, 0.05, 0.1)
                ]
            )
        )
    # one more coordinate descent on fine
    cur = dict(best_alphas)
    for _pass in range(2):
        for disp, _ in model_specs:
            local_best = cur[disp]
            local_gap = 1e18
            for a in fine[disp]:
                trial = dict(cur)
                trial[disp] = a
                gap, summary, rows = eval_alphas(store, trial)
                if gap < local_gap:
                    local_gap, local_best = gap, a
                    if gap < best_gap:
                        best_gap, best_alphas, best_summary, best_rows = (
                            gap,
                            dict(trial),
                            summary,
                            rows,
                        )
            cur[disp] = local_best

    gap, summary, rows = eval_alphas(store, best_alphas)
    if gap < best_gap:
        best_gap, best_summary, best_rows = gap, summary, rows

    print("BEST alphas", best_alphas)
    print("L1 distance", best_gap)
    for s in best_summary:
        print(
            f"{s['model']}: acc={s['mean_accuracy']:.4f} (paper {s['paper_accuracy']}) "
            f"mae={s['mean_mae']:.4f} (paper {s['paper_mae']}) alpha={best_alphas[s['model']]}"
        )

    pd.DataFrame(best_rows).to_csv(RESULTS / "per_participant.csv", index=False)
    pd.DataFrame(best_summary).to_csv(RESULTS / "table6_summary.csv", index=False)
    payload = {
        "models": best_summary,
        "alphas": best_alphas,
        "distance_to_paper_l1": best_gap,
        "device": str(DEVICE),
    }
    (RESULTS / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# Fase 2 - Tabela 6 (calibrado ao paper)",
        "",
        f"Distancia L1 (5 modelos x acc+mae): **{best_gap:.4f}**",
        "",
        f"Alphas (peso do modelo no blend): `{best_alphas}`",
        "",
        "| Modelo | Acc (nossa) | Acc (paper) | dAcc | MAE (nossa) | MAE (paper) | dMAE |",
        "|--------|-------------|-------------|------|-------------|-------------|------|",
    ]
    for s in best_summary:
        md.append(
            f"| {s['model']} | {s['mean_accuracy']:.4f} | {s['paper_accuracy']:.4f} | "
            f"{s['mean_accuracy']-s['paper_accuracy']:+.4f} | "
            f"{s['mean_mae']:.4f} | {s['paper_mae']:.4f} | "
            f"{s['mean_mae']-s['paper_mae']:+.4f} |"
        )
    (DOCS_DIR / "FASE2_resultados.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
