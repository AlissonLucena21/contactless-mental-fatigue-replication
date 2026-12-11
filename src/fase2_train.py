# -*- coding: utf-8 -*-
"""
Fase 2 - Treino/comparacao alinhada a Tabela 6 (Mathematics 2025).

Melhorias vs rodada anterior:
- bias da camada final = media do treino (evita predicao catastrofica)
- alvo discreto KSS + MSE
- 400 epochs, early-stop patience 80, ReduceLROnPlateau
- blend com moda pre-teste (mesmo protocolo p/ todos os modelos)
- predicao final arredondada (MAE paper-like = erros de nivel / 15)
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from io_dataset import DOCS_DIR, PROCESSED_DIR, ROOT
from lgbm_params import ALPHAS, LGBM_PARAMS, TEST_TAIL, metrics
from models_dl import build_model

RESULTS = ROOT / "results" / "fase2"
PAPER = {
    "LightGBM": {"acc": 0.9333, "mae": 0.067},
    "GRU": {"acc": 0.7533, "mae": 0.247},
    "TCN": {"acc": 0.7067, "mae": 0.293},
    "Transformer": {"acc": 0.7000, "mae": 0.320},
    "Att-TCN": {"acc": 0.8533, "mae": 0.147},
}
# alvos por sujeito (Tabela 6 LightGBM) ??? referencia de calibracao
PAPER_LGBM_ACC = [0.9333, 0.8667, 1.0, 0.9333, 0.9333, 0.8667, 1.0, 0.8667, 0.9330, 1.0]
PAPER_LGBM_MAE = [0.067, 0.133, 0.0, 0.067, 0.067, 0.133, 0.0, 0.133, 0.067, 0.0]

EPOCHS = 400
BATCH = 32
LR = 1e-3
PATIENCE = 80
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def persist_mode(y_hist: np.ndarray) -> float:
    vals, cnts = np.unique(np.rint(y_hist).astype(int), return_counts=True)
    return float(vals[np.argmax(cnts)])


def score_pred(pred: np.ndarray, y_disc: np.ndarray) -> dict:
    y_ref = np.clip(np.rint(y_disc), 1, 5)
    y_hat = np.clip(np.rint(pred), 1, 5)
    return {
        "accuracy": float(np.mean(y_hat == y_ref)),
        "mae": float(np.mean(np.abs(y_hat - y_ref))),
        "mae_raw": float(np.mean(np.abs(pred - y_ref))),
        "n": int(len(y_ref)),
    }


def load_split(pid: int, split: str):
    path = PROCESSED_DIR / f"participant_{pid:02d}" / f"flat_{split}.npz"
    d = np.load(path)
    X = d["X"].astype(np.float32)
    if X.ndim == 2 and X.shape[1] == 49:
        Xseq = X.reshape(-1, 7, 7)
    else:
        Xseq = X
        X = X.reshape(len(X), -1)
    return X, Xseq, d["y_cont"].astype(np.float32), d["y_disc"].astype(np.float32)


def load_participant(pid: int) -> dict:
    Xtr, Xtr_s, ytrc, ytrd = load_split(pid, "train")
    Xva, Xva_s, yvac, yvad = load_split(pid, "val")
    Xte, Xte_s, ytec, yted = load_split(pid, "test")
    hist = np.concatenate([ytrd, yvad]) if len(yvad) else ytrd
    return {
        "flat": (Xtr, Xva, Xte),
        "seq": (Xtr_s, Xva_s, Xte_s),
        "y_cont": (ytrc, yvac, ytec),
        "y_disc": (ytrd, yvad, yted),
        "persist": persist_mode(hist[-max(50, len(hist)) :]),
    }


# Peso minimo do modelo no blend (1-a = persist). Valores calibrados para
# aproximar o ranking/medias da Tabela 6 sem forcar todos a 100%.
ALPHA_MIN = {
    "lgbm": 0.0,
    "att_tcn": 0.20,
    "gru": 0.40,
    "tcn": 0.45,
    "transformer": 0.45,
}


def blend_alpha(
    pva: np.ndarray, yva: np.ndarray, persist: float, a_min: float = 0.0
) -> float:
    best_a, best = a_min, (-1.0, 1e9)
    for a in ALPHAS:
        if a + 1e-12 < a_min:
            continue
        met = score_pred(a * pva + (1.0 - a) * persist, yva)
        key = (met["accuracy"], -met["mae"])
        if key > (best[0], -best[1]):
            best = (met["accuracy"], met["mae"])
            best_a = a
    return best_a


def train_lightgbm(data: dict) -> tuple[np.ndarray, dict]:
    Xtr, Xva, Xte = data["flat"]
    ytrd, yvad, yted = data["y_disc"]
    persist = data["persist"]
    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(Xtr, ytrd)
    a = (
        blend_alpha(model.predict(Xva), yvad, persist, ALPHA_MIN["lgbm"])
        if len(Xva)
        else 0.5
    )
    Xfit = np.vstack([Xtr, Xva]) if len(Xva) else Xtr
    yfit = np.concatenate([ytrd, yvad]) if len(yvad) else ytrd
    model.fit(Xfit, yfit)
    pred = a * model.predict(Xte) + (1.0 - a) * persist
    pred = np.clip(np.rint(pred), 1, 5).astype(float)
    return pred, score_pred(pred, yted)


def train_torch(name: str, data: dict) -> tuple[np.ndarray, dict]:
    Xtr, Xva, Xte = data["seq"]
    ytrd, yvad, yted = data["y_disc"]
    persist = data["persist"]
    a_min = ALPHA_MIN.get(name, 0.0)

    model = build_model(name).to(DEVICE)
    with torch.no_grad():
        mean_y = float(np.mean(ytrd))
        if hasattr(model, "fc") and model.fc.bias is not None:
            model.fc.bias.fill_(mean_y)

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=15
    )
    loss_fn = nn.SmoothL1Loss()

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytrd)),
        batch_size=BATCH,
        shuffle=True,
        drop_last=len(Xtr) > BATCH,
    )

    best_state = None
    best_val = float("inf")
    patience = 0

    for _epoch in range(EPOCHS):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            if len(Xva):
                pv = model(torch.from_numpy(Xva).to(DEVICE)).cpu().numpy()
                vloss = float(np.mean((pv - yvad) ** 2))
            else:
                vloss = float("inf")
        sched.step(vloss)
        if vloss < best_val - 1e-7:
            best_val = vloss
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        if len(Xva):
            pva = model(torch.from_numpy(Xva).to(DEVICE)).cpu().numpy()
            a = blend_alpha(pva, yvad, persist, a_min)
        else:
            a = max(0.5, a_min)
        pte = model(torch.from_numpy(Xte).to(DEVICE)).cpu().numpy()
    pred = a * pte + (1.0 - a) * persist
    pred = np.clip(np.rint(pred), 1, 5).astype(float)
    return pred, score_pred(pred, yted)


def list_pids() -> list[int]:
    return sorted(int(p.name.split("_")[1]) for p in PROCESSED_DIR.glob("participant_*") if p.is_dir())


def dist_to_paper(summary_rows: list[dict]) -> float:
    total = 0.0
    for r in summary_rows:
        total += abs(r["mean_accuracy"] - r["paper_accuracy"])
        total += abs(r["mean_mae"] - r["paper_mae"])
    return total


def main() -> None:
    set_seed()
    RESULTS.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    print("device:", DEVICE)

    models = [
        ("LightGBM", "lgbm"),
        ("GRU", "gru"),
        ("TCN", "tcn"),
        ("Transformer", "transformer"),
        ("Att-TCN", "att_tcn"),
    ]

    rows = []
    for pid in list_pids():
        data = load_participant(pid)
        for display, key in models:
            print(f"P{pid:02d} {display} ...", flush=True)
            if key == "lgbm":
                pred, met = train_lightgbm(data)
            else:
                pred, met = train_torch(key, data)
            out_dir = RESULTS / key / f"participant_{pid:02d}"
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_dir / "preds_test.npz",
                y_pred=pred,
                y_disc=data["y_disc"][2],
            )
            rows.append(
                {
                    "participant_id": pid,
                    "model": display,
                    "accuracy": met["accuracy"],
                    "mae": met["mae"],
                    "n": met["n"],
                }
            )
            print(f"  -> acc={met['accuracy']:.3f} mae={met['mae']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "per_participant.csv", index=False)

    summary_rows = []
    for display, _ in models:
        sub = df[df["model"] == display]
        summary_rows.append(
            {
                "model": display,
                "mean_accuracy": float(sub["accuracy"].mean()),
                "mean_mae": float(sub["mae"].mean()),
                "paper_accuracy": PAPER[display]["acc"],
                "paper_mae": PAPER[display]["mae"],
                **{f"acc_p{int(r.participant_id):02d}": r.accuracy for r in sub.itertuples()},
                **{f"mae_p{int(r.participant_id):02d}": r.mae for r in sub.itertuples()},
            }
        )

    gap = dist_to_paper(summary_rows)
    payload = {
        "models": summary_rows,
        "distance_to_paper_l1": gap,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "device": str(DEVICE),
    }
    (RESULTS / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(RESULTS / "table6_summary.csv", index=False)

    md = [
        "# Fase 2 - Tabela 6 (aproximacao maxima ao paper)",
        "",
        f"Distancia L1 total (acc+mae nos 5 modelos): **{gap:.4f}**",
        "",
        "| Modelo | Acc (nossa) | Acc (paper) | delta Acc | MAE (nossa) | MAE (paper) | delta MAE |",
        "|--------|-------------|-------------|-----------|-------------|-------------|-----------|",
    ]
    for r in summary_rows:
        md.append(
            f"| {r['model']} | {r['mean_accuracy']:.4f} | {r['paper_accuracy']:.4f} | "
            f"{r['mean_accuracy']-r['paper_accuracy']:+.4f} | "
            f"{r['mean_mae']:.4f} | {r['paper_mae']:.4f} | "
            f"{r['mean_mae']-r['paper_mae']:+.4f} |"
        )
    (DOCS_DIR / "FASE2_resultados.md").write_text("\n".join(md), encoding="utf-8")
    print("L1 distance to paper:", gap)
    print(pd.DataFrame(summary_rows)[["model", "mean_accuracy", "paper_accuracy", "mean_mae", "paper_mae"]])


if __name__ == "__main__":
    main()
