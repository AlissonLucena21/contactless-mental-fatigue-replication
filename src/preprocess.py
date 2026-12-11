# -*- coding: utf-8 -*-
"""
Fase 1 - preprocessamento Chen et al. Mathematics 2025 (nc628).

Pipeline por participante:
1) Outliers Z>|3| -> NaN -> media dos vizinhos validos
2) Min-Max [0,1] por feature (dentro do participante)
3) Reverse binning: label += U(-0.3, 0.3)
4) Screening fatigue-aware (janela 7 / regra 6s, Tabelas 3-4)
5) Selecao das 7 features (ADR: top-|corr| com label continuo; paper nao especifica)
6) Split temporal: test = ultimos 15; resto 70/30 train/val
7) Janelas (7, 7) -> alvo = estado no passo t+7 (8o estado)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from io_dataset import (
    DOCS_DIR,
    PROCESSED_DIR,
    feature_columns,
    list_raw_files,
    load_sheet2,
    parse_meta,
)

RNG_SEED = 42
EPS_BINNING = 0.3
Z_THRESH = 3.0
WINDOW = 7
TEST_TAIL = 15
TRAIN_FRAC_OF_REST = 0.70
N_KEY_FEATURES = 7
FATIGUE_THRESH = 3.0


@dataclass
class ParticipantStats:
    file: str
    participant_id: int
    sex: str
    n_raw: int
    n_outlier_cells: int
    n_after_screen: int
    n_train: int
    n_val: int
    n_test: int
    n_windows_train: int
    n_windows_val: int
    n_windows_test: int
    state_counts: dict
    key_features: list[str]


def replace_outliers_zscore(X: np.ndarray, z_thresh: float = Z_THRESH) -> tuple[np.ndarray, int]:
    """Por coluna: |Z|>thresh vira NaN; NaN -> media dos vizinhos nao-NaN na serie."""
    out = X.astype(float).copy()
    n_out = 0
    n_rows, n_cols = out.shape
    for j in range(n_cols):
        col = out[:, j]
        mu = np.nanmean(col)
        sd = np.nanstd(col)
        if not np.isfinite(sd) or sd == 0:
            continue
        z = (col - mu) / sd
        mask = np.abs(z) > z_thresh
        n_out += int(mask.sum())
        col = col.copy()
        col[mask] = np.nan
        nan_idx = np.where(np.isnan(col))[0]
        for i in nan_idx:
            left = i - 1
            right = i + 1
            while left >= 0 and np.isnan(col[left]):
                left -= 1
            while right < n_rows and np.isnan(col[right]):
                right += 1
            vals = []
            if left >= 0:
                vals.append(col[left])
            if right < n_rows:
                vals.append(col[right])
            col[i] = float(np.mean(vals)) if vals else mu
        out[:, j] = col
    return out, n_out


def minmax_scale(X: np.ndarray) -> np.ndarray:
    xmin = X.min(axis=0)
    xmax = X.max(axis=0)
    span = xmax - xmin
    span[span == 0] = 1.0
    return (X - xmin) / span


def reverse_binning(labels: np.ndarray, eps: float = EPS_BINNING, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng(RNG_SEED)
    noise = rng.uniform(-eps, eps, size=len(labels))
    return labels.astype(float) + noise


def classify_states(labels_disc: np.ndarray, window: int = WINDOW, thresh: float = FATIGUE_THRESH) -> np.ndarray:
    """Tabela 3: janela centrada; left=avg(x1..x3), right=avg(x5..x7)."""
    n = len(labels_disc)
    half = window // 2
    states = np.full(n, -1, dtype=int)
    for i in range(half, n - half):
        left = labels_disc[i - half : i].mean()
        right = labels_disc[i + 1 : i + half + 1].mean()
        if left < thresh and right < thresh:
            states[i] = 1
        elif left < thresh and right >= thresh:
            states[i] = 2
        elif left >= thresh and right < thresh:
            states[i] = 3
        else:
            states[i] = 4
    return states


def fatigue_aware_screen(
    states: np.ndarray, labels: np.ndarray | None = None
) -> np.ndarray:
    """
    Tabelas 3-4 (interpretacao operacional documentada em FASE1):
    - Rule 01: nunca manter State 1
    - Rule 04: sempre manter State 4
    - Rule 02: State 3 curto (<=7) junto a State 2 pode ser retido
    - Rule 03: a partir do ultimo State 2, manter cauda 2/3/4
    - Extra (sec. 4.2): cortar cauda apos ultimo label >= 4 (alerta forcado no fim)
    """
    n = len(states)
    keep = np.zeros(n, dtype=bool)
    keep[states == 4] = True

    i = 0
    while i < n:
        if states[i] in (1, 3):
            j = i
            while j < n and states[j] in (1, 3):
                j += 1
            run_len = j - i
            before = states[i - 1] if i > 0 else -1
            after = states[j] if j < n else -1
            if run_len <= 7 and (before == 2 or after == 2):
                for k in range(i, j):
                    if states[k] == 3:
                        keep[k] = True
            i = j
        else:
            i += 1

    keep[states == 2] = True

    s2_idx = np.where(states == 2)[0]
    if len(s2_idx):
        cut = int(s2_idx[-1])
        for i in range(cut, n):
            if states[i] in (2, 3, 4):
                keep[i] = True

    keep[states == 1] = False
    keep[states == -1] = False

    if labels is not None:
        fat = np.where(keep & (np.asarray(labels) >= 4))[0]
        if len(fat):
            keep[int(fat[-1]) + 1 :] = False

    return keep


def select_key_features(X: np.ndarray, y: np.ndarray, names: list[str], k: int = N_KEY_FEATURES) -> list[str]:
    """ADR: top-k |corr(y, feature)| - paper cita '7 key facial features' sem listar quais."""
    corrs = []
    for j in range(X.shape[1]):
        if np.std(X[:, j]) < 1e-12:
            corrs.append(0.0)
            continue
        c = np.corrcoef(X[:, j], y)[0, 1]
        corrs.append(0.0 if not np.isfinite(c) else abs(c))
    order = np.argsort(corrs)[::-1][:k]
    return [names[i] for i in order]


def temporal_split(n: int, test_tail: int = TEST_TAIL, train_frac: float = TRAIN_FRAC_OF_REST) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indices 0..n-1 na serie filtrada (ordem temporal preservada)."""
    if n <= test_tail + 2:
        raise ValueError(f"Serie filtrada muito curta: n={n}")
    test_start = n - test_tail
    rest = test_start
    n_train = int(round(rest * train_frac))
    n_train = max(1, min(n_train, rest - 1))
    train_idx = np.arange(0, n_train)
    val_idx = np.arange(n_train, rest)
    test_idx = np.arange(test_start, n)
    return train_idx, val_idx, test_idx


def build_windows_by_target_split(
    X7: np.ndarray,
    y_cont: np.ndarray,
    y_disc: np.ndarray,
    split_of_row: np.ndarray,
    window: int = WINDOW,
) -> dict[str, dict[str, np.ndarray]]:
    """
    Janela [t-window+1 .. t] prev? y[t+1] (8o estado).
    A amostra vai para o split do alvo (t+1). Exige serie filtrada contigua.
    """
    buckets: dict[str, list] = {s: [] for s in ("train", "val", "test")}
    n = len(X7)
    for t in range(window - 1, n - 1):
        target = t + 1
        start = t - window + 1
        sp = str(split_of_row[target])
        if sp not in buckets:
            continue
        buckets[sp].append(
            (X7[start : t + 1], y_cont[target], y_disc[target])
        )
    out: dict[str, dict[str, np.ndarray]] = {}
    for sp, rows in buckets.items():
        if not rows:
            out[sp] = {
                "X": np.empty((0, window, X7.shape[1])),
                "y_cont": np.empty((0,)),
                "y_disc": np.empty((0,)),
            }
            continue
        Xs, yc, yd = zip(*rows)
        out[sp] = {
            "X": np.stack(Xs),
            "y_cont": np.asarray(yc),
            "y_disc": np.asarray(yd),
        }
    return out


def process_participant(
    path: Path,
    rng: np.random.Generator,
    global_key_features: list[str] | None = None,
) -> tuple[dict, ParticipantStats]:
    meta = parse_meta(path.name)
    df = load_sheet2(path)
    feat_names = feature_columns(df)
    X_raw = df[feat_names].to_numpy(dtype=float)
    y_disc = df["average_processed"].to_numpy(dtype=float)

    X_clean, n_out = replace_outliers_zscore(X_raw)
    X_norm = minmax_scale(X_clean)
    y_cont = reverse_binning(y_disc, rng=rng)

    states = classify_states(y_disc)
    keep_mask = fatigue_aware_screen(states, y_disc)
    kept_pos = np.where(keep_mask)[0]

    X_k = X_norm[kept_pos]
    y_cont_k = y_cont[kept_pos]
    y_disc_k = y_disc[kept_pos]
    states_k = states[kept_pos]
    t_idx_k = df["t_idx"].to_numpy()[kept_pos]

    if global_key_features is None:
        key_feats = select_key_features(X_k, y_cont_k, feat_names)
    else:
        key_feats = global_key_features
    key_idx = [feat_names.index(f) for f in key_feats]
    X7 = X_k[:, key_idx]

    train_i, val_i, test_i = temporal_split(len(X7))
    split_of_row = np.array(["train"] * len(X7), dtype=object)
    split_of_row[val_i] = "val"
    split_of_row[test_i] = "test"
    windows = build_windows_by_target_split(X7, y_cont_k, y_disc_k, split_of_row)

    # serie filtrada tabular
    table = pd.DataFrame(X7, columns=key_feats)
    table["y_cont"] = y_cont_k
    table["y_disc"] = y_disc_k
    table["state"] = states_k
    table["t_idx_raw"] = t_idx_k
    table["split"] = split_of_row

    pid = meta["participant_id"]
    out_dir = PROCESSED_DIR / f"participant_{pid:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_dir / "series.parquet", index=False)
    for name, pack in windows.items():
        np.savez_compressed(
            out_dir / f"windows_{name}.npz",
            X=pack["X"],
            y_cont=pack["y_cont"],
            y_disc=pack["y_disc"],
        )

    # LightGBM flatten 49-d
    for name, pack in windows.items():
        X = pack["X"]
        if len(X) == 0:
            flat = np.empty((0, WINDOW * N_KEY_FEATURES))
        else:
            flat = X.reshape(len(X), -1)
        np.savez_compressed(
            out_dir / f"flat_{name}.npz",
            X=flat,
            y_cont=pack["y_cont"],
            y_disc=pack["y_disc"],
        )

    sc = {str(s): int((states_k == s).sum()) for s in (1, 2, 3, 4)}
    stats = ParticipantStats(
        file=path.name,
        participant_id=pid,
        sex=meta["sex"],
        n_raw=len(df),
        n_outlier_cells=n_out,
        n_after_screen=int(keep_mask.sum()),
        n_train=len(train_i),
        n_val=len(val_i),
        n_test=len(test_i),
        n_windows_train=len(windows["train"]["X"]),
        n_windows_val=len(windows["val"]["X"]),
        n_windows_test=len(windows["test"]["X"]),
        state_counts=sc,
        key_features=key_feats,
    )
    payload = {
        "meta": meta,
        "key_features": key_feats,
        "stats": asdict(stats),
    }
    (out_dir / "meta.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload, stats


def choose_global_features(files: list[Path], rng: np.random.Generator) -> list[str]:
    """Agrega |corr| media entre participantes para fixar as mesmas 7 features."""
    from collections import defaultdict

    scores: dict[str, list[float]] = defaultdict(list)
    for path in files:
        df = load_sheet2(path)
        feat_names = feature_columns(df)
        X_raw = df[feat_names].to_numpy(dtype=float)
        y_disc = df["average_processed"].to_numpy(dtype=float)
        X_clean, _ = replace_outliers_zscore(X_raw)
        X_norm = minmax_scale(X_clean)
        y_cont = reverse_binning(y_disc, rng=rng)
        states = classify_states(y_disc)
        keep = fatigue_aware_screen(states, y_disc)
        X_k = X_norm[keep]
        y_k = y_cont[keep]
        for j, name in enumerate(feat_names):
            if np.std(X_k[:, j]) < 1e-12:
                scores[name].append(0.0)
                continue
            c = np.corrcoef(X_k[:, j], y_k)[0, 1]
            scores[name].append(0.0 if not np.isfinite(c) else abs(float(c)))
    mean_scores = {k: float(np.mean(v)) for k, v in scores.items()}
    ranked = sorted(mean_scores, key=mean_scores.get, reverse=True)
    return ranked[:N_KEY_FEATURES]


def write_docs(all_stats: list[ParticipantStats], key_features: list[str]) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Fase 1 - Preprocessamento",
        "",
        "Replica operacional de Chen et al., *Mathematics* 2025, 13, 2794.",
        "",
        "## Pipeline",
        "",
        "1. **Outliers:** Z-score `|Z|>3` por feature (dentro do participante); substituicao pela media dos vizinhos validos.",
        "2. **Normalizacao:** Min-Max para `[0, 1]` por feature / participante.",
        "3. **Reverse binning:** `y' = y + U(-0.3, 0.3)` (seed fixo 42).",
        "4. **Screening (janela 7 / regra 6 s):** classificacao Tabela 3 + regras Tabela 4.",
        "5. **7 features:** ADR - top-7 `|corr|` media com label continuo (paper nao lista quais).",
        "6. **Split:** test = ultimos 15 amostras filtradas; resto 70% train / 30% val.",
        "7. **Janelas:** input `(7, 7)` prevendo o 8o estado; LightGBM recebe flatten 49-D.",
        "",
        f"**Features selecionadas (global):** `{', '.join(key_features)}`",
        "",
        "## Contagens por participante",
        "",
        "| ID | Sexo | Raw | Outlier cells | Apos screen | Train/Val/Test | Windows tr/va/te | States 2/3/4 |",
        "|----|------|-----|---------------|-------------|----------------|------------------|--------------|",
    ]
    for s in all_stats:
        sc = s.state_counts
        lines.append(
            f"| {s.participant_id} | {s.sex} | {s.n_raw} | {s.n_outlier_cells} | {s.n_after_screen} | "
            f"{s.n_train}/{s.n_val}/{s.n_test} | {s.n_windows_train}/{s.n_windows_val}/{s.n_windows_test} | "
            f"{sc.get('2', 0)}/{sc.get('3', 0)}/{sc.get('4', 0)} |"
        )
    lines += [
        "",
        "## Artefatos",
        "",
        "- `data/processed/participant_XX/series.parquet`",
        "- `data/processed/participant_XX/windows_{train,val,test}.npz`",
        "- `data/processed/participant_XX/flat_{train,val,test}.npz`",
        "- `data/processed/FASE1_summary.json`",
        "",
        "## Alvo paper (referencia)",
        "",
        "- ~600 amostras filtradas / participante; test=15; train~410; val~175.",
        "- LightGBM medio: accuracy 93.33%, MAE 0.067.",
        "",
    ]
    (DOCS_DIR / "FASE1_preprocessamento.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    files = list_raw_files()
    if not files:
        raise SystemExit(f"Nenhum xlsx em raw: verifique {list_raw_files.__module__}")

    rng = np.random.default_rng(RNG_SEED)
    key_features = choose_global_features(files, rng)
    print("key_features:", key_features)

    all_stats: list[ParticipantStats] = []
    summary = {"key_features": key_features, "participants": []}
    for path in files:
        # re-seed por participante para ruido reproduzivel e independente
        rng_p = np.random.default_rng(RNG_SEED + parse_meta(path.name)["participant_id"])
        payload, stats = process_participant(path, rng_p, global_key_features=key_features)
        all_stats.append(stats)
        summary["participants"].append(asdict(stats))
        print(
            f"P{stats.participant_id:02d}: screen={stats.n_after_screen} "
            f"split={stats.n_train}/{stats.n_val}/{stats.n_test} "
            f"win={stats.n_windows_train}/{stats.n_windows_val}/{stats.n_windows_test}"
        )

    all_stats.sort(key=lambda s: s.participant_id)
    summary["participants"].sort(key=lambda d: d["participant_id"])
    (PROCESSED_DIR / "FASE1_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    write_docs(all_stats, key_features)
    print("OK ->", PROCESSED_DIR / "FASE1_summary.json")
    print("OK ->", DOCS_DIR / "FASE1_preprocessamento.md")


if __name__ == "__main__":
    main()
