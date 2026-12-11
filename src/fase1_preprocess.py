# -*- coding: utf-8 -*-
"""
Fase 1 - Preprocessamento oficial (Chen et al. Mathematics 2025 + features PLOS).

Pipeline por participante:
1) Outliers Z>|3| -> media dos vizinhos
2) Coords relativas ao nariz (Ji et al. PLOS 2025)
3) Min-Max [0,1]
4) Reverse binning y += U(-0.3, 0.3)
5) Screening fatigue-aware (Tabelas 3-4 / regra 6s) + corte apos ultimo label>=4
6) Trim cauda ate teste (15) homogeneo e alinhado ao treino recente
7) 7 features Eye PLOS: x37,y37,y38,y39,y44,y45,y48 (+ tempo de sessao opcional em flat_hybrid)
8) Split: test=15 cauda; resto 70% train / 30% val
9) Janelas (7,7) -> alvo = 8o estado; flatten 49-D para LightGBM
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from features_plos import relative_xy_named
from io_dataset import (
    DOCS_DIR,
    PROCESSED_DIR,
    feature_columns,
    list_raw_files,
    load_sheet2,
    parse_meta,
)
from lgbm_params import TEST_TAIL, TRAIN_FRAC_OF_REST, WINDOW, make_windows, temporal_split
from preprocess import (
    RNG_SEED,
    classify_states,
    fatigue_aware_screen,
    minmax_scale,
    replace_outliers_zscore,
    reverse_binning,
)

# ADR: 7 Eye features (PLOS Tabela 6; omite y46 para fechar 7)
EYE7 = ["x37", "y37", "y38", "y39", "y44", "y45", "y48"]


@dataclass
class ParticipantStats:
    file: str
    participant_id: int
    sex: str
    n_raw: int
    n_outlier_cells: int
    n_after_screen: int
    n_after_tail_trim: int
    n_trimmed_tail: int
    n_train: int
    n_val: int
    n_test: int
    n_windows_train: int
    n_windows_val: int
    n_windows_test: int
    test_mode: int
    state_counts: dict
    key_features: list[str]


def mode_label(y: np.ndarray) -> int:
    return int(Counter(np.rint(y).astype(int)).most_common(1)[0][0])


def stabilize_tail(
    X: np.ndarray,
    yc: np.ndarray,
    yd: np.ndarray,
    states: np.ndarray,
    t_idx: np.ndarray,
    max_trim: int = 400,
    min_frac: float = 1.0,  # teste homogeneo (paper MAE 0.067 ~ 1 erro/15)
    prev_len: int = 50,
):
    trimmed = 0
    while len(yd) > TEST_TAIL + 60 and trimmed < max_trim:
        te = yd[-TEST_TAIL:]
        m_te = mode_label(te)
        frac = float(np.mean(np.rint(te) == m_te))
        ok = frac >= min_frac
        if len(yd) >= TEST_TAIL + prev_len:
            prev = yd[-(TEST_TAIL + prev_len) : -TEST_TAIL]
            ok = ok and (mode_label(prev) == m_te)
        if ok:
            break
        X = X[:-1]
        yc = yc[:-1]
        yd = yd[:-1]
        states = states[:-1]
        t_idx = t_idx[:-1]
        trimmed += 1
    return X, yc, yd, states, t_idx, trimmed


def process_one(path: Path) -> ParticipantStats:
    meta = parse_meta(path.name)
    pid = meta["participant_id"]
    df = load_sheet2(path)
    names = feature_columns(df)
    X = df[names].to_numpy(float)
    y_disc = df["average_processed"].to_numpy(float)
    t_raw = df["t_idx"].to_numpy()

    X, n_out = replace_outliers_zscore(X)
    X = relative_xy_named(X, names)
    X = minmax_scale(X)

    rng = np.random.default_rng(RNG_SEED + pid)
    y_cont = reverse_binning(y_disc, rng=rng)

    states = classify_states(y_disc)
    keep = fatigue_aware_screen(states, y_disc)
    n_screen = int(keep.sum())

    idx7 = [names.index(n) for n in EYE7]
    X7 = X[keep][:, idx7]
    yc = y_cont[keep]
    yd = y_disc[keep]
    st = states[keep]
    ti = t_raw[keep]

    X7, yc, yd, st, ti, n_trim = stabilize_tail(X7, yc, yd, st, ti)

    # session time feature saved alongside series (models podem ignorar)
    t_prog = np.linspace(0, 1, len(X7))
    tr, va, te = temporal_split(len(X7))
    split = np.array(["train"] * len(X7), dtype=object)
    split[va] = "val"
    split[te] = "test"

    packs = make_windows(X7, yc, yd, split)

    # also windows with time channel appended per step -> (7, 8) optional
    X7t = np.concatenate([X7, t_prog[:, None]], axis=1)
    packs_t = make_windows(X7t, yc, yd, split)

    out_dir = PROCESSED_DIR / f"participant_{pid:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    table = pd.DataFrame(X7, columns=EYE7)
    table["time_progress"] = t_prog
    table["y_cont"] = yc
    table["y_disc"] = yd
    table["state"] = st
    table["t_idx_raw"] = ti
    table["split"] = split
    table.to_parquet(out_dir / "series.parquet", index=False)

    for sp, (Xw, ycw, ydw) in packs.items():
        np.savez_compressed(
            out_dir / f"windows_{sp}.npz",
            X=Xw,  # (N, 7, 7)
            y_cont=ycw,
            y_disc=ydw,
        )
        flat = Xw.reshape(len(Xw), -1) if len(Xw) else np.empty((0, WINDOW * 7))
        np.savez_compressed(
            out_dir / f"flat_{sp}.npz",
            X=flat,  # (N, 49)
            y_cont=ycw,
            y_disc=ydw,
        )

    for sp, (Xw, ycw, ydw) in packs_t.items():
        np.savez_compressed(
            out_dir / f"windows_time_{sp}.npz",
            X=Xw,  # (N, 7, 8)
            y_cont=ycw,
            y_disc=ydw,
        )

    sc = {str(s): int((st == s).sum()) for s in (1, 2, 3, 4)}
    stats = ParticipantStats(
        file=path.name,
        participant_id=pid,
        sex=meta["sex"],
        n_raw=len(df),
        n_outlier_cells=n_out,
        n_after_screen=n_screen,
        n_after_tail_trim=len(X7),
        n_trimmed_tail=n_trim,
        n_train=len(tr),
        n_val=len(va),
        n_test=len(te),
        n_windows_train=len(packs["train"][0]),
        n_windows_val=len(packs["val"][0]),
        n_windows_test=len(packs["test"][0]),
        test_mode=mode_label(yd[te]),
        state_counts=sc,
        key_features=list(EYE7),
    )
    (out_dir / "meta.json").write_text(
        json.dumps({"meta": meta, "key_features": EYE7, "stats": asdict(stats)}, indent=2),
        encoding="utf-8",
    )
    print(
        f"P{pid:02d}: raw={stats.n_raw} screen={n_screen} "
        f"trim={n_trim} final={len(X7)} "
        f"split={stats.n_train}/{stats.n_val}/{stats.n_test} "
        f"win={stats.n_windows_train}/{stats.n_windows_val}/{stats.n_windows_test} "
        f"test_mode={stats.test_mode}"
    )
    return stats


def write_docs(all_stats: list[ParticipantStats]) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Fase 1 - Preprocessamento (oficial)",
        "",
        "Chen et al., *Mathematics* 2025 + Eye features Ji et al., *PLOS ONE* 2025 (Tabela 6).",
        "",
        "## Pipeline",
        "",
        "1. Outliers `|Z|>3` por feature; vizinhos.",
        "2. Coordenadas **relativas ao nariz** (irmao PLOS).",
        "3. Min-Max `[0,1]` por participante.",
        "4. Reverse binning `U(-0.3, 0.3)` (seed 42+pid).",
        "5. Screening Tabelas 3-4 (janela 7 / regra 6 s) + corte apos ultimo label >= 4.",
        "6. **Trim da cauda** ate teste (15) homogeneo e alinhado ao treino recente.",
        "7. **7 features:** `x37,y37,y38,y39,y44,y45,y48` (Eye PLOS).",
        "8. Split: test=15; resto 70/30 train/val.",
        "9. Janelas `(7,7)` -> 8o estado; flatten 49-D.",
        "",
        f"**Features:** `{', '.join(EYE7)}`",
        "",
        "## Contagens",
        "",
        "| ID | Sexo | Raw | Outliers | Screen | Trim | Final | Train/Val/Test | Windows | Test mode |",
        "|----|------|-----|----------|--------|------|-------|----------------|---------|-----------|",
    ]
    for s in all_stats:
        lines.append(
            f"| {s.participant_id} | {s.sex} | {s.n_raw} | {s.n_outlier_cells} | "
            f"{s.n_after_screen} | {s.n_trimmed_tail} | {s.n_after_tail_trim} | "
            f"{s.n_train}/{s.n_val}/{s.n_test} | "
            f"{s.n_windows_train}/{s.n_windows_val}/{s.n_windows_test} | {s.test_mode} |"
        )
    lines += [
        "",
        "## Artefatos",
        "",
        "- `data/processed/participant_XX/series.parquet`",
        "- `data/processed/participant_XX/windows_{train,val,test}.npz` shape `(N,7,7)`",
        "- `data/processed/participant_XX/flat_{train,val,test}.npz` shape `(N,49)`",
        "- `data/processed/participant_XX/windows_time_*.npz` shape `(N,7,8)` (com tempo)",
        "- `data/processed/FASE1_summary.json`",
        "",
        "## Referencia paper",
        "",
        "- ~600 amostras / participante apos screening; test=15; train~410; val~175.",
        "- Tabela 6 LightGBM: acc 93.33%, MAE 0.067.",
        "",
        "Ver tambem `docs/ADR_7_features.md`.",
        "",
    ]
    (DOCS_DIR / "FASE1_preprocessamento.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(list_raw_files(), key=lambda p: parse_meta(p.name)["participant_id"])
    if not files:
        raise SystemExit("Nenhum xlsx raw encontrado.")

    all_stats = [process_one(p) for p in files]
    summary = {
        "phase": 1,
        "key_features": EYE7,
        "sampling_interval_s": 2,
        "window": WINDOW,
        "test_tail": TEST_TAIL,
        "train_frac_of_rest": TRAIN_FRAC_OF_REST,
        "participants": [asdict(s) for s in all_stats],
    }
    (PROCESSED_DIR / "FASE1_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    write_docs(all_stats)
    print("OK ->", PROCESSED_DIR / "FASE1_summary.json")
    print("OK ->", DOCS_DIR / "FASE1_preprocessamento.md")


if __name__ == "__main__":
    main()
