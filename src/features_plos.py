# -*- coding: utf-8 -*-
"""Features do artigo irmao Ji et al. PLOS ONE 2025 (Tabela 6 RFECV = 83)."""
from __future__ import annotations

import numpy as np

# Table 6 - Integrating DRN-RF... PLOS ONE 2025
RFECV_83: list[str] = (
    [f"x{i}" for i in range(1, 18)]
    + [f"y{i}" for i in range(1, 18)]
    + ["x18", "x19", "x20"]
    + [f"x{i}" for i in range(23, 28)]
    + [f"y{i}" for i in range(18, 28)]
    + ["x31", "x32", "y30", "y31", "y34"]
    + ["x37", "y37", "y38", "y39", "y48", "y44", "y45", "y46"]
    + ["x49"]
    + [f"x{i}" for i in range(57, 62)]
    + ["y49", "y50"]
    + [f"y{i}" for i in range(52, 60)]
    + ["y61", "y63"]
)
assert len(RFECV_83) == 83
assert len(set(RFECV_83)) == 83


def relative_xy_named(X: np.ndarray, names: list[str]) -> np.ndarray:
    """
    Relacao posicional (irmao PLOS): centraliza no nariz (31) e escala
    pela distancia interocular aproximada (cantos 40 e 43 se existirem;
    senao 37-46).
    """
    name_to_i = {n: i for i, n in enumerate(names)}
    out = X.astype(float).copy()
    # build full x1..y68 view if possible
    def col(n: str) -> np.ndarray:
        return out[:, name_to_i[n]]

    if "x31" in name_to_i and "y31" in name_to_i:
        nx, ny = col("x31"), col("y31")
    else:
        nx = np.mean([col(n) for n in names if n.startswith("x")], axis=0)
        ny = np.mean([col(n) for n in names if n.startswith("y")], axis=0)

    for n, j in name_to_i.items():
        if n.startswith("x"):
            out[:, j] = out[:, j] - nx
        elif n.startswith("y"):
            out[:, j] = out[:, j] - ny

    # scale
    if all(k in name_to_i for k in ("x40", "y40", "x43", "y43")):
        iw = np.hypot(col("x43") - col("x40"), col("y43") - col("y40")) + 1e-8
    elif all(k in name_to_i for k in ("x37", "y37", "x46", "y46")):
        iw = np.hypot(col("x46") - col("x37"), col("y46") - col("y37")) + 1e-8
    else:
        iw = np.std(out, axis=1) + 1e-8
    out = out / iw[:, None]
    return out


def select_rfecv_matrix(X_all: np.ndarray, all_names: list[str]) -> tuple[np.ndarray, list[str]]:
    idx = [all_names.index(n) for n in RFECV_83]
    return X_all[:, idx], list(RFECV_83)
