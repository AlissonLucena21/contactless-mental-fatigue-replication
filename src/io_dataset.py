# -*- coding: utf-8 -*-
"""Leitura e normalizacao de nomes do dataset nc628 (Sheet2)."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = (
    ROOT
    / "data"
    / "raw"
    / "Experimental dataset for mental fatigue prediction"
)
PROCESSED_DIR = ROOT / "data" / "processed"
DOCS_DIR = ROOT / "docs"

FEATURE_RE = re.compile(r"^[xy]\d+$")


def parse_meta(name: str) -> dict:
    m = re.match(r"Experimenter(\d+)_(man|woman)(\d+)\.xlsx$", name, re.I)
    if not m:
        return {"participant_id": None, "sex": None, "sex_index": None}
    return {
        "participant_id": int(m.group(1)),
        "sex": m.group(2).lower(),
        "sex_index": int(m.group(3)),
    }


def normalize_label_cols(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for c in df.columns:
        cl = str(c).strip().lower().replace(" ", "_")
        if cl in {"score_1", "score1"}:
            rename[c] = "score1"
        elif cl in {"score_2", "score2"}:
            rename[c] = "score2"
        elif cl in {"score_self"}:
            rename[c] = "score_self"
        elif cl in {"average", "avarage"}:
            rename[c] = "average"
        elif cl in {
            "average_processed",
            "avarage_processed",
            "score_processed",
        }:
            rename[c] = "average_processed"
    return df.rename(columns=rename)


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if FEATURE_RE.fullmatch(str(c))]
    x = sorted([c for c in cols if str(c).startswith("x")], key=lambda c: int(str(c)[1:]))
    y = sorted([c for c in cols if str(c).startswith("y")], key=lambda c: int(str(c)[1:]))
    return x + y


def list_raw_files() -> list[Path]:
    return sorted(RAW_DIR.glob("Experimenter*.xlsx"))


def load_sheet2(path: Path) -> pd.DataFrame:
    xl = pd.ExcelFile(path)
    sheet = "Sheet2" if "Sheet2" in xl.sheet_names else xl.sheet_names[-1]
    df = normalize_label_cols(pd.read_excel(path, sheet_name=sheet))
    if "average_processed" not in df.columns:
        raise ValueError(f"Label average_processed ausente em {path.name}")
    feats = feature_columns(df)
    if len(feats) != 136:
        raise ValueError(f"Esperado 136 features, obtido {len(feats)} em {path.name}")
    keep_cols = feats + ["average_processed"]
    for opt in ("score1", "score2", "score_self", "average"):
        if opt in df.columns:
            keep_cols.append(opt)
    out = df[keep_cols].copy()
    out["t_idx"] = range(len(out))
    return out
