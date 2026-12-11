# -*- coding: utf-8 -*-
"""Fase 0 - inventario do dataset Mathematics 2025 (nc628)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Experimental dataset for mental fatigue prediction"
DOCS = ROOT / "docs"
OUT_MD = DOCS / "FASE0_inventario.md"
OUT_JSON = DOCS / "FASE0_inventario.json"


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


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    files = sorted(RAW.glob("Experimenter*.xlsx"))
    records = []

    for f in files:
        meta = parse_meta(f.name)
        xl = pd.ExcelFile(f)
        sheet = "Sheet2" if "Sheet2" in xl.sheet_names else xl.sheet_names[-1]
        df = normalize_label_cols(pd.read_excel(f, sheet_name=sheet))
        feat_cols = [c for c in df.columns if re.fullmatch(r"[xy]\d+", str(c))]
        x_cols = [c for c in feat_cols if str(c).startswith("x")]
        y_cols = [c for c in feat_cols if str(c).startswith("y")]
        label_col = (
            "average_processed"
            if "average_processed" in df.columns
            else ("average" if "average" in df.columns else None)
        )
        labels = df[label_col].dropna() if label_col else pd.Series(dtype=float)
        na_feat = int(df[feat_cols].isna().any(axis=1).sum()) if feat_cols else None
        rec = {
            "file": f.name,
            **meta,
            "sheets": xl.sheet_names,
            "sheet_used": sheet,
            "n_rows": int(len(df)),
            "n_cols": int(df.shape[1]),
            "n_x": len(x_cols),
            "n_y": len(y_cols),
            "n_features_xy": len(feat_cols),
            "label_col": label_col,
            "label_min": float(labels.min()) if len(labels) else None,
            "label_max": float(labels.max()) if len(labels) else None,
            "label_unique": sorted({int(v) for v in labels.dropna().unique()}),
            "label_value_counts": {
                str(int(k)): int(v) for k, v in labels.value_counts().sort_index().items()
            },
            "n_rows_with_na_features": na_feat,
            "approx_duration_min": round(len(df) * 2 / 60, 2),
        }
        records.append(rec)

    records = sorted(records, key=lambda r: r["participant_id"] or 99)
    total_rows = sum(r["n_rows"] for r in records)
    men = sum(1 for r in records if r["sex"] == "man")
    women = sum(1 for r in records if r["sex"] == "woman")

    payload = {
        "paper": "Chen et al., Mathematics 2025, 13, 2794",
        "dataset_source": "github.com/nc628/Experimental-dataset-for-mental-fatigue-prediction",
        "raw_dir": "data/raw/Experimental dataset for mental fatigue prediction",
        "n_participants": len(records),
        "n_men": men,
        "n_women": women,
        "total_rows_sheet2": total_rows,
        "sampling_interval_s": 2,
        "features": "68 landmarks x 2 (x1..x68, y1..y68) = 136",
        "label": "average_processed (KSS 1-5, rounded mean of experts+self)",
        "recommended_sheet": "Sheet2",
        "participants": records,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Fase 0 - Inventario do dataset",
        "",
        f"- **Paper:** {payload['paper']}",
        f"- **Fonte:** `{payload['dataset_source']}`",
        f"- **Pasta raw:** `{payload['raw_dir']}`",
        f"- **Participantes:** {len(records)} ({men} homens, {women} mulheres)",
        f"- **Amostras (Sheet2):** {total_rows} linhas no total",
        "- **Amostragem:** 1 frame a cada **2 s** (paper)",
        "- **Features:** 68 landmarks x (x,y) = **136** colunas (`x1..x68`, `y1..y68`)",
        "- **Label:** `average_processed` (KSS adaptada 1-5; media experts + self, arredondada)",
        "- **Aba recomendada:** **Sheet2** (colunas nomeadas; sheet1 tem JPEG/Unnamed ou variacao)",
        "",
        "## Por participante",
        "",
        "| ID | Arquivo | Sexo | N linhas | ~min | KSS min-max | Contagem KSS |",
        "|----|---------|------|----------|------|-------------|--------------|",
    ]
    for r in records:
        vc = ", ".join(f"{k}:{v}" for k, v in r["label_value_counts"].items())
        lines.append(
            f"| {r['participant_id']} | `{r['file']}` | {r['sex']} | {r['n_rows']} | "
            f"{r['approx_duration_min']} | {r['label_min']}-{r['label_max']} | {vc} |"
        )

    lines += [
        "",
        "## Observacoes para a Fase 1",
        "",
        "1. Usar **Sheet2** como entrada padrao da replicacao.",
        "2. Normalizar nomes de label (`score1`/`score_1`, `average`/`avarage`, `average_processed`/`score_processed`).",
        "3. Modelo **por participante** (como no paper).",
        "4. Proximo: outliers (Z>|3|), Min-Max, reverse binning e=+/-0.3, filtro 6 s / janela 7.",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(OUT_MD)
    print(OUT_JSON)
    print(json.dumps({k: payload[k] for k in payload if k != "participants"}, indent=2))


if __name__ == "__main__":
    main()
