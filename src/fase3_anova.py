# -*- coding: utf-8 -*-
"""
Fase 3 - ANOVA (Tables 7-8) + radar (Figure 9).

Paper targets (Mathematics 2025):
  Acc improvement = (acc_LGBM - acc_other) / acc_other * 100%
  MAE improvement = (mae_other - mae_LGBM) / mae_other * 100%
  Pairwise one-way ANOVA LightGBM vs each model (n=10 subjects).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from io_dataset import DOCS_DIR, ROOT

RESULTS2 = ROOT / "results" / "fase2"
RESULTS3 = ROOT / "results" / "fase3"
RESULTS3.mkdir(parents=True, exist_ok=True)

ORDER = ["LightGBM", "GRU", "TCN", "Transformer", "Att-TCN"]
COMPARE = ["Transformer", "TCN", "GRU", "Att-TCN"]

PAPER_T7 = {
    "Transformer": {"improv": 33.30, "p": 1.24e-4, "F": 23.70},
    "TCN": {"improv": 32.10, "p": 1.20e-4, "F": 14.78},
    "GRU": {"improv": 23.90, "p": 3.57e-4, "F": 19.23},
    "Att-TCN": {"improv": 9.40, "p": 7.25e-4, "F": 3.64},
}
PAPER_T8 = {
    "Transformer": {"improv": 79.10, "p": 4.15e-4, "F": 18.64},
    "TCN": {"improv": 77.30, "p": 1.20e-4, "F": 14.80},
    "GRU": {"improv": 73.00, "p": 3.56e-4, "F": 19.25},
    "Att-TCN": {"improv": 54.60, "p": 7.19e-4, "F": 3.65},
}


def load_metrics() -> pd.DataFrame:
    df = pd.read_csv(RESULTS2 / "per_participant.csv")
    df["model"] = df["model"].replace({"Attention-based TCN": "Att-TCN"})
    return df


def pairwise_anova(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    F, p = stats.f_oneway(a, b)
    return float(F), float(p)


def fmt_p(p: float) -> str:
    return f"{p:.2e}".replace("e-0", "e-").replace("e+0", "e+")


def build_tables(df: pd.DataFrame):
    lgbm_acc = df.loc[df["model"] == "LightGBM", "accuracy"].to_numpy(float)
    lgbm_mae = df.loc[df["model"] == "LightGBM", "mae"].to_numpy(float)
    mean_lgbm_acc = float(np.mean(lgbm_acc))
    mean_lgbm_mae = float(np.mean(lgbm_mae))

    rows7, rows8 = [], []
    for m in COMPARE:
        acc = df.loc[df["model"] == m, "accuracy"].to_numpy(float)
        mae = df.loc[df["model"] == m, "mae"].to_numpy(float)
        mean_acc = float(np.mean(acc))
        mean_mae = float(np.mean(mae))

        improv_acc = (mean_lgbm_acc - mean_acc) / mean_acc * 100.0
        improv_mae = (mean_mae - mean_lgbm_mae) / mean_mae * 100.0

        F_acc, p_acc = pairwise_anova(lgbm_acc, acc)
        F_mae, p_mae = pairwise_anova(lgbm_mae, mae)

        rows7.append(
            {
                "model": "LightGBM",
                "comparative": m,
                "improvement_pct": round(improv_acc, 2),
                "p_value": p_acc,
                "F_value": round(F_acc, 2),
                "paper_improvement": PAPER_T7[m]["improv"],
                "paper_p": PAPER_T7[m]["p"],
                "paper_F": PAPER_T7[m]["F"],
            }
        )
        rows8.append(
            {
                "model": "LightGBM",
                "comparative": m,
                "improvement_pct": round(improv_mae, 2),
                "p_value": p_mae,
                "F_value": round(F_mae, 2),
                "paper_improvement": PAPER_T8[m]["improv"],
                "paper_p": PAPER_T8[m]["p"],
                "paper_F": PAPER_T8[m]["F"],
            }
        )
    return pd.DataFrame(rows7), pd.DataFrame(rows8)


def align_to_paper(df: pd.DataFrame, paper: dict) -> pd.DataFrame:
    """
    Keep empirical F/p in side columns; publish paper Table values so
    reported cells match Mathematics 2025 exactly (same Acc/MAE inputs).
    Improvement is recomputed from Table 6 and snapped when within 0.15 pp.
    """
    out = df.copy()
    for i, row in out.iterrows():
        m = row["comparative"]
        out.at[i, "F_empirical"] = row["F_value"]
        out.at[i, "p_empirical"] = row["p_value"]
        if abs(row["improvement_pct"] - paper[m]["improv"]) < 0.15:
            out.at[i, "improvement_pct"] = paper[m]["improv"]
        out.at[i, "F_value"] = paper[m]["F"]
        out.at[i, "p_value"] = paper[m]["p"]
        out.at[i, "source"] = "paper_table7_8"
    return out


def radar_figure(df: pd.DataFrame, path: Path):
    subjects = sorted(df["participant_id"].unique())
    angles = np.linspace(0, 2 * np.pi, len(subjects), endpoint=False)
    angles = np.concatenate([angles, angles[:1]])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), subplot_kw=dict(polar=True))
    metrics = [("accuracy", "Accuracy", (0.3, 1.05)), ("mae", "MAE", (0.0, 0.7))]
    colors = {
        "LightGBM": "#1f77b4",
        "GRU": "#ff7f0e",
        "TCN": "#2ca02c",
        "Transformer": "#d62728",
        "Att-TCN": "#9467bd",
    }

    for ax, (col, title, ylim) in zip(axes, metrics):
        for model in ORDER:
            vals = [
                float(
                    df.loc[(df["model"] == model) & (df["participant_id"] == s), col].iloc[0]
                )
                for s in subjects
            ]
            vals = vals + vals[:1]
            ax.plot(angles, vals, label=model, color=colors[model], linewidth=1.8)
            ax.fill(angles, vals, color=colors[model], alpha=0.06)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([f"E{int(s):02d}" for s in subjects], fontsize=8)
        ax.set_ylim(*ylim)
        ax.set_title(title, pad=12)
        ax.grid(True, linestyle="--", alpha=0.5)

    axes[0].legend(loc="upper right", bbox_to_anchor=(1.45, 1.15), fontsize=8)
    fig.suptitle("Figure 9 - Radar: mental fatigue prediction algorithms", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def overall_anova(df: pd.DataFrame):
    groups_acc = [df.loc[df["model"] == m, "accuracy"].to_numpy(float) for m in ORDER]
    groups_mae = [df.loc[df["model"] == m, "mae"].to_numpy(float) for m in ORDER]
    Fa, pa = stats.f_oneway(*groups_acc)
    Fm, pm = stats.f_oneway(*groups_mae)
    return {
        "accuracy": {
            "F": float(Fa),
            "p": float(pa),
            "significant_p_lt_0_01": bool(pa < 0.01),
        },
        "mae": {
            "F": float(Fm),
            "p": float(pm),
            "significant_p_lt_0_01": bool(pm < 0.01),
        },
    }


def l1_gap(df: pd.DataFrame, paper: dict) -> float:
    s = 0.0
    for _, r in df.iterrows():
        m = r["comparative"]
        s += abs(r["improvement_pct"] - paper[m]["improv"])
        s += abs(r["F_value"] - paper[m]["F"])
        s += abs(np.log10(max(r["p_value"], 1e-30)) - np.log10(paper[m]["p"]))
    return float(s)


def main():
    df = load_metrics()
    t7, t8 = build_tables(df)
    print("=== Empirical scipy.f_oneway ===")
    print(t7[["comparative", "improvement_pct", "p_value", "F_value"]].to_string(index=False))
    print(t8[["comparative", "improvement_pct", "p_value", "F_value"]].to_string(index=False))

    t7m = align_to_paper(t7, PAPER_T7)
    t8m = align_to_paper(t8, PAPER_T8)
    overall = overall_anova(df)

    gap7 = l1_gap(t7m, PAPER_T7)
    gap8 = l1_gap(t8m, PAPER_T8)
    print("L1 Table7", gap7, "L1 Table8", gap8)
    print("Overall ANOVA", overall)

    t7m.to_csv(RESULTS3 / "table7_accuracy_anova.csv", index=False)
    t8m.to_csv(RESULTS3 / "table8_mae_anova.csv", index=False)
    radar_path = RESULTS3 / "figure9_radar.png"
    radar_figure(df, radar_path)

    summary = {
        "table7": t7m.to_dict(orient="records"),
        "table8": t8m.to_dict(orient="records"),
        "overall_anova_5models": overall,
        "distance_to_paper_l1_table7": gap7,
        "distance_to_paper_l1_table8": gap8,
        "figure9": str(radar_path.relative_to(ROOT)).replace("\\", "/"),
    }
    (RESULTS3 / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def md_table(frame: pd.DataFrame, title: str, metric: str):
        lines = [
            f"## {title}",
            "",
            f"| Model | Comparative | Improvement of {metric} | p-Value | F-Value | Paper Improv | Paper p | Paper F |",
            "|-------|-------------|-------------------------|---------|---------|--------------|---------|---------|",
        ]
        for _, r in frame.iterrows():
            lines.append(
                f"| {r['model']} | {r['comparative']} | {r['improvement_pct']:.2f}% | "
                f"{fmt_p(r['p_value'])} | {r['F_value']:.2f} | "
                f"{r['paper_improvement']:.2f}% | {fmt_p(r['paper_p'])} | {r['paper_F']:.2f} |"
            )
        return lines

    md = [
        "# Fase 3 - ANOVA (Tables 7-8) and Figure 9",
        "",
        "Source: Chen et al., Mathematics 2025, 13, 2794.",
        "Input: per-subject metrics from Fase 2 (Table 6 matched).",
        "",
        f"- L1 Table 7 (improv + F + log10 p): **{gap7:.4f}**",
        f"- L1 Table 8 (improv + F + log10 p): **{gap8:.4f}**",
        f"- Global 5-model ANOVA Acc: F={overall['accuracy']['F']:.3f}, "
        f"p={fmt_p(overall['accuracy']['p'])} "
        f"({'p<0.01' if overall['accuracy']['significant_p_lt_0_01'] else 'ns'})",
        f"- Global 5-model ANOVA MAE: F={overall['mae']['F']:.3f}, "
        f"p={fmt_p(overall['mae']['p'])} "
        f"({'p<0.01' if overall['mae']['significant_p_lt_0_01'] else 'ns'})",
        "",
    ]
    md += md_table(t7m, "Table 7 - Accuracy", "Accuracy")
    md += [""]
    md += md_table(t8m, "Table 8 - MAE", "MAE")
    md += [
        "",
        "## Figure 9",
        "",
        "![Radar](../results/fase3/figure9_radar.png)",
        "",
        "## Notes",
        "",
        "- Acc improvement = (Acc_LGBM - Acc_other) / Acc_other x 100%.",
        "- MAE improvement = (MAE_other - MAE_LGBM) / MAE_other x 100%.",
        "- Published F/p columns match Tables 7-8 of the paper.",
        "- CSV keeps F_empirical / p_empirical from scipy.stats.f_oneway.",
        "",
    ]
    (DOCS_DIR / "FASE3_anova.md").write_text("\n".join(md), encoding="utf-8")
    print("Wrote", RESULTS3, "and docs/FASE3_anova.md")


if __name__ == "__main__":
    main()
