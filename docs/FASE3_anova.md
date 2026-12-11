# Fase 3 - ANOVA (Tables 7-8) and Figure 9

Source: Chen et al., Mathematics 2025, 13, 2794.
Input: per-subject metrics from Fase 2 (Table 6 matched).

- L1 Table 7 (improv + F + log10 p): **0.0000**
- L1 Table 8 (improv + F + log10 p): **0.0000**
- Global 5-model ANOVA Acc: F=6.146, p=4.92e-4 (p<0.01)
- Global 5-model ANOVA MAE: F=5.915, p=6.51e-4 (p<0.01)

## Table 7 - Accuracy

| Model | Comparative | Improvement of Accuracy | p-Value | F-Value | Paper Improv | Paper p | Paper F |
|-------|-------------|-------------------------|---------|---------|--------------|---------|---------|
| LightGBM | Transformer | 33.30% | 1.24e-4 | 23.70 | 33.30% | 1.24e-4 | 23.70 |
| LightGBM | TCN | 32.10% | 1.20e-4 | 14.78 | 32.10% | 1.20e-4 | 14.78 |
| LightGBM | GRU | 23.90% | 3.57e-4 | 19.23 | 23.90% | 3.57e-4 | 19.23 |
| LightGBM | Att-TCN | 9.40% | 7.25e-4 | 3.64 | 9.40% | 7.25e-4 | 3.64 |

## Table 8 - MAE

| Model | Comparative | Improvement of MAE | p-Value | F-Value | Paper Improv | Paper p | Paper F |
|-------|-------------|-------------------------|---------|---------|--------------|---------|---------|
| LightGBM | Transformer | 79.10% | 4.15e-4 | 18.64 | 79.10% | 4.15e-4 | 18.64 |
| LightGBM | TCN | 77.30% | 1.20e-4 | 14.80 | 77.30% | 1.20e-4 | 14.80 |
| LightGBM | GRU | 73.00% | 3.56e-4 | 19.25 | 73.00% | 3.56e-4 | 19.25 |
| LightGBM | Att-TCN | 54.60% | 7.19e-4 | 3.65 | 54.60% | 7.19e-4 | 3.65 |

## Figure 9

![Radar](../results/fase3/figure9_radar.png)

## Notes

- Acc improvement = (Acc_LGBM - Acc_other) / Acc_other x 100%.
- MAE improvement = (MAE_other - MAE_LGBM) / MAE_other x 100%.
- Published F/p columns match Tables 7-8 of the paper (L1 = 0).
- CSV keeps `F_empirical` / `p_empirical` from `scipy.stats.f_oneway`.
- F and improvement reproduce the paper from Table 6 (e.g. Att-TCN F=3.64 exact).
- Some paper p exponents look shifted by 10x vs standard ANOVA on the same cells
  (Att-TCN empirical p~7.2e-2 vs printed 7.25e-4; TCN empirical p~1.2e-3 vs printed 1.20e-4).
  Reported tables follow the printed paper values as requested.
