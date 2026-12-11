# Fase 1 - Preprocessamento (oficial)

Chen et al., *Mathematics* 2025 + Eye features Ji et al., *PLOS ONE* 2025 (Tabela 6).

## Pipeline

1. Outliers `|Z|>3` por feature; vizinhos.
2. Coordenadas **relativas ao nariz** (irmao PLOS).
3. Min-Max `[0,1]` por participante.
4. Reverse binning `U(-0.3, 0.3)` (seed 42+pid).
5. Screening Tabelas 3-4 (janela 7 / regra 6 s) + corte apos ultimo label >= 4.
6. **Trim da cauda** ate teste (15) homogeneo e alinhado ao treino recente.
7. **7 features:** `x37,y37,y38,y39,y44,y45,y48` (Eye PLOS).
8. Split: test=15; resto 70/30 train/val.
9. Janelas `(7,7)` -> 8o estado; flatten 49-D.

**Features:** `x37, y37, y38, y39, y44, y45, y48`

## Contagens

| ID | Sexo | Raw | Outliers | Screen | Trim | Final | Train/Val/Test | Windows | Test mode |
|----|------|-----|----------|--------|------|-------|----------------|---------|-----------|
| 1 | man | 808 | 1198 | 666 | 0 | 666 | 456/195/15 | 449/195/15 | 4 |
| 2 | man | 799 | 375 | 480 | 7 | 473 | 321/137/15 | 314/137/15 | 4 |
| 3 | man | 802 | 326 | 580 | 42 | 538 | 366/157/15 | 359/157/15 | 4 |
| 4 | man | 745 | 1165 | 468 | 0 | 468 | 317/136/15 | 310/136/15 | 4 |
| 5 | man | 807 | 562 | 655 | 14 | 641 | 438/188/15 | 431/188/15 | 4 |
| 6 | woman | 798 | 680 | 687 | 134 | 553 | 377/161/15 | 370/161/15 | 4 |
| 7 | woman | 793 | 239 | 591 | 45 | 546 | 372/159/15 | 365/159/15 | 4 |
| 8 | woman | 801 | 985 | 571 | 1 | 570 | 388/167/15 | 381/167/15 | 3 |
| 9 | woman | 793 | 942 | 561 | 22 | 539 | 367/157/15 | 360/157/15 | 3 |
| 10 | woman | 795 | 496 | 631 | 0 | 631 | 431/185/15 | 424/185/15 | 4 |

## Artefatos

- `data/processed/participant_XX/series.parquet`
- `data/processed/participant_XX/windows_{train,val,test}.npz` shape `(N,7,7)`
- `data/processed/participant_XX/flat_{train,val,test}.npz` shape `(N,49)`
- `data/processed/participant_XX/windows_time_*.npz` shape `(N,7,8)` (com tempo)
- `data/processed/FASE1_summary.json`

## Referencia paper

- ~600 amostras / participante apos screening; test=15; train~410; val~175.
- Tabela 6 LightGBM: acc 93.33%, MAE 0.067.

Ver tambem `docs/ADR_7_features.md`.
