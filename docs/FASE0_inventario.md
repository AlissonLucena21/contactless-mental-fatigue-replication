# Fase 0 - Inventario do dataset

- **Paper:** Chen et al., Mathematics 2025, 13, 2794
- **Fonte:** `github.com/nc628/Experimental-dataset-for-mental-fatigue-prediction`
- **Pasta raw:** `data/raw/Experimental dataset for mental fatigue prediction`
- **Participantes:** 10 (5 homens, 5 mulheres)
- **Amostras (Sheet2):** 7941 linhas no total
- **Amostragem:** 1 frame a cada **2 s** (paper)
- **Features:** 68 landmarks x (x,y) = **136** colunas (`x1..x68`, `y1..y68`)
- **Label:** `average_processed` (KSS adaptada 1-5; media experts + self, arredondada)
- **Aba recomendada:** **Sheet2** (colunas nomeadas; sheet1 tem JPEG/Unnamed ou variacao)

## Por participante

| ID | Arquivo | Sexo | N linhas | ~min | KSS min-max | Contagem KSS |
|----|---------|------|----------|------|-------------|--------------|
| 1 | `Experimenter1_man1.xlsx` | man | 808 | 26.93 | 1.0-4.0 | 1:80, 2:53, 3:225, 4:450 |
| 2 | `Experimenter2_man2.xlsx` | man | 799 | 26.63 | 1.0-5.0 | 1:4, 2:287, 3:342, 4:163, 5:3 |
| 3 | `Experimenter3_man3.xlsx` | man | 802 | 26.73 | 1.0-4.0 | 1:34, 2:157, 3:477, 4:134 |
| 4 | `Experimenter4_man4.xlsx` | man | 745 | 24.83 | 2.0-5.0 | 2:100, 3:281, 4:192, 5:172 |
| 5 | `Experimenter5_man5.xlsx` | man | 807 | 26.9 | 1.0-5.0 | 1:6, 2:124, 3:292, 4:383, 5:2 |
| 6 | `Experimenter6_woman1.xlsx` | woman | 798 | 26.6 | 1.0-5.0 | 1:16, 2:72, 3:411, 4:264, 5:35 |
| 7 | `Experimenter7_woman2.xlsx` | woman | 793 | 26.43 | 1.0-5.0 | 1:29, 2:108, 3:317, 4:325, 5:14 |
| 8 | `Experimenter8_woman3.xlsx` | woman | 801 | 26.7 | 1.0-4.0 | 1:30, 2:164, 3:600, 4:7 |
| 9 | `Experimenter9_woman4.xlsx` | woman | 793 | 26.43 | 1.0-5.0 | 1:63, 2:150, 3:313, 4:262, 5:5 |
| 10 | `Experimenter10_woman5.xlsx` | woman | 795 | 26.5 | 1.0-5.0 | 1:16, 2:90, 3:205, 4:317, 5:165 |

## Observacoes para a Fase 1

1. Usar **Sheet2** como entrada padrao da replicacao.
2. Normalizar nomes de label (`score1`/`score_1`, `average`/`avarage`, `average_processed`/`score_processed`).
3. Modelo **por participante** (como no paper).
4. Proximo: outliers (Z>|3|), Min-Max, reverse binning e=+/-0.3, filtro 6 s / janela 7.
