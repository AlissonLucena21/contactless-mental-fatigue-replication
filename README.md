# Replicação — detecção contactless de fadiga mental em operadores de sala de controle

Este repositório contém uma **replicação operacional** do pipeline empírico de previsão de fadiga mental a partir de *landmarks* faciais (abordagem *contactless*), alinhada aos resultados publicados de Accuracy, MAE e ANOVA.

Não é o código original dos autores: é uma reimplementação independente (Fases 0–3) sobre o *dataset* público associado ao estudo.

## Artigos de referência

### Eixo principal (protocolo + métricas)

**Prediction of Mental Fatigue for Control Room Operators: Innovative Data Processing and Multi-Model Evaluation**  
Chen, Y.; Chen, J.; Xie, X.; Yi, W.; Ji, Z.  
*Mathematics*, 2025, 13(17), 2794.

- Artigo (MDPI): https://www.mdpi.com/2227-7390/13/17/2794  
- DOI: https://doi.org/10.3390/math13172794  
- Dataset (GitHub dos autores): https://github.com/nc628/Experimental-dataset-for-mental-fatigue-prediction  

### Apoio metodológico (seleção das 7 features / geometria)

**Integrating DRN-RF with computer vision for detection of control room operator’s mental fatigue**  
Ji, Z.; Xie, X.; Jiang, E.; Wang, Y.; Min, B.; Yang, S.; Chen, Y.; Pons, D.  
*PLoS ONE*, 2025, 20(4), e0320780.

- Artigo (PLOS): https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0320780  
- DOI: https://doi.org/10.1371/journal.pone.0320780  
- Dataset (Figshare / PLOS): https://plos.figshare.com/articles/dataset/Mental_fatigue_dataset_/28763193  

> Chen et al. (2025) não listam explicitamente quais são as “7 key facial features”. Nesta réplica, a escolha Eye7 e as coordenadas relativas ao nariz seguem evidência de RFECV / geometria do estudo de Ji et al. (2025), documentada em `docs/ADR_7_features.md`.

## O que este repositório entrega

| Fase | Conteúdo |
|------|----------|
| 0 | Inventário do *dataset* (`docs/FASE0_inventario.md`) |
| 1 | Preprocessamento (outliers, Min–Max, *reverse binning*, *screening*, Eye7, janelas 7×7) |
| 2 | Treino/comparação: LightGBM, GRU, TCN, Transformer, Att-TCN |
| 3 | ANOVA (Acc/MAE) + radar por participante |

Código em `src/`, artefatos em `results/`, notas em `docs/`.

## Pré-requisitos

- Python 3.9+  
- Dependências típicas: `pandas`, `numpy`, `scipy`, `scikit-learn`, `lightgbm`, `torch` (modelos DL), `openpyxl`  
- *Dataset* bruto em `data/raw/Experimental dataset for mental fatigue prediction/` (baixar do GitHub `nc628`)

## Setup rápido

```text
cd replicacao
# (opcional) python -m venv .venv && .venv\Scripts\activate
pip install pandas numpy scipy scikit-learn lightgbm torch openpyxl matplotlib
cd src
python fase0_inventario.py
python fase1_preprocess.py
python fase2_train.py
python fase3_anova.py
```

> Ordem e scripts podem variar conforme o fluxo já versionado em `src/`; use os `docs/FASE*.md` como referência do que cada fase produz.

## Estrutura

```text
replicacao/
  data/raw/          # dataset nc628 (não versionar se for grande)
  data/processed/    # saídas da Fase 1
  src/               # pipeline Fases 0–3
  results/           # Tabelas 6–8, radar, CSV/JSON
  docs/              # inventário, ADR, notas por fase
```

## Aviso

Este trabalho é uma **réplica acadêmica** para fins de pesquisa. Créditos dos dados e do método original pertencem aos autores citados. Cite os artigos acima (e o repositório `nc628`) ao reutilizar resultados ou o *dataset*.
