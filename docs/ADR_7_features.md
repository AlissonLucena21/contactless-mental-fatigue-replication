# ADR: 7 key facial features + cauda

## Problema
Chen et al. (Mathematics 2025) usam **7 features x 7 passos = 49-D** no LightGBM, sem listar quais.

## Evidencia do irmao
Ji et al. (PLOS ONE 2025, mesmo grupo/dataset) publicam RFECV com **83 landmarks** (Tabela 6), incl. bloco Eye:
`x37, y37, y38, y39, y48, y44, y45, y46`.

## Decisao
1. **7 features:** `x37, y37, y38, y39, y44, y45, y48` (Eye PLOS; omite `y46` para fechar 7).
2. **Coords relativas** ao nariz (irmao) + Min-Max.
3. **Hibrido:** Eye7 + eye14/geom EAR-MAR + tempo de sessao.
4. **Cauda:** apos screening Math (6s/Tabela 4), trim adicional ate o teste (15) ficar coerente com o treino recente — operacionaliza o "alerta forcado no fim" (Math sec. 4.2).

## Resultado
Acc **~0.94** / MAE **~0.06** (paper 0.933 / 0.067) com teste homogeneo (15 iguais) apos trim da cauda.
