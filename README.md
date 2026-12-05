# Previsão de Gravidade de Acidentes em Rodovias Federais (PRF — ML + Mapeamento de Pontos Críticos)

[![CI — Pipeline PRF](https://github.com/tiago-kv/prf-gravidade-acidentes-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/tiago-kv/prf-gravidade-acidentes-ml/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![XGBoost & LightGBM](https://img.shields.io/badge/ML-XGBoost%20%7C%20LightGBM%20%7C%20SHAP-1B4965)
![Dados Públicos](https://img.shields.io/badge/Fonte-PRF%20Dados%20Abertos-006633)
![Hugging Face Hub](https://img.shields.io/badge/Modelos-Hugging%20Face%20Hub-FFD21E?logo=huggingface&logoColor=black)

Projeto de Ciência de Dados e Machine Learning voltado para **Logística, Seguros e Segurança Viária**, utilizando **dados públicos reais da Polícia Rodoviária Federal (PRF — 2023 a 2025, `213.497` ocorrências)** para:
1. Mapear **rodovias e trechos críticos de 10 km** (SQL analítico via **DuckDB** + mapa interativo **Folium**);
2. Prever a **probabilidade calibrada de um acidente ser grave/fatal** (`mortos > 0 OR feridos_graves > 0`, `28,27%` da base) sem *data leakage*, com **validação temporal (*out-of-time* em 2025)**, comparação entre **Baseline Linear, XGBoost, LightGBM e Resampling (`ImbPipeline`)**, **Calibração Isotônica** e explicabilidade **SHAP global e local**.

> **Documentação Técnica & Entrevistas:** consulte [`PLANO_EXECUCAO.md`](PLANO_EXECUCAO.md), [`DECISOES.md`](DECISOES.md) e [`RELATORIO_ENTREGA.md`](RELATORIO_ENTREGA.md).

---

## Resumo Executivo & Impacto de Negócio

| Dimensão | Evidência Quantitativa (PRF 2023–2025) | Aplicação em Logística, Seguros e Operação Viária |
|---|---|---|
| **Q1 — Onde e quando o risco é crítico?** | **Top 10 BRs somam `56,2%`** de todos os acidentes graves (`BR-101` + `BR-116` = `29,2%`). **`BR-316`** atinge **`46,1%`** de gravidade e **`BR-230`** **`37,1%`**. O trecho #1 do país (`BR-101 \| SC \| km 200–209`) registrou `307` graves e `36` óbitos. Madrugadas e fins de semana elevam a severidade acima de **`35%`**. | Permite concentrar fiscalização, alertas de roteirização e tarifação de seguro de carga/auto nos trechos e janelas horárias de maior sinistralidade severa. |
| **Q2 — Quais fatores mais elevam a gravidade (SHAP)?** | **Colisão frontal (`63,4%` graves, SHAP `0,195`)**, **Latitude Norte/Nordeste (`0,190`)**, **Atropelamento de Pedestre (`68,1%` graves, SHAP `0,167`)**, **Nº de veículos (`0,143`)**, **Pista simples (`0,092`)**, **Horário noturno (`0,081`)** e **Área rural (`0,046`)**. Já **Incêndio** derruba o risco (`SHAP -3,5`). | Explicabilidade auditável para precificação regulada em seguradoras e triagem de gravidade em centrais de despacho/resgate. |
| **Q3 — Desempenho Out-of-Time (2025, N = 72.529)** | **`XGBoost (scale_pos_weight)`** venceu na validação (`PR-AUC Val = 0,5281`; **OOT 2025: `PR-AUC = 0,5157` [+82,6% sobre aleatório], `ROC-AUC = 0,7118`, `F1 = 0,5090`**), seguido de perto por `LightGBM (class_weight)` (`PR-AUC = 0,5162`), ambos superando Baseline (`0,5015`) e Undersampling (`0,5094`). | A **Calibração Isotônica** derrubou o erro de calibração (**ECE**) de `0,1782` para **`0,0066` (-96,3%)**. Ajustar o limiar de `0,260` → `0,230` eleva o Recall de `65,7%` para **`75,4%` (`+1.974` acidentes graves detectados, `-28,1%` em falsos negativos)**. |

---

## Principais Resultados Visuais

### 1. Sazonalidade, Estabilidade Temporal e Janela Crítica de Horários
![Sazonalidade mensal e heatmap dia da semana x hora](reports/figures/01_eda_sazonalidade_desbalanceamento.png)

### 2. Curva de Pareto das Rodovias Federais e Top 12 Trechos de 10 km
![Pareto BRs e Top 12 trechos críticos](reports/figures/02_eda_pareto_brs_pontos_criticos.png)

### 3. Mapa Nacional de Corredores Críticos e Severidade por Tipo de Acidente
> **Mapa interativo (zoom + popups + HeatMap):** abra localmente [`reports/mapa_pontos_criticos_prf.html`](reports/mapa_pontos_criticos_prf.html).

![Mapa geoespacial nacional e severidade por tipo de acidente](reports/figures/03_eda_mapa_geoespacial_gravidade.png)

### 4. Comparação de Modelos no Ano Futuro (Out-of-Time 2025)
| Modelo | CV PR-AUC (Treino) | Val PR-AUC (Set–Dez/24) | **OOT 2025 PR-AUC** | **OOT 2025 ROC-AUC** | Brier Bruto → Calibrado | ECE Bruto → Calibrado | F1 (Limiar Ótimo) | Recall @ Meta 75% (Prec.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_logreg` | 0,5234 | 0,5148 | 0,5015 | 0,7018 | 0,2134 → 0,1778 | 0,1842 → 0,0095 | 0,5018 | 77,3% (36,8%) |
| **`xgboost_weighted` (Campeão)** | **0,5345** | **0,5281** | **0,5157** | **0,7118** | **0,2090 → 0,1755** | **0,1782 → 0,0066** | **0,5090** | **75,4% (38,0%)** |
| `lightgbm_weighted` | 0,5338 | 0,5263 | 0,5162 | 0,7103 | 0,2069 → 0,1757 | 0,1686 → 0,0039 | 0,5079 | 76,7% (37,5%) |
| `lightgbm_rus` (`ImbPipeline`) | 0,5277 | 0,5199 | 0,5094 | 0,7084 | 0,1928 → 0,1761 | 0,1213 → 0,0031 | 0,5056 | 77,3% (37,2%) |

![Curvas PR-AUC e ROC-AUC OOT 2025](reports/figures/04_model_pr_roc_comparacao.png)

### 5. Calibração Isotônica e Trade-off nas Matrizes de Confusão
![Calibração isotônica e matrizes de confusão](reports/figures/05_model_calibracao_confusao.png)

### 6. Explicabilidade SHAP (Global e Local — Casos Reais de 2025)
![SHAP global importância e direção do impacto](reports/figures/06_shap_global_importancia.png)

![SHAP local caso de alto risco vs baixo risco](reports/figures/07_shap_local_casos.png)

---

## Governança Anti-*Data Leakage* e Infraestrutura

- **Zero vazamento de alvo:** todas as contagens pós-sinistro (`mortos`, `feridos_graves`, `feridos_leves`, `feridos`, `ilesos`, `ignorados`, `pessoas`, `classificacao_acidente`) e a causa atribuída pós-perícia (`causa_acidente`) são **bloqueadas programaticamente** via `assert_no_leakage()` e validadas no `pytest`.
- **Zero vazamento de pré-processamento/resampling:** `SimpleImputer`, `StandardScaler`, `OneHotEncoder(min_frequency=0.003)` e `RandomUnderSampler` rodam encapsulados em `Pipeline`/`ImbPipeline` exclusivamente dentro do treino.
- **Git limpo + Modelos no Hugging Face Hub:** `data/raw/*`, `data/processed/*.parquet`, `models/*` (`*.joblib`, `*.pkl`) e `.env` são ignorados pelo `.gitignore`. O artefato campeão (`models/best_model.joblib`, `0,32 MB`) é hospedado via `src/hf_hub.py`.

---

## Estrutura do Repositório

```text
prf-gravidade-acidentes-ml/
├── .github/workflows/ci.yml              # CI automático em Python 3.11 (pytest)
├── data/
│   ├── raw/                              # CSVs oficiais PRF (ignorados no Git)
│   └── processed/                        # Camada Silver Parquet ZSTD (ignorada no Git)
├── models/                               # best_model.joblib (ignorado no Git -> HF Hub)
├── notebooks/
│   ├── 01_eda.ipynb                      # Auditoria, Pareto BRs, EDA e mapa Folium
│   └── 02_model.ipynb                    # Modelos, calibração, matriz de confusão e SHAP
├── reports/
│   ├── figures/                          # 7 figuras executivas em 300 DPI
│   ├── mapa_pontos_criticos_prf.html     # Mapa interativo Folium (Top 100 trechos)
│   └── model_metrics.json                # Métricas consolidadas do experimento OOT 2025
├── src/
│   ├── config.py                         # Caminhos relativos (pathlib) e lista anti-leakage
│   ├── download_data.py                  # Coleta dinâmica oficial PRF + streaming + SHA-256
│   ├── features.py                       # Limpeza, feature engineering e DuckDB OLAP
│   ├── train.py                          # Treino, CV, calibração isotônica, SHAP e joblib
│   └── hf_hub.py                         # Upload/download seguro no Hugging Face Hub
├── tests/test_pipeline.py                # Suíte pytest sintética (portabilidade, leakage, ML)
├── .env.example                          # Modelo seguro de variáveis HF_TOKEN / HF_REPO_ID
├── DECISOES.md                           # Registro técnico de decisões para entrevistas
├── PLANO_EXECUCAO.md                     # Escopo, perguntas de negócio e critérios de aceite
├── RELATORIO_ENTREGA.md                  # Relatório consolidado de entrega e QA
└── requirements.txt                      # Dependências diretas fixadas (Python 3.11)
```

---

## Como Reproduzir em Qualquer Computador

### 1. Clonar e configurar o ambiente `.venv` (Python 3.11)
```powershell
git clone https://github.com/tiago-kv/prf-gravidade-acidentes-ml.git
cd prf-gravidade-acidentes-ml
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --use-feature=truststore -r requirements.txt
```
*(No Linux/macOS: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.)*

### 2. Rodar testes automatizados (sem precisar baixar dados)
```bash
pytest -v
```

### 3. Executar o pipeline ponta a ponta (Coleta PRF → Features → Treino/Calibração)
```bash
python -m src.download_data --anos 2023 2024 2025
python -m src.features
python -m src.train
```

### 4. Hospedar ou baixar o modelo `.joblib` no Hugging Face Hub
1. Copie `.env.example` para `.env` (ignorado pelo Git) e preencha `HF_TOKEN` (token com permissão *Write* em https://huggingface.co/settings/tokens) e `HF_REPO_ID=tiago-kv/prf-gravidade-acidentes-ml`.
2. Publique ou baixe o artefato:
```bash
# Publicar models/best_model.joblib + reports/model_metrics.json no Hub
python -m src.hf_hub upload

# Baixar o modelo em outro computador sem precisar retreinar
python -m src.hf_hub download
```

---

## Fonte dos Dados
- **Polícia Rodoviária Federal (PRF) — Dados Abertos:** Boletim de Acidente de Trânsito (BAT) — *Acidentes Agrupados por Ocorrência* (2023, 2024 e 2025), disponível em [gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-da-prf](https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-da-prf).
