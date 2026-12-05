# Relatório de Entrega — Projeto 2 (`prf-gravidade-acidentes-ml`)

**Data de conclusão:** 05/12/2026  
**Local do projeto:** `C:\Users\conta\Downloads\Estudos\prf-gravidade-acidentes-ml`  
**Branch local:** `main` (nenhum `git push` ou upload externo executado, conforme regra solicitada)

---

## 1. Resumo da Execução por Papel

### Papel 1 — Arquiteto de Dados e ML (`commit 4bb0723`)
- Criada a estrutura completa do repositório (`.github/workflows/`, `data/raw/`, `data/processed/`, `models/`, `notebooks/`, `reports/figures/`, `src/`, `tests/`).
- Criados `.gitignore` (bloqueando `.venv/`, `.env`, `data/raw/*`, `data/processed/*.parquet`, `models/*`, `*.joblib`, `*.pkl`, `*.zip`) e `.env.example` (`HF_TOKEN`, `HF_REPO_ID`).
- Escrito `PLANO_EXECUCAO.md` com as 5 etapas, 3 perguntas de negócio, definição do target (`acidente_grave`) e matriz rigorosa anti-*data leakage*.
- Repositório Git inicializado na branch `main` e validado com `git check-ignore -v` **antes** de instalar bibliotecas ou baixar dados.

### Papel 2 — Engenheiro de Dados e Cientista de ML (`commits d53348a`, `35a2690`, `184b825`)
- Criado ambiente virtual `.venv` isolado com **Python 3.11.8** e kernel dedicado **`prf-venv`** (`--sys-prefix`).
- Instaladas e fixadas no `requirements.txt` as **20 dependências diretas** (`requests`, `truststore`, `pyarrow`, `duckdb`, `pandas`, `numpy`, `scikit-learn`, `imbalanced-learn`, `xgboost`, `lightgbm`, `shap`, `folium`, `plotly`, `matplotlib`, `seaborn`, `joblib`, `huggingface-hub`, `ipykernel`, `jupyter`, `pytest`).
- **Ingestão portátil (`src/download_data.py`):** descobriu dinamicamente os 20 anos oficiais no portal `gov.br/prf` e baixou **2023 (`67.766`), 2024 (`73.202`) e 2025 (`72.529`) = `213.497` ocorrências** (`62,28 MB` em CSVs extraídos dos ZIPs oficiais), registrando SHA-256 e URLs em `data/raw/metadata_coleta.json`.
- **Feature engineering e SQL analítico (`src/features.py` + `notebooks/01_eda.ipynb`):**
  - Camada Silver salva em `data/processed/prf_acidentes_limpo.parquet` (**`6,10 MB` em Parquet ZSTD — redução de `-90,2%` mantendo 100% dos registros únicos**).
  - Decimais brasileiros (`,`), coordenadas auditadas no bounding box do Brasil (`100%` válidas), decomposição multi-rótulo de `tracado_via` (`tem_curva`, `tem_declive`, `tem_intersecao`, `tem_ponte_viaduto`, `n_tracados`) e variáveis cíclicas (`hora_sin/cos`, `mes_sin/cos`).
  - Gerados o mapa interativo **Folium** (`reports/mapa_pontos_criticos_prf.html`, `481,5 KB`) e as **Figuras 01 a 03** (`300 DPI`), inspecionadas visualmente.
- **Modelagem, calibração, SHAP e HF Hub (`src/train.py`, `src/hf_hub.py`, `notebooks/02_model.ipynb`):**
  - Split temporal *out-of-time*: Treino (`2023–ago/2024`, `115.584`), Validação/Calibração (`set–dez/2024`, `25.384`) e Teste OOT (`2025`, `72.529`).
  - Zero *data leakage*: `LEAKAGE_COLUMNS` bloqueadas programaticamente via `assert_no_leakage()`; pré-processamento e `RandomUnderSampler` encapsulados em `Pipeline`/`ImbPipeline`.
  - Modelo campeão (`xgboost_weighted`) + calibrador isotônico + limiares serializados em `models/best_model.joblib` (**`0,32 MB`**, ignorado no Git) e métricas em `reports/model_metrics.json`.
  - Geradas as **Figuras 04 a 07** (`300 DPI`: PR/ROC, Calibração + Matrizes de Confusão, SHAP Global e SHAP Local), todas inspecionadas visualmente.

### Papel 3 — QA, Governança e Revisor de Portfólio
- Criada suíte `tests/test_pipeline.py` com mini-base sintética da PRF: **5/5 testes passando em `16,73s`** (portabilidade/segredos, anti-leakage/ETL, DuckDB OLAP, treino/calibração/SHAP/serialização `.joblib`, e validação segura de `HF_TOKEN`).
- Configurado `.github/workflows/ci.yml` executando `pytest -v` em Python 3.11 no `ubuntu-latest`.
- Escrito `README.md` executivo de portfólio com resultados quantificados, tabelas, 7 figuras embarcadas e instruções portáteis de reprodução e upload ao Hugging Face Hub.

---

## 2. Métricas Consolidadas (Teste *Out-of-Time* 2025 — `N = 72.529`, taxa base = `28,25%`)

| Modelo | CV PR-AUC (Treino) | Val PR-AUC (Set–Dez/24) | OOT 2025 PR-AUC | OOT 2025 ROC-AUC | Brier (Bruto → Calib.) | ECE (Bruto → Calib.) | F1 (Limiar Ótimo) | Recall @ Meta 75% (Prec.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_logreg` | 0,5234 | 0,5148 | 0,5015 | 0,7018 | 0,2134 → 0,1778 | 0,1842 → 0,0095 | 0,5018 | 77,28% (36,80%) |
| **`xgboost_weighted` (Campeão)** | **0,5345** | **0,5281** | **0,5157** | **0,7118** | **0,2090 → 0,1755** | **0,1782 → 0,0066** | **0,5090** | **75,37% (38,00%)** |
| `lightgbm_weighted` | 0,5338 | 0,5263 | 0,5162 | 0,7103 | 0,2069 → 0,1757 | 0,1686 → 0,0039 | 0,5079 | 76,66% (37,54%) |
| `lightgbm_rus` (`ImbPipeline`) | 0,5277 | 0,5199 | 0,5094 | 0,7084 | 0,1928 → 0,1761 | 0,1213 → 0,0031 | 0,5056 | 77,34% (37,15%) |

### Principais Achados de Negócio e SHAP
- **Concentração geográfica:** Top 10 BRs somam **`56,16%`** dos acidentes graves (`BR-101` + `BR-116` = `29,15%`); `BR-316` atinge **`46,07%`** de taxa grave; trecho #1 é `BR-101 | SC | km 200–209` (`307` graves, `36` óbitos).
- **Top drivers SHAP (`XGBoost` em 2025):** `Colisão frontal` (`0,195`), `Latitude Norte↔Sul` (`0,190`), `Atropelamento de Pedestre` (`0,167`), `Nº de Veículos` (`0,143`), `Incêndio` (`0,111`, efeito fortemente protetor `-3,5`), `Pista Simples` (`0,092`), `Colisão transversal` (`0,085`), `Hora cíclica` (`0,081`).
- **Ganho de calibração e operação:** Calibração isotônica reduziu o **ECE em `96,3%`** (`0,1782 → 0,0066`). O limiar operacional `0,2304` captura **`15.446` de `20.493` sinistros graves (`75,37%`)**, reduzindo falsos negativos em **`28,1%`** (`7.021 → 5.047`) frente ao limiar F1-ótimo (`0,2596`).

---

## 3. Auditoria de QA e Governança

- **Testes automatizados (`pytest -v`):** **5/5 PASSED** (`16,73s`), com zero erros. *(3 avisos `PendingDeprecationWarning` internos da biblioteca `shap.plots.colors`, sem impacto no pipeline.)*
- **Governança Git (`git ls-files` / `git status`):**
  - `.venv/`, `data/raw/*`, `data/processed/*.parquet`, `models/best_model.joblib` e `.env` **não rastreados** (100% protegidos pelo `.gitignore`).
  - Zero caminhos absolutos `C:\Users` em `src/` (validado por teste unitário).
  - Projeto 1 (`srag-analise-hospitalar-sql`) permaneceu **100% intocado**.

---

## 4. Pendências Manuais (Aguardando suas Credenciais)

1. **Publicar repositório no GitHub (`tiago-kv`):**
   - Criar o repositório vazio `prf-gravidade-acidentes-ml` em https://github.com/new (sem README/.gitignore) e rodar:
     ```powershell
     cd C:\Users\conta\Downloads\Estudos\prf-gravidade-acidentes-ml
     git remote add origin https://github.com/tiago-kv/prf-gravidade-acidentes-ml.git
     git push -u origin main
     ```
2. **Publicar o modelo `models/best_model.joblib` (`0,32 MB`) no Hugging Face Hub:**
   - Copiar `.env.example` para `.env`, inserir seu `HF_TOKEN` (permissão *Write*) e rodar:
     ```powershell
     .\.venv\Scripts\python.exe -m src.hf_hub upload
     ```
