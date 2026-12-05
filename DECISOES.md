# Registro de Decisões Técnicas — Previsão de Gravidade de Acidentes PRF (ML + Geo)

Este documento registra o **porquê** das decisões de arquitetura, engenharia de dados, prevenção de *data leakage*, modelagem e MLOps leve deste projeto para defesa em entrevistas técnicas.

---

## 1. Arquitetura Modular, Portabilidade e Governança Git
- **Decisão:** Inicializar o repositório Git (`main`) e criar `.gitignore` + `.env.example` antes de baixar qualquer dado ou instalar pacotes, bloqueando `.venv/`, `data/raw/*`, `data/processed/*.parquet`, `models/*`, `*.joblib`, `*.pkl` e `.env`. Todos os caminhos em `src/` e notebooks usam exclusivamente `pathlib` relativo à raiz do projeto.
- **Por quê:** Garante histórico Git enxuto, portabilidade entre Windows e Linux (incluindo GitHub Actions), proteção absoluta contra vazamento de `HF_TOKEN` e separação clara entre código (GitHub) e artefatos pesados de modelo (Hugging Face Hub).

## 2. Separação Explícita entre Engenharia (`src/`), Exploração (`notebooks/`) e Artefatos (`models/`, `reports/figures/`)
- **Decisão:** Encapsular ingestão (`download_data.py`), limpeza/features (`features.py`), treino/avaliação (`train.py`) e integração Hub (`hf_hub.py`) em módulos Python reutilizáveis e testáveis via `pytest`, deixando `01_eda.ipynb` e `02_model.ipynb` focados em auditoria visual, storytelling e interpretação de negócio.
- **Por quê:** Evita o anti-padrão de "código preso em notebook" e permite validar automaticamente todas as regras contra *data leakage* no CI.

## 3. Definição do Target e Estratégia Anti-*Data Leakage*
- **Decisão:** Definir `acidente_grave = 1` quando `mortos > 0 OR feridos_graves > 0` (alta severidade clínica, securitária e logística), removendo **todas** as variáveis pós-desfecho (`mortos`, `feridos_graves`, `feridos_leves`, `feridos`, `ilesos`, `ignorados`, `pessoas`, `classificacao_acidente` e `causa_acidente`), utilizando split **temporal (*out-of-time*)** (anos iniciais para treino/validação, último ano para teste final) e encapsulando pré-processamento e balanceamento dentro de `Pipeline`/`ImbPipeline`.
- **Por quê:** Em problemas reais de risco rodoviário, usar contagens de vítimas ou split puramente aleatório infla artificialmente as métricas e quebra em produção. Avaliar no ano futuro simula o uso real do modelo em operação.

## 4. Ingestão Resiliente, Streaming e Proveniência (`src/download_data.py`)
- **Decisão:** Descobrir dinamicamente os links oficiais na página do portal `gov.br/prf` (*Acidentes Agrupados por Ocorrência*), baixar os ZIPs em streaming (blocos de 1 MiB) com escrita atômica (`.part` → extração CSV → rename), usar `truststore` para validar TLS via repositório nativo do Windows e registrar SHA-256 em `data/raw/metadata_coleta.json`.
- **Por quê:** Os IDs de arquivos no Google Drive da PRF mudam quando há retificações mensais; a descoberta dinâmica evita quebras por URL obsoleta, enquanto a escrita atômica previne CSVs corrompidos por queda de rede. Recorte coletado: **2023 (`67.766`), 2024 (`73.202`) e 2025 (`72.529`) = `213.497` ocorrências** (`62,28 MB` brutos).

## 5. Limpeza, Engenharia de Atributos e Camada Silver em Parquet ZSTD (`src/features.py`)
- **Decisão:** Corrigir vírgulas decimais brasileiras (`km`, `latitude`, `longitude`) em arquivos `latin1` separados por `;`, auditar coordenadas no bounding box do Brasil (`100%` válidas nos 3 anos), decompor a coluna multi-rótulo `tracado_via` (ex.: `"Curva;Declive"`) em flags estruturais (`tem_curva`, `tem_declive`, `tem_intersecao`, `tem_ponte_viaduto`, `n_tracados`), codificar hora/mês de forma cíclica (`sin`/`cos`) e exportar em **Parquet ZSTD (`6,10 MB`, redução de `-90,2%` sem perder uma única ocorrência)**.
- **Prevenção de leakage em encoding:** O agrupamento de rodovias raras (`br_str`) não é feito globalmente no ETL; ele ocorre via `OneHotEncoder(min_frequency=0.003, handle_unknown='infrequent_if_exist')` **estritamente dentro do Pipeline ajustado no treino**.

## 6. Split Temporal *Out-of-Time* e Comparação de Desbalanceamento (`src/train.py`)
- **Decisão:** Dividir cronologicamente em **Treino (`2023-01` a `2024-08`, `115.584` casos)**, **Validação/Calibração (`2024-09` a `2024-12`, `25.384` casos)** e **Teste *Out-of-Time* (`2025` completo, `72.529` casos)**, comparando `LogisticRegression`, `XGBoost (scale_pos_weight)`, `LightGBM (class_weight='balanced')` e `LightGBM + RandomUnderSampler` (dentro de `ImbPipeline`).
- **Achado empírico:** Árvores com ponderação de custo (**`XGBoost` PR-AUC Val `0,5281` / OOT `0,5157` / ROC-AUC `0,7118`**; **`LightGBM` OOT `0,5162`**) superaram tanto o baseline linear (`0,5015`) quanto o *undersampling* (`0,5094`). Descartar exemplos majoritários em `N = 115k` reduziu a capacidade de aprender interações geográficas/viárias.

## 7. Calibração Isotônica e Ajuste de Limiar Orientado ao Negócio
- **Decisão:** Ajustar **Calibração Isotônica** e dois limiares operacionais **exclusivamente na validação temporal (`set–dez/2024`)**, sem olhar o ano de teste (`2025`).
- **Por quê:** `scale_pos_weight` melhora o ranking (PR-AUC), mas distorce as probabilidades brutas para cima (`ECE bruto = 0,1782`, `Brier = 0,2090`). Após calibração isotônica, o **ECE caiu `96,3%` (`0,0066`)** e o **Brier caiu `16,0%` (`0,1755`)** no ano futuro 2025. O ajuste do limiar de `0,2596` (F1-ótimo, Recall `65,7%`) para `0,2304` (Alto Recall `75,4%`) reduz os falsos negativos em **`28,1%` (`+1.974` acidentes graves detectados)**.

## 8. Explicabilidade SHAP e Hospedagem no Hugging Face Hub (`src/hf_hub.py`)
- **Decisão:** Usar `shap.TreeExplainer` sobre o `XGBoost` campeão para explicabilidade global (Top 15 fatores) e local (casos reais VP e VN de 2025), e manter `models/best_model.joblib` (`0,32 MB`) fora do Git com upload/download automatizado via `huggingface_hub` e `HF_TOKEN` em `.env`.
- **Por quê:** Garante auditabilidade regulatória (seguros/operação viária) e mantém o repositório Git limpo e leve.

## 9. Garantia de Qualidade com Base Sintética e CI (`tests/test_pipeline.py` + `ci.yml`)
- **Decisão:** Validar portabilidade (`pathlib`), ausência de *data leakage*, ETL DuckDB, treino/calibração/SHAP, serialização `.joblib` e proteção de `HF_TOKEN` via `pytest` sobre uma mini-base sintética em `tmp_path`, executada automaticamente no GitHub Actions em Python 3.11.
- **Por quê:** Roda em segundos no CI sem depender de downloads externos de 62 MB e impede regressões silenciosas de vazamento ou credenciais.

