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
