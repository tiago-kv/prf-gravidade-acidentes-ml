# Plano de Execução — Previsão de Gravidade de Acidentes em Rodovias Federais (PRF)

## 1. Contexto de Negócio (Logística, Seguros e Segurança Viária)
Acidentes graves (com feridos graves ou óbitos) em rodovias federais concentram o maior impacto humano, indenizatório (seguros auto/carga/DPVAT) e operacional (bloqueio de corredores logísticos, atrasos de frete e acionamento de resgate). Prever a probabilidade de um acidente ser **grave/fatal** a partir de fatores **estruturais, temporais, climáticos e geográficos** — somado ao mapeamento de trechos críticos (BR + km) — permite:
- **Seguradoras e frotas logísticas:** precificação de risco por rota/horário, roteirização preventiva e alertas a motoristas em janelas críticas;
- **Gestão viária e resgate (PRF/concessionárias):** alocação dinâmica de viaturas, fiscalização focalizada e pré-posicionamento de equipes de trauma nos trechos e horários de maior risco.

---

## 2. Três Perguntas de Negócio
1. **Q1 — Onde e quando o risco é crítico?** Quais rodovias federais (`BR`), estados (`UF`), trechos quilométricos (`km`), dias da semana e horários concentram a maior densidade de acidentes graves/fatais?
2. **Q2 — Quais fatores estruturais e ambientais mais elevam a gravidade?** Como características da via (`tipo_pista`, `tracado_via`, `uso_solo`, `sentido_via`), luminosidade (`fase_dia`), clima (`condicao_metereologica`) e dinâmica inicial do sinistro (`tipo_acidente`) afetam a probabilidade de gravidade — quantificados via **SHAP global e local**?
3. **Q3 — Qual modelo entrega melhor equilíbrio operacional entre Precision, Recall e Calibração?** Entre Baseline linear (`LogisticRegression`), `XGBoost` e `LightGBM` (com tratamento rigoroso de desbalanceamento sem *data leakage*), qual maximiza **PR-AUC** e permite ajustar o limiar de decisão conforme o custo de falso negativo vs falso positivo?

---

## 3. Fonte Pública, Recorte Temporal e Definição do Target

- **Fonte oficial:** Polícia Rodoviária Federal (PRF) — Dados Abertos (*Acidentes Agrupados por Ocorrência / DATATRAN*, portal `gov.br/prf`).
- **Recorte temporal:** 3 anos consecutivos recentes (**2023, 2024 e 2025** — ou **2022–2024** caso 2025 esteja incompleto na coleta), garantindo volume robusto (~200 mil ocorrências) e validação temporal realista (*out-of-time*).
- **Definição do Target Binário (`acidente_grave`):**
  - Na base oficial da PRF, `classificacao_acidente` possui 3 categorias principais: *Sem Vítimas*, *Com Vítimas Feridas* e *Com Vítimas Fatais*, além das contagens `mortos` e `feridos_graves`.
  - **Target operacional (`y = 1`, Acidente Grave/Fatal):** `(mortos > 0) OR (feridos_graves > 0)` — captura **tanto acidentes fatais quanto com feridos graves** (alta severidade clínica, securitária e operacional), formando uma classe minoritária realista (~25–30%, ou ~7–8% se restrito apenas a fatais; auditaremos a proporção exata na EDA e documentaremos o trade-off em `DECISOES.md`).
  - **Classe negativa (`y = 0`):** acidentes sem vítimas ou apenas com feridos leves (`mortos == 0 AND feridos_graves == 0`).

---

## 4. Estratégia Rigorosa Contra *Data Leakage*

Em dados de sinistros da PRF, o erro mais comum em projetos de portfólio é incluir colunas preenchidas **após o desfecho do acidente** que entregam a resposta ao modelo:

| Categoria | Colunas | Decisão | Justificativa |
|---|---|---|---|
| **Vazamento direto do target (PROIBIDO)** | `mortos`, `feridos_graves`, `feridos_leves`, `feridos`, `ilesos`, `ignorados`, `classificacao_acidente`, `pessoas` | **Removidas das features** | Derivam diretamente da contagem de vítimas pós-sinistro; incluí-las geraria AUC artificial ~1.0 inútil em produção. |
| **Identificadores / alta cardinalidade administrativa** | `id`, `data_inversa` (raw), `delegacia`, `uop`, `regional` | **Removidas** (`data_inversa` convertida apenas em mês/dia/trimestre) | Evita memorização de IDs e vazamento administrativo. |
| **Coluna limítrofe auditada (`causa_acidente`)** | `causa_acidente` | **Removida do modelo preditivo principal** (mantida apenas na EDA descritiva) | A causa provável é atribuída pelo policial após perícia/relato no local e frequentemente correlaciona com a gravidade já observada. Excluí-la garante um modelo verdadeiramente utilizável em **pré-risco / alerta em tempo real**. |
| **Features legítimas (estruturais, temporais, geográficas e de cenário)** | `uf`, `br`, `km`, `municipio` (frequência/agregação fitada só no treino), `dia_semana`, `horario` (hora cíclica sin/cos + período), `mes` (sin/cos), `fase_dia`, `sentido_via`, `condicao_metereologica`, `tipo_pista`, `tracado_via`, `uso_solo`, `latitude`, `longitude`, `tipo_acidente`, `veiculos` | **Mantidas no Pipeline** (com transformadores ajustados **exclusivamente no treino**) | Disponíveis no despacho/roteirização ou no primeiro relato do sinistro. |
| **Vazamento em pré-processamento e desbalanceamento** | `OneHotEncoder`, `OrdinalEncoder`/`TargetEncoder`, `SimpleImputer`, `StandardScaler`, `SMOTE` / `RandomUnderSampler` | **Encapsulados em `Pipeline` / `ImbPipeline`** + **split temporal (Treino = anos iniciais, Teste = último ano)** | Resampling e encoders ajustados **somente dentro dos folds de treino**; validação e teste permanecem com a distribuição real intacta. |

---

## 5. Etapas e Critérios de Aceite

| Etapa | Papel | Entregáveis | Critério de Aceite |
|---|---|---|---|
| **Etapa 1** | Arquiteto de Dados e ML | Estrutura de pastas, `.gitignore`, `.env.example`, `PLANO_EXECUCAO.md`, `DECISOES.md`, `git init` (`main`) + Commit 1 | `git check-ignore` bloqueia `.venv/`, `data/raw/*`, `data/processed/*.parquet`, `models/*`, `.env`; working tree limpo. |
| **Etapa 2** | Engenheiro de Dados | `.venv` Python 3.11 + kernel `prf-venv`, pacotes instalados e fixados no `requirements.txt`, `src/config.py`, `src/download_data.py`, coleta em `data/raw/` | Arquivos oficiais da PRF baixados com SHA-256 em `data/raw/metadata_coleta.json` e validados com DuckDB. |
| **Etapa 3** | Engenheiro / Analista | `src/features.py` (DuckDB/Pandas sem leakage), `notebooks/01_eda.ipynb` executado, base limpa em `data/processed/`, mapas Folium + figuras executivas em `reports/figures/` | Notebook executado sem erros no kernel `prf-venv`, gráficos inspecionados visualmente, base limpa validada e fora do Git. |
| **Etapa 4** | Cientista de ML | `src/train.py`, `src/hf_hub.py`, `notebooks/02_model.ipynb` executado: Baseline vs XGBoost vs LightGBM, tratamento de desbalanceamento sem leakage, calibração, matriz de confusão, PR-AUC/ROC-AUC, SHAP global+local | Modelo campeão salvo em `models/` (ignorado no Git), métricas reproduzíveis, SHAP e curvas de calibração/PR-AUC salvas em `reports/figures/`. |
| **Etapa 5** | QA e Revisor | `tests/test_pipeline.py` (base sintética), `.github/workflows/ci.yml`, `README.md` executivo, commits semânticos e `RELATORIO_ENTREGA.md` | `pytest -v` 100% verde sem warnings; `git ls-files` confirma zero dados/modelos/segredos versionados. |
