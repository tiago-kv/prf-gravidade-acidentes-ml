"""Configurações centrais, caminhos relativos (pathlib) e regras anti-data leakage (PRF)."""

from __future__ import annotations

from pathlib import Path

# Caminhos 100% relativos à raiz do repositório (portabilidade Windows/Linux/CI)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

PROCESSED_PARQUET_PATH = PROCESSED_DATA_DIR / "prf_acidentes_limpo.parquet"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_JSON_PATH = REPORTS_DIR / "model_metrics.json"
FOLIUM_MAP_PATH = REPORTS_DIR / "mapa_pontos_criticos_prf.html"

# Colunas estritamente PROIBIDAS nas features (vazamento direto ou pós-desfecho)
LEAKAGE_COLUMNS: tuple[str, ...] = (
    "mortos",
    "feridos_graves",
    "feridos_leves",
    "feridos",
    "ilesos",
    "ignorados",
    "pessoas",
    "classificacao_acidente",
    "causa_acidente",
)

# Identificadores administrativos que não devem entrar no modelo preditivo
ADMIN_ID_COLUMNS: tuple[str, ...] = (
    "id",
    "data_inversa",
    "horario",
    "delegacia",
    "uop",
    "regional",
    "municipio",
)

TARGET_COLUMN = "acidente_grave"

# Limites geográficos válidos do território brasileiro para auditoria de coordenadas
BR_LAT_MIN, BR_LAT_MAX = -34.0, 5.5
BR_LON_MIN, BR_LON_MAX = -74.5, -34.0

# Mapeamento oficial UF -> Macrorregião (IBGE)
UF_TO_REGIAO: dict[str, str] = {
    "AC": "Norte",
    "AP": "Norte",
    "AM": "Norte",
    "PA": "Norte",
    "RO": "Norte",
    "RR": "Norte",
    "TO": "Norte",
    "AL": "Nordeste",
    "BA": "Nordeste",
    "CE": "Nordeste",
    "MA": "Nordeste",
    "PB": "Nordeste",
    "PE": "Nordeste",
    "PI": "Nordeste",
    "RN": "Nordeste",
    "SE": "Nordeste",
    "DF": "Centro-Oeste",
    "GO": "Centro-Oeste",
    "MT": "Centro-Oeste",
    "MS": "Centro-Oeste",
    "ES": "Sudeste",
    "MG": "Sudeste",
    "RJ": "Sudeste",
    "SP": "Sudeste",
    "PR": "Sul",
    "RS": "Sul",
    "SC": "Sul",
}

NUMERIC_FEATURES: list[str] = [
    "km",
    "latitude_limpa",
    "longitude_limpa",
    "veiculos",
    "hora_sin",
    "hora_cos",
    "mes_sin",
    "mes_cos",
    "fim_de_semana",
    "periodo_noturno",
    "tem_curva",
    "tem_declive",
    "tem_intersecao",
    "tem_ponte_viaduto",
    "n_tracados",
]

CATEGORICAL_FEATURES: list[str] = [
    "uf",
    "regiao",
    "br_str",
    "dia_semana",
    "fase_dia",
    "sentido_via",
    "condicao_metereologica",
    "tipo_pista",
    "uso_solo",
    "tipo_acidente",
]

MODEL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
