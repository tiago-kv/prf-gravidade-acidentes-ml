"""Limpeza, engenharia de atributos sem data leakage e consultas OLAP DuckDB (PRF).

Lê os CSVs oficiais da PRF (``data/raw/datatran*.csv``, separador ``;``,
encoding ``latin1``, decimais com vírgula), aplica auditoria explícita de
qualidade, constrói features estruturais/temporais/geográficas 100% livres de
vazamento pós-sinistro e persiste a camada tratada em Parquet ZSTD em
``data/processed/prf_acidentes_limpo.parquet``.

Uso:
    python -m src.features
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.config import (
    BR_LAT_MAX,
    BR_LAT_MIN,
    BR_LON_MAX,
    BR_LON_MIN,
    LEAKAGE_COLUMNS,
    MODEL_FEATURES,
    PROCESSED_DATA_DIR,
    PROCESSED_PARQUET_PATH,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    TARGET_COLUMN,
    UF_TO_REGIAO,
)


def _parse_br_float(series: pd.Series) -> pd.Series:
    """Converte strings numéricas no padrão brasileiro (vírgula decimal) para float."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype(str).str.strip().str.replace(",", ".", regex=False)
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "NA": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def _clean_text(series: pd.Series, default: str = "Não informado") -> pd.Series:
    s = series.fillna(default).astype(str).str.strip()
    return s.replace({"": default, "nan": default, "None": default, "(null)": default})


def engineer_prf_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Aplica limpeza determinística e engenharia de features em um DataFrame PRF bruto.

    Regra anti-leakage: nenhuma estatística dependente de distribuição (médias,
    encodings de frequência ou resampling) é calculada aqui — essas transformações
    ficam encapsuladas exclusivamente no Pipeline de treino em ``src/train.py``.
    """
    df = df_raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    # Deduplicação por id (se presente)
    if "id" in df.columns:
        df = df.drop_duplicates(subset=["id"]).reset_index(drop=True)

    # Datas e componentes temporais
    dt = pd.to_datetime(df["data_inversa"], errors="coerce")
    df["data_acidente"] = dt.dt.date
    df["ano"] = dt.dt.year.astype("Int32")
    df["mes"] = dt.dt.month.astype("Int32")
    df["ano_mes"] = dt.dt.strftime("%Y-%m")

    hora_parsed = pd.to_datetime(df["horario"].astype(str).str.strip(), format="%H:%M:%S", errors="coerce")
    hora_decimal = hora_parsed.dt.hour + (hora_parsed.dt.minute / 60.0)
    df["hora"] = hora_parsed.dt.hour.astype("Int32")
    df["hora_sin"] = np.sin(2.0 * np.pi * hora_decimal / 24.0)
    df["hora_cos"] = np.cos(2.0 * np.pi * hora_decimal / 24.0)
    df["mes_sin"] = np.sin(2.0 * np.pi * df["mes"].astype(float) / 12.0)
    df["mes_cos"] = np.cos(2.0 * np.pi * df["mes"].astype(float) / 12.0)

    df["dia_semana"] = _clean_text(df["dia_semana"]).str.lower()
    df["fim_de_semana"] = df["dia_semana"].isin(["sábado", "sabado", "domingo"]).astype("int8")

    # Fase do dia e indicador noturno
    df["fase_dia"] = _clean_text(df["fase_dia"])
    df["periodo_noturno"] = (
        df["fase_dia"].str.lower().str.contains("noite|anoitecer", regex=True).astype("int8")
    )

    # Geografia e rodovia
    df["uf"] = _clean_text(df["uf"], default="NI").str.upper()
    df["regiao"] = df["uf"].map(UF_TO_REGIAO).fillna("Não informada")

    br_num = pd.to_numeric(df["br"], errors="coerce")
    df["flag_br_valida"] = br_num.notna() & (br_num > 0)
    df["br_str"] = np.where(
        df["flag_br_valida"],
        "BR-" + br_num.fillna(0).astype(int).astype(str).str.zfill(3),
        "BR-NI",
    )

    df["km"] = _parse_br_float(df["km"])
    df.loc[(df["km"] < 0) | (df["km"] > 5000), "km"] = np.nan
    df["faixa_10km"] = np.where(
        df["km"].notna(),
        ((df["km"] // 10) * 10).astype("Int64").astype(str)
        + "-"
        + (((df["km"] // 10) * 10 + 9)).astype("Int64").astype(str),
        "NI",
    )
    df["trecho_critico"] = df["br_str"] + " | " + df["uf"] + " | km " + df["faixa_10km"]

    # Coordenadas com auditoria de bounding box do Brasil
    lat = _parse_br_float(df["latitude"])
    lon = _parse_br_float(df["longitude"])
    coord_ok = (
        lat.between(BR_LAT_MIN, BR_LAT_MAX)
        & lon.between(BR_LON_MIN, BR_LON_MAX)
    )
    df["flag_coord_valida"] = coord_ok
    df["latitude_limpa"] = np.where(coord_ok, lat, np.nan)
    df["longitude_limpa"] = np.where(coord_ok, lon, np.nan)

    # Decomposição estrutural da coluna multi-rótulo tracado_via (ex.: 'Curva;Declive')
    tracado = _clean_text(df["tracado_via"], default="Não Informado")
    tracado_low = tracado.str.lower()
    df["tracado_via"] = tracado
    df["tem_curva"] = tracado_low.str.contains("curva", regex=False).astype("int8")
    df["tem_declive"] = tracado_low.str.contains("declive|aclive", regex=True).astype("int8")
    df["tem_intersecao"] = tracado_low.str.contains(
        "interse|retorno|rotat|cruzamento", regex=True
    ).astype("int8")
    df["tem_ponte_viaduto"] = tracado_low.str.contains(
        "ponte|viaduto|túnel|tunel", regex=True
    ).astype("int8")
    df["n_tracados"] = (
        tracado.str.count(";").add(1).where(tracado_low != "não informado", 0).astype("int8")
    )

    # Demais variáveis categóricas estruturais/cenário
    for col in (
        "sentido_via",
        "condicao_metereologica",
        "tipo_pista",
        "uso_solo",
        "tipo_acidente",
    ):
        df[col] = _clean_text(df[col])

    df["veiculos"] = pd.to_numeric(df["veiculos"], errors="coerce").clip(lower=1, upper=30)

    # Colunas de auditoria/EDA (NUNCA entram em MODEL_FEATURES!)
    df["mortos"] = pd.to_numeric(df["mortos"], errors="coerce").fillna(0).astype("int32")
    df["feridos_graves"] = (
        pd.to_numeric(df["feridos_graves"], errors="coerce").fillna(0).astype("int32")
    )
    df["feridos_leves"] = (
        pd.to_numeric(df["feridos_leves"], errors="coerce").fillna(0).astype("int32")
    )
    df["ilesos"] = pd.to_numeric(df["ilesos"], errors="coerce").fillna(0).astype("int32")
    df["causa_acidente"] = _clean_text(df.get("causa_acidente", pd.Series(dtype=str)))
    df["classificacao_acidente"] = _clean_text(
        df.get("classificacao_acidente", pd.Series(dtype=str))
    )

    # Target binário operacional: acidente grave/fatal (mortos > 0 OR feridos_graves > 0)
    df[TARGET_COLUMN] = ((df["mortos"] > 0) | (df["feridos_graves"] > 0)).astype("int8")
    df["acidente_fatal"] = (df["mortos"] > 0).astype("int8")

    # Garantia programática contra data leakage na lista de features do modelo
    leak_overlap = set(MODEL_FEATURES) & set(LEAKAGE_COLUMNS)
    if leak_overlap:
        raise AssertionError(f"Data leakage detectado em MODEL_FEATURES: {leak_overlap}")

    keep_cols = [
        "data_acidente",
        "ano",
        "mes",
        "ano_mes",
        "hora",
        "faixa_10km",
        "trecho_critico",
        "flag_br_valida",
        "flag_coord_valida",
        *MODEL_FEATURES,
        "tracado_via",
        "causa_acidente",
        "classificacao_acidente",
        "mortos",
        "feridos_graves",
        "feridos_leves",
        "ilesos",
        "acidente_fatal",
        TARGET_COLUMN,
    ]
    return df[keep_cols]


def build_processed_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    output_path: Path = PROCESSED_PARQUET_PATH,
) -> Path:
    """Lê todos os CSVs ``datatran*.csv`` de ``data/raw/``, limpa e salva em Parquet ZSTD."""
    csv_files = sorted(raw_dir.glob("datatran*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"Nenhum arquivo datatran*.csv encontrado em {raw_dir}. "
            "Execute 'python -m src.download_data' primeiro."
        )

    frames = [
        pd.read_csv(path, sep=";", encoding="latin1", low_memory=False)
        for path in csv_files
    ]
    raw_concat = pd.concat(frames, ignore_index=True)
    processed = engineer_prf_dataframe(raw_concat)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    processed.to_parquet(output_path, index=False, compression="zstd")
    return output_path


# ---------------------------------------------------------------------------
# Consultas SQL Analíticas via DuckDB (CTEs + WINDOW FUNCTIONS)
# ---------------------------------------------------------------------------


def get_connection() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(database=":memory:")


def query_audit_summary(
    con: duckdb.DuckDBPyConnection,
    processed_path: Path = PROCESSED_PARQUET_PATH,
) -> pd.DataFrame:
    """Resumo anual de volume, gravidade, letalidade e integridade geográfica."""
    p = processed_path.as_posix()
    sql = f"""
    SELECT
        ano,
        COUNT(*) AS total_acidentes,
        SUM(acidente_grave) AS acidentes_graves,
        ROUND(100.0 * AVG(acidente_grave), 2) AS taxa_grave_pct,
        SUM(acidente_fatal) AS acidentes_fatais,
        ROUND(100.0 * AVG(acidente_fatal), 2) AS taxa_fatal_pct,
        SUM(mortos) AS total_mortos,
        SUM(feridos_graves) AS total_feridos_graves,
        ROUND(100.0 * AVG(CASE WHEN flag_coord_valida THEN 1.0 ELSE 0.0 END), 2) AS pct_coord_valida,
        ROUND(100.0 * AVG(CASE WHEN flag_br_valida THEN 1.0 ELSE 0.0 END), 2) AS pct_br_valida
    FROM read_parquet('{p}')
    GROUP BY ano
    ORDER BY ano;
    """
    return con.execute(sql).df()


def query_top_critical_segments(
    con: duckdb.DuckDBPyConnection,
    processed_path: Path = PROCESSED_PARQUET_PATH,
    top_n: int = 25,
) -> pd.DataFrame:
    """Identifica os trechos críticos de 10 km com maior concentração de acidentes graves."""
    p = processed_path.as_posix()
    sql = f"""
    WITH trechos AS (
        SELECT
            trecho_critico,
            br_str,
            uf,
            regiao,
            faixa_10km,
            COUNT(*) AS total_acidentes,
            SUM(acidente_grave) AS acidentes_graves,
            SUM(acidente_fatal) AS acidentes_fatais,
            SUM(mortos) AS total_mortos,
            SUM(feridos_graves) AS total_feridos_graves,
            ROUND(100.0 * AVG(acidente_grave), 2) AS taxa_grave_pct,
            MEDIAN(latitude_limpa) FILTER (WHERE flag_coord_valida) AS lat_mediana,
            MEDIAN(longitude_limpa) FILTER (WHERE flag_coord_valida) AS lon_mediana
        FROM read_parquet('{p}')
        WHERE flag_br_valida AND faixa_10km <> 'NI'
        GROUP BY trecho_critico, br_str, uf, regiao, faixa_10km
        HAVING COUNT(*) >= 50
    )
    SELECT
        DENSE_RANK() OVER (ORDER BY acidentes_graves DESC, total_mortos DESC) AS rank_critico,
        *,
        ROUND(100.0 * acidentes_graves / SUM(acidentes_graves) OVER (), 3) AS share_graves_pct
    FROM trechos
    ORDER BY acidentes_graves DESC, total_mortos DESC
    LIMIT {int(top_n)};
    """
    return con.execute(sql).df()


def query_br_pareto(
    con: duckdb.DuckDBPyConnection,
    processed_path: Path = PROCESSED_PARQUET_PATH,
    top_n: int = 15,
) -> pd.DataFrame:
    """Ranking das BRs com participação acumulada (Pareto) via WINDOW FUNCTION."""
    p = processed_path.as_posix()
    sql = f"""
    WITH por_br AS (
        SELECT
            br_str,
            COUNT(*) AS total_acidentes,
            SUM(acidente_grave) AS acidentes_graves,
            SUM(mortos) AS total_mortos,
            ROUND(100.0 * AVG(acidente_grave), 2) AS taxa_grave_pct
        FROM read_parquet('{p}')
        WHERE flag_br_valida
        GROUP BY br_str
    ),
    com_pareto AS (
        SELECT
            br_str,
            total_acidentes,
            acidentes_graves,
            total_mortos,
            taxa_grave_pct,
            ROUND(100.0 * acidentes_graves / SUM(acidentes_graves) OVER (), 2) AS share_graves_pct,
            ROUND(
                100.0 * SUM(acidentes_graves) OVER (
                    ORDER BY acidentes_graves DESC
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) / SUM(acidentes_graves) OVER (),
                2
            ) AS pareto_acumulado_pct
        FROM por_br
    )
    SELECT * FROM com_pareto
    ORDER BY acidentes_graves DESC
    LIMIT {int(top_n)};
    """
    return con.execute(sql).df()


def query_hourly_weekday_risk(
    con: duckdb.DuckDBPyConnection,
    processed_path: Path = PROCESSED_PARQUET_PATH,
) -> pd.DataFrame:
    """Matriz Dia da Semana × Hora do Dia com taxa de gravidade e desvio frente à média."""
    p = processed_path.as_posix()
    sql = f"""
    WITH base AS (
        SELECT
            dia_semana,
            hora,
            COUNT(*) AS total_acidentes,
            SUM(acidente_grave) AS acidentes_graves,
            ROUND(100.0 * AVG(acidente_grave), 2) AS taxa_grave_pct
        FROM read_parquet('{p}')
        WHERE hora IS NOT NULL
        GROUP BY dia_semana, hora
    )
    SELECT
        *,
        ROUND(
            taxa_grave_pct - (100.0 * SUM(acidentes_graves) OVER () / SUM(total_acidentes) OVER ()),
            2
        ) AS desvio_pp_media
    FROM base
    ORDER BY dia_semana, hora;
    """
    return con.execute(sql).df()


if __name__ == "__main__":
    out = build_processed_dataset()
    size_mb = out.stat().st_size / 1e6
    print(f"Base limpa PRF gerada: {out.relative_to(PROJECT_ROOT).as_posix()} ({size_mb:.2f} MB)")
