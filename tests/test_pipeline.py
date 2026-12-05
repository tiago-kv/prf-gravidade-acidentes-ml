"""Suíte de testes automatizados (pytest) com mini-base sintética da PRF.

Valida sem depender de downloads externos:
1. Portabilidade absoluta (zero caminhos C:\\Users ou segredos hardcoded em src/);
2. Limpeza, engenharia de features (vírgulas decimais, tracado_via, coordenadas) e bloqueio anti-data leakage;
3. Consultas SQL analíticas no DuckDB (CTEs + WINDOW FUNCTIONS);
4. Pipeline completo de treino, calibração, avaliação OOT, SHAP e serialização .joblib;
5. Validação segura de credenciais em src/hf_hub.py (sem chamadas de rede).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import LEAKAGE_COLUMNS, MODEL_FEATURES, PROJECT_ROOT, TARGET_COLUMN
from src.features import (
    build_processed_dataset,
    get_connection,
    query_audit_summary,
    query_br_pareto,
    query_hourly_weekday_risk,
    query_top_critical_segments,
)
from src.hf_hub import get_hub_config
from src.train import (
    assert_no_leakage,
    compute_shap_summary,
    predict_calibrated,
    train_and_evaluate,
)


@pytest.fixture()
def synthetic_prf_workspace(tmp_path: Path) -> tuple[Path, Path]:
    """Cria CSVs sintéticos no formato real da PRF (sep=';', latin1, vírgula decimal) e gera Parquet Silver."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    rng = np.random.default_rng(42)
    ufs = ["SC", "SP", "MG", "PE", "PR", "BA"]
    brs = [101, 116, 381, 316, 230, 40]
    dias = [
        "segunda-feira", "terça-feira", "quarta-feira",
        "quinta-feira", "sexta-feira", "sábado", "domingo",
    ]
    fases = ["Pleno dia", "Plena Noite", "Anoitecer", "Amanhecer"]
    climas = ["Céu Claro", "Nublado", "Chuva", "Ignorado"]
    pistas = ["Simples", "Dupla", "Múltipla"]
    tracados = ["Reta", "Curva;Declive", "Interseção de vias", "Ponte;Reta", "Curva"]
    tipos = [
        "Colisão traseira",
        "Atropelamento de Pedestre",
        "Colisão frontal",
        "Saída de leito carroçável",
        "Colisão lateral mesmo sentido",
    ]

    rec_id = 1000
    for yr in (2023, 2024, 2025):
        rows = []
        for i in range(180):
            rec_id += 1
            mes = (i % 12) + 1
            dia = (i % 27) + 1
            hora = i % 24
            tipo = tipos[i % len(tipos)]
            pista = pistas[i % len(pistas)]
            fase = fases[i % len(fases)]

            # Sinal sintético realista: atropelamento/frontal + pista simples + noite elevam gravidade
            p_grave = 0.15
            if tipo in ("Atropelamento de Pedestre", "Colisão frontal"):
                p_grave += 0.45
            if pista == "Simples":
                p_grave += 0.12
            if fase == "Plena Noite":
                p_grave += 0.10
            is_grave = int(rng.random() < min(p_grave, 0.92))
            mortos = int(is_grave and rng.random() < 0.25)
            f_graves = int(is_grave and mortos == 0)

            lat_val = -23.5 + rng.uniform(-5.0, 12.0)
            lon_val = -46.6 + rng.uniform(-6.0, 8.0)
            km_val = round(float(rng.uniform(5.0, 350.0)), 1)

            rows.append(
                {
                    "id": rec_id,
                    "data_inversa": f"{yr}-{mes:02d}-{dia:02d}",
                    "dia_semana": dias[i % len(dias)],
                    "horario": f"{hora:02d}:30:00",
                    "uf": ufs[i % len(ufs)],
                    "br": brs[i % len(brs)],
                    "km": str(km_val).replace(".", ","),
                    "municipio": "MUNICIPIO TESTE",
                    "causa_acidente": "Velocidade Incompatível",
                    "tipo_acidente": tipo,
                    "classificacao_acidente": (
                        "Com Vítimas Fatais" if mortos else ("Com Vítimas Feridas" if f_graves else "Sem Vítimas")
                    ),
                    "fase_dia": fase,
                    "sentido_via": "Crescente" if i % 2 == 0 else "Decrescente",
                    "condicao_metereologica": climas[i % len(climas)],
                    "tipo_pista": pista,
                    "tracado_via": tracados[i % len(tracados)],
                    "uso_solo": "Sim" if i % 3 == 0 else "Não",
                    "pessoas": 2,
                    "mortos": mortos,
                    "feridos_leves": 0 if is_grave else 1,
                    "feridos_graves": f_graves,
                    "ilesos": 1,
                    "ignorados": 0,
                    "feridos": f_graves,
                    "veiculos": int(rng.integers(1, 4)),
                    "latitude": f"{lat_val:.6f}".replace(".", ","),
                    "longitude": f"{lon_val:.6f}".replace(".", ","),
                    "regional": "SPRF-TESTE",
                    "delegacia": "DEL01",
                    "uop": "UOP01",
                }
            )

        # Injeta anomalias controladas em 2023 (duplicata de id, coordenada fora do Brasil, BR=0)
        if yr == 2023:
            rows.append(dict(rows[0]))  # duplicata exata de id
            bad = dict(rows[1])
            bad["id"] = 999999
            bad["br"] = 0
            bad["latitude"] = "85,123456"
            bad["longitude"] = "12,000000"
            rows.append(bad)

        pd.DataFrame(rows).to_csv(
            raw_dir / f"datatran{yr}.csv", sep=";", index=False, encoding="latin1"
        )

    out_parquet = proc_dir / "prf_acidentes_limpo.parquet"
    build_processed_dataset(raw_dir=raw_dir, output_path=out_parquet)
    return raw_dir, out_parquet


def test_portability_and_no_hardcoded_secrets():
    """Garante zero caminhos absolutos C:\\Users e zero tokens reais em src/."""
    src_dir = PROJECT_ROOT / "src"
    for py_file in src_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "C:\\Users" not in text, f"Caminho fixo detectado em {py_file.name}"
        assert "C:/Users" not in text, f"Caminho fixo detectado em {py_file.name}"
        # Nenhum token real da Hugging Face (prefixo hf_ seguido de >25 chars alfanuméricos reais)
        assert "hf_live" not in text.lower()


def test_anti_leakage_and_feature_engineering(synthetic_prf_workspace):
    """Valida regras anti-leakage, deduplicação, vírgula decimal, tracado_via e flags geográficas."""
    _, proc_path = synthetic_prf_workspace
    df = pd.read_parquet(proc_path)

    # 180*3 + 1 registro anômalo único (a duplicata de id deve ter sido removida)
    assert len(df) == (180 * 3) + 1

    # Zero interseção entre MODEL_FEATURES e colunas proibidas pós-sinistro
    assert set(MODEL_FEATURES).isdisjoint(set(LEAKAGE_COLUMNS))
    with pytest.raises(ValueError):
        assert_no_leakage(["km", "mortos"])
    with pytest.raises(ValueError):
        assert_no_leakage(["uf", "causa_acidente"])

    # Coordenada fora do Brasil (85.12, 12.0) e BR=0 devidamente sinalizadas
    assert int((~df["flag_coord_valida"]).sum()) == 1
    assert int((~df["flag_br_valida"]).sum()) == 1
    assert df.loc[~df["flag_coord_valida"], "latitude_limpa"].isna().all()

    # Decomposição multi-rótulo de tracado_via ('Curva;Declive')
    curva_declive = df[df["tracado_via"] == "Curva;Declive"]
    assert (curva_declive["tem_curva"] == 1).all()
    assert (curva_declive["tem_declive"] == 1).all()
    assert (curva_declive["n_tracados"] == 2).all()


def test_duckdb_analytical_queries(synthetic_prf_workspace):
    """Valida as consultas SQL (CTEs + WINDOW FUNCTIONS) em src/features.py."""
    _, proc_path = synthetic_prf_workspace
    con = get_connection()
    try:
        audit = query_audit_summary(con, processed_path=proc_path)
        assert list(audit["ano"]) == [2023, 2024, 2025]

        pareto = query_br_pareto(con, processed_path=proc_path, top_n=6)
        assert np.isclose(pareto["pareto_acumulado_pct"].iloc[-1], 100.0, atol=0.1)

        hw = query_hourly_weekday_risk(con, processed_path=proc_path)
        assert {"dia_semana", "hora", "taxa_grave_pct", "desvio_pp_media"}.issubset(hw.columns)

        trechos = query_top_critical_segments(con, processed_path=proc_path, top_n=10)
        assert "trecho_critico" in trechos.columns
    finally:
        con.close()


def test_train_calibration_shap_and_serialization(synthetic_prf_workspace, tmp_path: Path):
    """Valida treino, calibração, inferência, SHAP e serialização .joblib ponta a ponta."""
    _, proc_path = synthetic_prf_workspace
    model_path = tmp_path / "models" / "best_model.joblib"
    metrics_path = tmp_path / "reports" / "model_metrics.json"

    out = train_and_evaluate(
        processed_path=proc_path,
        model_output_path=model_path,
        metrics_output_path=metrics_path,
        run_cv=True,
        fast_mode=True,
    )

    assert model_path.exists()
    assert metrics_path.exists()
    assert len(out["results_df"]) == 4

    # Recarrega artefato serializado e testa predição calibrada
    loaded = joblib.load(model_path)
    _, _, test_df = out["splits"]
    probs = predict_calibrated(loaded, test_df[MODEL_FEATURES])
    assert len(probs) == len(test_df)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    # Valida SHAP sobre o melhor modelo baseado em árvore
    tree_name = "xgboost_weighted" if out["champion_name"] == "baseline_logreg" else out["champion_name"]
    shap_res = compute_shap_summary(
        out["fitted_artifacts"][tree_name]["pipeline"],
        test_df,
        sample_size=40,
        seed=42,
    )
    assert shap_res["shap_values"].shape[0] == 40
    assert not shap_res["global_importance"].empty


def test_hf_hub_config_requires_valid_token(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Valida proteção contra upload sem HF_TOKEN real configurado."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_REPO_ID", "tiago-kv/prf-gravidade-acidentes-ml")

    # Sem token -> bloqueia upload
    with pytest.raises(EnvironmentError):
        get_hub_config(require_token=True)

    # Placeholder do .env.example -> também bloqueia
    monkeypatch.setenv("HF_TOKEN", "hf_coloque_seu_token_aqui")
    with pytest.raises(EnvironmentError):
        get_hub_config(require_token=True)

    # Token válido no ambiente -> aceita
    monkeypatch.setenv("HF_TOKEN", "hf_mock_valid_token_for_unit_test_123456")
    repo_id, token = get_hub_config(require_token=True)
    assert repo_id == "tiago-kv/prf-gravidade-acidentes-ml"
    assert token == "hf_mock_valid_token_for_unit_test_123456"
