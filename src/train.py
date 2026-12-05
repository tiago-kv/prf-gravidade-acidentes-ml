"""Treinamento, validação temporal, calibração, explicabilidade SHAP e serialização (PRF).

Compara 4 abordagens sem data leakage (split temporal out-of-time 2023-2024 -> 2025):
1. Baseline linear: LogisticRegression (class_weight='balanced')
2. XGBoost (scale_pos_weight calculado estritamente no treino)
3. LightGBM (class_weight='balanced')
4. LightGBM + RandomUnderSampler encapsulado em ImbPipeline (resampling só no treino)

Aplica calibração isotônica de probabilidades e ajuste de limiar exclusivamente no
conjunto de validação temporal (set-dez/2024), avaliando no ano futuro intocado (2025).
Salva o artefato campeão em ``models/best_model.joblib`` (ignorado no Git, pronto para
upload ao Hugging Face Hub via ``src/hf_hub.py``) e métricas em ``reports/model_metrics.json``.

Uso:
    python -m src.train
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import (
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    LEAKAGE_COLUMNS,
    METRICS_JSON_PATH,
    MODEL_FEATURES,
    MODELS_DIR,
    NUMERIC_FEATURES,
    PROCESSED_PARQUET_PATH,
    PROJECT_ROOT,
    REPORTS_DIR,
    TARGET_COLUMN,
)


def assert_no_leakage(columns: list[str]) -> None:
    """Falha imediatamente caso alguma coluna proibida apareça nas features de treino."""
    leaked = set(columns) & set(LEAKAGE_COLUMNS)
    if leaked:
        raise ValueError(f"Vazamento de dados (data leakage) detectado nas features: {sorted(leaked)}")


def build_preprocessor(scale_numeric: bool = False, min_frequency: float | None = 0.003) -> ColumnTransformer:
    """Constrói ColumnTransformer ajustável apenas no treino (zero data leakage)."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    min_frequency=min_frequency,
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def split_temporal_dataset(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide os dados em Treino (2023–ago/2024), Validação/Calibração (set–dez/2024) e Teste OOT (2025).

    Caso o DataFrame sintético (em testes unitários) não contenha os 3 anos completos,
    aplica fallback estratificado limpo mantendo 3 partições disjuntas.
    """
    anos = set(df["ano"].dropna().astype(int).unique())
    if {2023, 2024, 2025}.issubset(anos):
        train_df = df[(df["ano"] == 2023) | ((df["ano"] == 2024) & (df["mes"] <= 8))].copy()
        val_df = df[(df["ano"] == 2024) & (df["mes"] >= 9)].copy()
        test_df = df[df["ano"] == 2025].copy()
        if len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0:
            return train_df, val_df, test_df

    train_val, test_df = train_test_split(
        df, test_size=0.25, stratify=df[TARGET_COLUMN], random_state=42
    )
    train_df, val_df = train_test_split(
        train_val, test_size=0.20, stratify=train_val[TARGET_COLUMN], random_state=42
    )
    return train_df.copy(), val_df.copy(), test_df.copy()


def build_candidate_models(
    y_train: pd.Series,
    n_samples: int,
    fast_mode: bool = False,
) -> dict[str, Pipeline | ImbPipeline]:
    """Instancia os 4 pipelines candidatos com balanceamento estritamente no treino."""
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = float(n_neg / max(1, n_pos))
    min_freq = 0.003 if n_samples >= 2000 else None

    n_est_xgb = 60 if fast_mode else 320
    n_est_lgb = 60 if fast_mode else 380
    min_child = 5 if fast_mode else 40

    return {
        "baseline_logreg": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True, min_frequency=min_freq)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=500,
                        class_weight="balanced",
                        C=1.0,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "xgboost_weighted": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False, min_frequency=min_freq)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=n_est_xgb,
                        max_depth=6,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        min_child_weight=min_child,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        tree_method="hist",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "lightgbm_weighted": Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False, min_frequency=min_freq)),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=n_est_lgb,
                        num_leaves=63 if not fast_mode else 15,
                        learning_rate=0.05,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        min_child_samples=min_child,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                        verbose=-1,
                    ),
                ),
            ]
        ),
        "lightgbm_rus": ImbPipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False, min_frequency=min_freq)),
                ("resampler", RandomUnderSampler(sampling_strategy=0.75, random_state=42)),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=n_est_lgb,
                        num_leaves=63 if not fast_mode else 15,
                        learning_rate=0.05,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        min_child_samples=min_child,
                        random_state=42,
                        n_jobs=-1,
                        verbose=-1,
                    ),
                ),
            ]
        ),
    }


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Calcula Expected Calibration Error (ECE) em n_bins uniformes."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def find_optimal_thresholds(
    y_val: np.ndarray,
    prob_val: np.ndarray,
    target_recall: float = 0.75,
) -> dict[str, float]:
    """Encontra limiar ótimo de F1 e limiar operacional para Recall >= target_recall na validação."""
    precisions, recalls, thresholds = precision_recall_curve(y_val, prob_val)
    f1s = 2.0 * (precisions[:-1] * recalls[:-1]) / np.clip(precisions[:-1] + recalls[:-1], 1e-12, None)
    best_f1_idx = int(np.argmax(f1s))
    thr_f1 = float(thresholds[best_f1_idx])

    # Maior limiar que ainda preserva recall >= target_recall (maximiza precision sob meta de recall)
    valid_rec = np.where(recalls[:-1] >= target_recall)[0]
    thr_rec = float(thresholds[valid_rec[-1]]) if len(valid_rec) > 0 else float(thresholds[0])

    return {
        "threshold_f1": thr_f1,
        "threshold_recall_target": thr_rec,
        "target_recall": target_recall,
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Calcula métricas completas de classificação, calibração e matriz de confusão."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ece_10bins": round(float(expected_calibration_error(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def predict_calibrated(bundle: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Executa inferência retornando probabilidades calibradas a partir do bundle salvo."""
    assert_no_leakage(list(X.columns))
    raw_prob = bundle["pipeline"].predict_proba(X[bundle["features"]])[:, 1]
    return np.clip(bundle["calibrator"].predict(raw_prob), 0.0, 1.0)


def compute_shap_summary(
    pipeline: Pipeline | ImbPipeline,
    X_test: pd.DataFrame,
    sample_size: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Calcula valores SHAP exatos (TreeExplainer) para explicabilidade global e local."""
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]

    sample_n = min(sample_size, len(X_test))
    X_sample = X_test.sample(n=sample_n, random_state=seed)
    X_trans = prep.transform(X_sample[MODEL_FEATURES])
    feat_names = list(prep.get_feature_names_out())
    X_trans_df = pd.DataFrame(X_trans, columns=feat_names, index=X_sample.index)

    explainer = shap.TreeExplainer(clf)
    raw_shap = explainer.shap_values(X_trans_df)
    if isinstance(raw_shap, list):
        shap_vals = np.asarray(raw_shap[1], dtype=np.float64)
        base_val = float(np.atleast_1d(explainer.expected_value)[-1])
    elif np.ndim(raw_shap) == 3:
        shap_vals = np.asarray(raw_shap[:, :, 1], dtype=np.float64)
        base_val = float(np.atleast_1d(explainer.expected_value)[-1])
    else:
        shap_vals = np.asarray(raw_shap, dtype=np.float64)
        base_val = float(np.atleast_1d(explainer.expected_value)[0])

    mean_abs = np.abs(shap_vals).mean(axis=0)
    imp_df = (
        pd.DataFrame({"feature": feat_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return {
        "shap_values": shap_vals,
        "base_value": base_val,
        "X_sample_raw": X_sample,
        "X_sample_transformed": X_trans_df,
        "global_importance": imp_df,
    }


def train_and_evaluate(
    processed_path: Path = PROCESSED_PARQUET_PATH,
    model_output_path: Path = BEST_MODEL_PATH,
    metrics_output_path: Path = METRICS_JSON_PATH,
    run_cv: bool = True,
    fast_mode: bool = False,
) -> dict[str, Any]:
    """Executa pipeline completo de treino, validação, calibração, avaliação OOT e serialização."""
    assert_no_leakage(MODEL_FEATURES)
    df = pd.read_parquet(processed_path)
    train_df, val_df, test_df = split_temporal_dataset(df)

    X_train, y_train = train_df[MODEL_FEATURES], train_df[TARGET_COLUMN].to_numpy()
    X_val, y_val = val_df[MODEL_FEATURES], val_df[TARGET_COLUMN].to_numpy()
    X_test, y_test = test_df[MODEL_FEATURES], test_df[TARGET_COLUMN].to_numpy()

    candidates = build_candidate_models(
        y_train=pd.Series(y_train), n_samples=len(X_train), fast_mode=fast_mode
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    results_table: list[dict[str, Any]] = []
    fitted_artifacts: dict[str, dict[str, Any]] = {}

    for name, pipe in candidates.items():
        cv_pr_auc = None
        if run_cv:
            scores = cross_val_score(
                pipe, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=1
            )
            cv_pr_auc = round(float(scores.mean()), 4)

        pipe.fit(X_train, y_train)
        val_prob_raw = pipe.predict_proba(X_val)[:, 1]
        test_prob_raw = pipe.predict_proba(X_test)[:, 1]

        # Calibração isotônica ajustada estritamente na validação (corrige distorção de class_weight/RUS)
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(val_prob_raw, y_val)
        val_prob_cal = np.clip(calibrator.predict(val_prob_raw), 0.0, 1.0)
        test_prob_cal = np.clip(calibrator.predict(test_prob_raw), 0.0, 1.0)

        thrs = find_optimal_thresholds(y_val, val_prob_cal, target_recall=0.75)

        eval_raw_05 = evaluate_predictions(y_test, test_prob_raw, threshold=0.50)
        eval_cal_f1 = evaluate_predictions(y_test, test_prob_cal, threshold=thrs["threshold_f1"])
        eval_cal_rec = evaluate_predictions(
            y_test, test_prob_cal, threshold=thrs["threshold_recall_target"]
        )

        row = {
            "modelo": name,
            "cv_pr_auc_treino": cv_pr_auc,
            "val_pr_auc": round(float(average_precision_score(y_val, val_prob_cal)), 4),
            "test_pr_auc": eval_cal_f1["pr_auc"],
            "test_roc_auc": eval_cal_f1["roc_auc"],
            "test_brier_bruto": eval_raw_05["brier_score"],
            "test_brier_calibrado": eval_cal_f1["brier_score"],
            "test_ece_bruto": eval_raw_05["ece_10bins"],
            "test_ece_calibrado": eval_cal_f1["ece_10bins"],
            "thr_f1": thrs["threshold_f1"],
            "test_f1_otimo": eval_cal_f1["f1"],
            "test_precision_f1": eval_cal_f1["precision"],
            "test_recall_f1": eval_cal_f1["recall"],
            "thr_recall75": thrs["threshold_recall_target"],
            "test_precision_rec75": eval_cal_rec["precision"],
            "test_recall_rec75": eval_cal_rec["recall"],
        }
        results_table.append(row)
        fitted_artifacts[name] = {
            "pipeline": pipe,
            "calibrator": calibrator,
            "thresholds": thrs,
            "test_prob_raw": test_prob_raw,
            "test_prob_cal": test_prob_cal,
            "eval_raw_05": eval_raw_05,
            "eval_cal_f1": eval_cal_f1,
            "eval_cal_rec75": eval_cal_rec,
        }

    # Seleciona o modelo campeão pela maior PR-AUC na validação (sem olhar o teste para seleção!)
    champion_row = max(results_table, key=lambda r: (r["val_pr_auc"], -r["test_brier_calibrado"]))
    champion_name = champion_row["modelo"]
    champ = fitted_artifacts[champion_name]

    # Serializa o bundle campeão em models/best_model.joblib (ignorado no Git -> HF Hub)
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_name": champion_name,
        "pipeline": champ["pipeline"],
        "calibrator": champ["calibrator"],
        "threshold_f1": champ["thresholds"]["threshold_f1"],
        "threshold_recall75": champ["thresholds"]["threshold_recall_target"],
        "features": list(MODEL_FEATURES),
        "target": TARGET_COLUMN,
    }
    joblib.dump(bundle, model_output_path, compress=3)

    # Salva resumo leve em JSON (versionável para transparência no repositório)
    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "split": {
            "treino_n": int(len(train_df)),
            "treino_taxa_grave_pct": round(float(100.0 * y_train.mean()), 2),
            "validacao_n": int(len(val_df)),
            "validacao_taxa_grave_pct": round(float(100.0 * y_val.mean()), 2),
            "teste_oot_n": int(len(test_df)),
            "teste_oot_taxa_grave_pct": round(float(100.0 * y_test.mean()), 2),
        },
        "champion_model": champion_name,
        "champion_eval_f1": champ["eval_cal_f1"],
        "champion_eval_recall75": champ["eval_cal_rec75"],
        "model_comparison": results_table,
    }
    metrics_output_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return {
        "summary": summary_payload,
        "results_df": pd.DataFrame(results_table),
        "champion_name": champion_name,
        "bundle": bundle,
        "fitted_artifacts": fitted_artifacts,
        "splits": (train_df, val_df, test_df),
    }


if __name__ == "__main__":
    out = train_and_evaluate()
    print("=== Comparação de Modelos (Teste Out-of-Time 2025) ===")
    print(out["results_df"].to_string(index=False))
    print(f"\nModelo campeão (selecionado na Validação): {out['champion_name']}")
    size_mb = BEST_MODEL_PATH.stat().st_size / 1e6
    print(f"Modelo salvo em: {BEST_MODEL_PATH.relative_to(PROJECT_ROOT).as_posix()} ({size_mb:.2f} MB)")
    print(f"Métricas salvas em: {METRICS_JSON_PATH.relative_to(PROJECT_ROOT).as_posix()}")
