"""Treinamento e avaliação do classificador de churn com XGBoost."""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from datamasters.metrics import ClassificationMetrics, classification_metrics


DEFAULT_FEATURES = [
    "max_pagamento_6m",
    "renovacao_auto",
    "id_metodo_pagamento",
    "pagamento_atual",
    "tenure_meses",
    "num_unq_atual",
    "horas_ouvidas_atual",
    "min_pagamento_6m",
    "registered_via",
    "media_pagamento_6m",
]


def train_xgboost_classifier(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[xgb.XGBClassifier, ClassificationMetrics, pd.DataFrame, pd.Series]:
    """Treina o XGBoost com split estratificado e retorna modelo + métricas de validação."""

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )

    model = xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        n_jobs=-1,
        enable_categorical=False,
        eval_metric="auc",
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    y_score = model.predict_proba(X_val)[:, 1]
    metrics = classification_metrics(y_val, y_score)
    return model, metrics, X_val, y_val


def compare_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> pd.DataFrame:
    """Compara Regressão Logística e XGBoost como modelos candidatos."""

    scale_pos_weight = float((y_train == 0).sum()) / float((y_train == 1).sum())

    candidatos = {
        "Regressão Logística": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                class_weight="balanced",
                max_iter=300,
                random_state=42,
                solver="lbfgs",
            )),
        ]),
        "XGBoost": xgb.XGBClassifier(
            objective="binary:logistic",
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=-1,
            eval_metric="auc",
        ),
    }

    resultados = []
    for nome, modelo in candidatos.items():
        modelo.fit(X_train, y_train)
        auc_train = roc_auc_score(y_train, modelo.predict_proba(X_train)[:, 1])
        auc_val = roc_auc_score(y_val, modelo.predict_proba(X_val)[:, 1])
        resultados.append({
            "Modelo": nome,
            "AUC Treino": round(auc_train, 4),
            "AUC Validação": round(auc_val, 4),
            "GINI Validação": round(2 * auc_val - 1, 4),
        })

    return pd.DataFrame(resultados)


def optimize_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = 30,
) -> tuple[xgb.XGBClassifier, dict, float]:
    """Otimiza hiperparâmetros do XGBoost com Optuna. Retorna (modelo, params, auc)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    scale_pos_weight = float((y_train == 0).sum()) / float((y_train == 1).sum())

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 2.0),
        }
        model = xgb.XGBClassifier(
            objective="binary:logistic",
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=-1,
            eval_metric="auc",
            **params,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        return roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_params["scale_pos_weight"] = scale_pos_weight

    model_final = xgb.XGBClassifier(
        objective="binary:logistic",
        random_state=42,
        n_jobs=-1,
        eval_metric="auc",
        **best_params,
    )
    model_final.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    return model_final, best_params, study.best_value


def optimize_threshold(
    model: xgb.XGBClassifier,
    X: pd.DataFrame,
    y: pd.Series,
    revenue_arr: np.ndarray,
) -> tuple[pd.DataFrame, float]:
    """Encontra threshold que maximiza retorno financeiro. Retorna (tabela, threshold_otimo)."""

    proba = model.predict_proba(X)[:, 1]
    thresholds = [round(t, 1) for t in np.arange(0.1, 1.0, 0.1)]
    y_arr = np.asarray(y)

    resultados = []
    for t in thresholds:
        y_pred = (proba >= t).astype(int)
        tp_mask = (y_arr == 1) & (y_pred == 1)
        fp_mask = (y_arr == 0) & (y_pred == 1)
        retorno = (
            revenue_arr[tp_mask].sum() * 9 * 0.5
            - revenue_arr[fp_mask].sum() * 3
        )
        resultados.append({
            "Threshold": t,
            "Clientes Acionados": int(y_pred.sum()),
            "Retorno Financeiro (R$)": round(float(retorno), 2),
        })

    df = pd.DataFrame(resultados)
    threshold_otimo = float(df.loc[df["Retorno Financeiro (R$)"].idxmax(), "Threshold"])
    return df, threshold_otimo
