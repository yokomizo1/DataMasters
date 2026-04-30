"""Features estáticas, financeiras e de engajamento para o modelo de churn."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def add_static_features(base: pd.DataFrame, members_path: Path) -> pd.DataFrame:
    """Enriquece a base com features demográficas e de tenure do cliente."""

    df = base.drop_duplicates(subset=["msno", "safra"]).copy()
    members = pd.read_parquet(
        members_path,
        columns=[
            "msno",
            "registration_init_time",
            "bd",
            "city",
            "gender",
            "registered_via",
        ],
    ).drop_duplicates(subset=["msno"])

    df = df.merge(members, on="msno", how="left")
    safra_dt = pd.to_datetime(df["safra"], format="%Y%m")
    reg_dt = pd.to_datetime(
        df["registration_init_time"], format="%Y%m%d", errors="coerce"
    )

    df["tenure_meses"] = (
        (safra_dt.dt.year - reg_dt.dt.year) * 12 + (safra_dt.dt.month - reg_dt.dt.month)
    )
    df["tenure_meses"] = df["tenure_meses"].fillna(0).clip(lower=0)

    df["bd"] = pd.to_numeric(df["bd"], errors="coerce")
    df["bd"] = df["bd"].where(df["bd"].between(10, 100), np.nan)
    return df


def build_transaction_features(transactions_path: Path) -> pd.DataFrame:
    """Cria features mensais de comportamento financeiro com rolling window de 6 meses."""

    transactions = pd.read_parquet(transactions_path)
    transactions["data_transacao"] = pd.to_datetime(
        transactions["transaction_date"], format="%Y%m%d", errors="coerce"
    )
    transactions["safra"] = transactions["data_transacao"].dt.strftime("%Y%m")
    transactions = transactions.sort_values(["msno", "transaction_date"])

    monthly = (
        transactions.groupby(["msno", "safra"])
        .agg(
            actual_amount_paid=("actual_amount_paid", "sum"),
            payment_plan_days=("payment_plan_days", "sum"),
            renovacao_auto=("is_auto_renew", "max"),
            id_metodo_pagamento=("payment_method_id", "last"),
        )
        .reset_index()
        .sort_values(["msno", "safra"])
    )

    amount_by_user = monthly.groupby("msno")["actual_amount_paid"]
    days_by_user = monthly.groupby("msno")["payment_plan_days"]

    features = monthly[["msno", "safra"]].copy()
    features["media_pagamento_6m"] = (
        amount_by_user.rolling(window=6, min_periods=1).mean().to_numpy()
    )
    features["max_pagamento_6m"] = (
        amount_by_user.rolling(window=6, min_periods=1).max().to_numpy()
    )
    features["min_pagamento_6m"] = (
        amount_by_user.rolling(window=6, min_periods=1).min().to_numpy()
    )
    features["media_dias_plano_6m"] = (
        days_by_user.rolling(window=6, min_periods=1).mean().to_numpy()
    )
    features["pagamento_atual"] = monthly["actual_amount_paid"]
    features["renovacao_auto"] = monthly["renovacao_auto"]
    features["id_metodo_pagamento"] = monthly["id_metodo_pagamento"]
    return features


def build_log_features(logs_path: Path) -> pd.DataFrame:
    """Cria features mensais de engajamento com rolling window de 6 meses."""

    schema_names = set(pq.ParquetFile(logs_path).schema.names)
    date_column = "date" if "date" in schema_names else "safra"
    columns = [
        "msno",
        date_column,
        "num_25",
        "num_50",
        "num_75",
        "num_985",
        "num_100",
        "num_unq",
        "total_secs",
    ]
    logs = pd.read_parquet(logs_path, columns=columns)
    if date_column == "date":
        logs["date_dt"] = pd.to_datetime(logs["date"], format="%Y%m%d", errors="coerce")
        logs["safra"] = logs["date_dt"].dt.strftime("%Y%m")
    else:
        logs["safra"] = logs["safra"].astype(str)

    monthly = (
        logs.groupby(["msno", "safra"])
        .agg(
            total_secs=("total_secs", "sum"),
            num_unq=("num_unq", "sum"),
            num_25=("num_25", "sum"),
            num_50=("num_50", "sum"),
            num_75=("num_75", "sum"),
            num_985=("num_985", "sum"),
            num_100=("num_100", "sum"),
        )
        .reset_index()
        .sort_values(["msno", "safra"])
    )

    monthly["musicas_ouvidas"] = (
        monthly["num_50"]
        + monthly["num_75"]
        + monthly["num_985"]
        + monthly["num_100"]
    )
    monthly["total_musicas"] = monthly["musicas_ouvidas"] + monthly["num_25"]
    monthly["prop_musicas_ouvidas"] = (
        monthly["musicas_ouvidas"] / monthly["total_musicas"]
    ).fillna(0)
    monthly["horas_ouvidas"] = monthly["total_secs"] / 3600

    features = monthly[["msno", "safra"]].copy()
    for column in ["horas_ouvidas", "num_unq", "prop_musicas_ouvidas"]:
        grouped = monthly.groupby("msno")[column]
        features[f"{column}_media_6m"] = (
            grouped.rolling(window=6, min_periods=1).mean().to_numpy()
        )
        features[f"{column}_max_6m"] = (
            grouped.rolling(window=6, min_periods=1).max().to_numpy()
        )
        features[f"{column}_atual"] = monthly[column]

    return features


def consolidate_abt(
    base: pd.DataFrame,
    transaction_features: pd.DataFrame,
    log_features: pd.DataFrame,
) -> pd.DataFrame:
    """Consolida as visões estática, financeira e de engajamento em uma ABT única."""

    df = base.merge(transaction_features, on=["msno", "safra"], how="left")
    df = df.merge(log_features, on=["msno", "safra"], how="left")

    generated_columns = [
        column
        for column in [*transaction_features.columns, *log_features.columns]
        if column not in {"msno", "safra"}
    ]
    for column in generated_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

    return df


def prepare_model_frame(
    df: pd.DataFrame,
    target_col: str = "target_churn",
    drop_columns: tuple[str, ...] = ("msno", "safra", "city", "gender", "bd"),
) -> tuple[pd.DataFrame, pd.Series]:
    """Separa features e target, removendo colunas não modeláveis."""

    model_df = df.drop(columns=[c for c in drop_columns if c in df.columns]).copy()
    y = model_df[target_col].astype(int)
    X = model_df.drop(columns=[target_col])

    for column in X.columns:
        X[column] = pd.to_numeric(X[column], errors="coerce").fillna(0)

    return X, y
