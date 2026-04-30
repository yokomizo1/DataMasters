"""Pré-processamento: tratamento de nulos e outliers para o modelo de churn."""

import pandas as pd


_CATEGORICAS = ["renovacao_auto", "id_metodo_pagamento", "registered_via"]
_SKIP_OUTLIER = {
    "msno", "safra", "target_churn", "cluster",
    "renovacao_auto", "id_metodo_pagamento", "registered_via",
}


def treat_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """Preenche nulos: mediana global para contínuas, 999 para categóricas."""
    df = df.copy()
    for col in _CATEGORICAS:
        if col in df.columns:
            df[col] = df[col].fillna(999)
    for col in df.select_dtypes(include="number").columns:
        if col in _CATEGORICAS or col in {"target_churn"}:
            continue
        df[col] = df[col].fillna(df[col].median())
    return df


def clip_outliers(
    df: pd.DataFrame,
    lower: float = 0.01,
    upper: float = 0.99,
) -> pd.DataFrame:
    """Winsoriza variáveis contínuas entre os percentis P1 e P99."""
    df = df.copy()
    for col in df.select_dtypes(include="number").columns:
        if col in _SKIP_OUTLIER:
            continue
        p_low = df[col].quantile(lower)
        p_high = df[col].quantile(upper)
        df[col] = df[col].clip(p_low, p_high)
    return df
