"""Split temporal e por ID para validação robusta do modelo de churn."""

import pandas as pd


def temporal_id_split(
    df: pd.DataFrame,
    train_safras: list[str],
    oot_safra: str,
    id_col: str = "msno",
    safra_col: str = "safra",
    train_frac: float = 0.80,
    test_size: float | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide os dados em treino, teste e OOT separando por ID.

    Args:
        df: Base com target por usuario e safra.
        train_safras: Safras usadas para treino e teste.
        oot_safra: Safra futura reservada para validação temporal.
        id_col: Coluna de identificacao do usuario.
        safra_col: Coluna de safra.
        train_frac: Percentual de IDs usado no treino.
        test_size: Percentual de IDs usado no teste. Quando informado, tem
            precedencia sobre `train_frac`.
        random_state: Semente usada na amostragem de IDs.

    Returns:
        Bases de treino, teste e OOT.
    """

    model_df = df[df[safra_col].isin([*train_safras, oot_safra])].copy()
    effective_train_frac = 1 - test_size if test_size is not None else train_frac
    train_ids = (
        pd.Series(model_df.loc[model_df[safra_col].isin(train_safras), id_col].unique())
        .sample(frac=effective_train_frac, random_state=random_state)
        .to_numpy()
    )

    train = model_df[
        model_df[safra_col].isin(train_safras) & model_df[id_col].isin(train_ids)
    ].copy()
    test = model_df[
        model_df[safra_col].isin(train_safras) & ~model_df[id_col].isin(train_ids)
    ].copy()
    oot = model_df[model_df[safra_col].eq(oot_safra)].copy()

    return train, test, oot
