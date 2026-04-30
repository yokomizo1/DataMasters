"""Criação da target binária de churn com horizonte M+3."""

from pathlib import Path

import numpy as np
import pandas as pd


def create_churn_target(
    members_path: Path,
    output_path: Path | None = None,
    horizon_months: int = 3,
    sample_frac: float | None = 0.30,
    random_state: int = 42,
) -> pd.DataFrame:
    """Gera a target binária: cliente ativo em M0 que não está ativo em M+horizon."""

    members = pd.read_parquet(
        members_path,
        columns=["msno", "safra", "is_ativo"],
    )
    members["safra"] = members["safra"].astype(str)
    members["safra_dt"] = pd.to_datetime(members["safra"], format="%Y%m")

    active = members.loc[members["is_ativo"] == 1, ["msno", "safra", "safra_dt"]]
    active = active.copy()

    if sample_frac is not None:
        sampled_users = (
            pd.Series(active["msno"].unique())
            .sample(frac=sample_frac, random_state=random_state)
            .to_numpy()
        )
        active = active[active["msno"].isin(sampled_users)]

    base = active.copy()
    base["future_safra"] = (
        base["safra_dt"] + pd.DateOffset(months=horizon_months)
    ).dt.strftime("%Y%m")

    future = active[["msno", "safra"]].rename(columns={"safra": "future_safra"})
    future["active_in_future"] = 1

    target = base.merge(future, on=["msno", "future_safra"], how="left")
    target["target_churn"] = np.where(target["active_in_future"].eq(1), 0, 1)

    max_date = target["safra_dt"].max()
    cutoff = max_date - pd.DateOffset(months=horizon_months)
    target = target[target["safra_dt"] <= cutoff]

    result = target[["msno", "safra", "target_churn"]].copy()
    result["target_churn"] = result["target_churn"].astype(int)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(output_path, index=False)

    return result
