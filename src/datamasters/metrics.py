"""Métricas de avaliação do modelo de churn: AUC, GINI, KS e retorno financeiro."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


@dataclass(frozen=True)
class ClassificationMetrics:
    """Core metrics used in the churn project."""

    auc: float
    gini: float
    ks: float


def classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_score: pd.Series | np.ndarray,
) -> ClassificationMetrics:
    """Calcula AUC, GINI e KS a partir das probabilidades preditas."""

    auc = roc_auc_score(y_true, y_score)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    ks = float(np.max(tpr - fpr))
    return ClassificationMetrics(auc=float(auc), gini=float(2 * auc - 1), ks=ks)


def estimate_retention_value(
    y_true: pd.Series | np.ndarray,
    y_score: pd.Series | np.ndarray,
    top_fraction: float = 0.20,
    monthly_revenue: float = 149.0,
    months_retained: int = 12,
    retention_response_rate: float = 0.50,
    incentive_cost: float = 0.0,
) -> dict[str, float]:
    """Estima o retorno financeiro de uma campanha de retenção focada nos clientes de maior risco."""

    scored = pd.DataFrame({"target": y_true, "score": y_score})
    selected_size = max(1, int(len(scored) * top_fraction))
    selected = scored.nlargest(selected_size, "score")

    true_positives = float(selected["target"].sum())
    retained_customers = true_positives * retention_response_rate
    gross_value = retained_customers * monthly_revenue * months_retained
    campaign_cost = float(selected_size) * incentive_cost

    return {
        "targeted_customers": float(selected_size),
        "true_churners_found": true_positives,
        "retained_customers": retained_customers,
        "gross_value": gross_value,
        "campaign_cost": campaign_cost,
        "net_value": gross_value - campaign_cost,
    }
