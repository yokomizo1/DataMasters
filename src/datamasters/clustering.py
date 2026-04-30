"""Perfilamento de clientes com KMeans + PCA."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler

CLUSTER_FEATURES = [
    "horas_ouvidas_media_6m",
    "horas_ouvidas_max_6m",
    "horas_ouvidas_atual",
    "num_unq_media_6m",
    "num_unq_max_6m",
    "num_unq_atual",
    "prop_musicas_ouvidas_media_6m",
    "prop_musicas_ouvidas_max_6m",
    "prop_musicas_ouvidas_atual",
    "media_pagamento_6m",
    "max_pagamento_6m",
    "min_pagamento_6m",
    "pagamento_atual",
    "tenure_meses",
]


def _prepare_features(df: pd.DataFrame) -> np.ndarray:
    features = [f for f in CLUSTER_FEATURES if f in df.columns]
    return df[features].fillna(0).values


def find_optimal_clusters(df: pd.DataFrame, max_k: int = 8) -> None:
    """Plota Silhouette Score e WCSS para k de 2 a max_k."""
    X = _prepare_features(df)
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    n_components = min(6, X_scaled.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    ks = range(2, max_k + 1)
    silhouettes, wcss = [], []
    for k in ks:
        km = KMeans(n_clusters=k, init="random", random_state=42, max_iter=100, n_init=10)
        km.fit(X_pca)
        silhouettes.append(silhouette_score(X_pca, km.labels_))
        wcss.append(km.inertia_)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(ks, silhouettes, marker="o", color="steelblue")
    axes[0].set_title("Silhouette Score por Número de Clusters")
    axes[0].set_xlabel("Número de Clusters (k)")
    axes[0].set_ylabel("Silhouette Score")
    axes[0].grid(axis="y", alpha=0.3)

    ax2 = axes[1].twinx()
    axes[1].plot(ks, silhouettes, marker="o", color="steelblue", label="Silhouette")
    ax2.plot(ks, wcss, marker="x", color="tomato", linestyle="--", label="WCSS")
    axes[1].set_title("Silhouette vs. WCSS — Definição de k")
    axes[1].set_xlabel("Número de Clusters (k)")
    axes[1].set_ylabel("Silhouette Score", color="steelblue")
    ax2.set_ylabel("WCSS", color="tomato")
    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    plt.tight_layout()
    plt.show()


def train_cluster_pipeline(
    df: pd.DataFrame,
    n_components: int = 6,
    n_clusters: int = 3,
) -> tuple[MinMaxScaler, PCA, KMeans]:
    """Treina MinMaxScaler + PCA + KMeans. Retorna (scaler, pca, kmeans)."""
    X = _prepare_features(df)
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    n_components = min(n_components, X_scaled.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    kmeans = KMeans(
        n_clusters=n_clusters, init="random", random_state=42, max_iter=200, n_init=10
    )
    kmeans.fit(X_pca)
    return scaler, pca, kmeans


def predict_clusters(
    df: pd.DataFrame,
    scaler: MinMaxScaler,
    pca: PCA,
    kmeans: KMeans,
) -> np.ndarray:
    """Aplica pipeline treinado e retorna array de labels de cluster."""
    X = _prepare_features(df)
    X_scaled = scaler.transform(X)
    X_pca = pca.transform(X_scaled)
    return kmeans.predict(X_pca)


def characterize_clusters(df: pd.DataFrame) -> pd.DataFrame:
    """Retorna tabela de perfil médio por cluster (engajamento, financeiro, churn)."""
    cols_perfil = [
        c for c in [
            "cluster",
            "horas_ouvidas_atual",
            "num_unq_atual",
            "prop_musicas_ouvidas_atual",
            "pagamento_atual",
            "tenure_meses",
            "target_churn",
        ]
        if c in df.columns
    ]
    return (
        df[cols_perfil]
        .groupby("cluster")
        .mean()
        .round(3)
        .rename(columns={
            "horas_ouvidas_atual": "horas_ouvidas",
            "num_unq_atual": "musicas_unicas",
            "prop_musicas_ouvidas_atual": "prop_ouvida",
            "pagamento_atual": "mensalidade_media",
            "tenure_meses": "tenure_meses",
            "target_churn": "taxa_churn",
        })
    )
