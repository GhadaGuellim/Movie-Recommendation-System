"""Clustering des utilisateurs MovieLens 1M avec DBSCAN.

Usage :
    python src\\dbscan_clustering.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def build_user_profiles(train_path: Path) -> pd.DataFrame:
    """Construit la matrice de profils utilisateurs à partir de train.csv."""
    # Lecture ciblée des colonnes utiles pour limiter l'empreinte mémoire
    header = pd.read_csv(train_path, nrows=0).columns.tolist()
    genre_cols = [c for c in header if c.startswith("genre_")]
    usecols = ["UserID", "Rating", "Gender_M", "Age"] + genre_cols

    train = pd.read_csv(train_path, usecols=usecols)
    grouped = train.groupby("UserID")

    profile = pd.DataFrame({
        "Gender_M": grouped["Gender_M"].first(),
        "Age": grouped["Age"].first(),
        "log_n_ratings": np.log1p(grouped.size()),
        "mean_rating": grouped["Rating"].mean(),
        "std_rating": grouped["Rating"].std().fillna(0.0),
    })
    profile = profile.join(grouped[genre_cols].mean())
    return profile


def save_kdistance_plot(X: np.ndarray, min_samples: int, out_path: Path) -> None:
    """Calcule et enregistre le graphique des k-distances triées."""
    nn = NearestNeighbors(n_neighbors=min_samples)
    nn.fit(X)
    distances, _ = nn.kneighbors(X)
    k_distances = np.sort(distances[:, -1])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(k_distances)
    ax.set_title(f"Courbe des {min_samples}-distances triées (DBSCAN)")
    ax.set_xlabel("Utilisateurs triés par distance croissante")
    ax.set_ylabel(f"Distance au {min_samples}-ième plus proche voisin")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_dbscan(X: np.ndarray, min_samples: int, eps_values: list[float]) -> pd.DataFrame:
    """Évalue DBSCAN sur une grille de valeurs de eps."""
    rows = []
    for eps in eps_values:
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
        noise_mask = labels == -1
        unique_clusters = set(labels) - {-1}
        n_clusters = len(unique_clusters)
        bruit_pct = round(float(100.0 * np.mean(noise_mask)), 2)

        # La silhouette nécessite au moins 2 clusters distincts hors bruit
        if n_clusters < 2:
            silhouette = None
        else:
            valid_mask = ~noise_mask
            silhouette = round(
                float(silhouette_score(X[valid_mask], labels[valid_mask])),
                4,
            )

        rows.append({
            "eps": eps,
            "n_clusters": n_clusters,
            "bruit_pct": bruit_pct,
            "silhouette": silhouette,
        })

    return pd.DataFrame(rows, columns=["eps", "n_clusters", "bruit_pct", "silhouette"])


def main() -> None:
    """Exécute le pipeline DBSCAN et enregistre les résultats."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    train_path = PROCESSED / "train.csv"

    profile = build_user_profiles(train_path)
    X = StandardScaler().fit_transform(profile)
    min_samples = 2 * X.shape[1]

    kdist_path = RESULTS / "09_dbscan_kdistance.png"
    save_kdistance_plot(X, min_samples, kdist_path)

    eps_values = [2, 3, 4, 5, 6, 7, 8]
    results_df = evaluate_dbscan(X, min_samples, eps_values)

    csv_path = RESULTS / "dbscan_results.csv"
    results_df.to_csv(csv_path, index=False)

    print(f"Profils utilisateurs : {X.shape[0]} x {X.shape[1]} | min_samples = {min_samples}")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
