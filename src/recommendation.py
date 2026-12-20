"""Système de recommandation hybride MovieLens 1M.

Combine :
1. Le modèle de régression (Polynomiale degré 3, meilleur RMSE dans 03_Regression.ipynb)
2. Les clusters utilisateurs K-Means++ (K=3 dans 05_Clustering.ipynb)
3. L'affinité de genres calculée uniquement sur le jeu d'entraînement (sans fuite du test)

Usage :
    from src.recommendation import recommander
    recommander(user_id=1, n=10)
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.preprocessing import PROCESSED, RAW

POLY_COLS = ["user_mean", "movie_mean", "user_count", "movie_count", "Year", "MovieAge"]

CLUSTER_NAMES = {
    0: "Famille et animation",
    1: "Drame, comédie et romance",
    2: "Action et science-fiction",
}

AGE_LABELS = {
    1: "< 18 ans",
    18: "18-24 ans",
    25: "25-34 ans",
    35: "35-44 ans",
    45: "45-49 ans",
    50: "50-55 ans",
    56: "56+ ans",
}


@lru_cache(maxsize=1)
def _build_context():
    """Charge les données d'entraînement, entraîne le modèle et précalcule les profils."""
    train = pd.read_csv(PROCESSED / "train.csv")
    genre_cols = [c for c in train.columns if c.startswith("genre_")]

    movies = pd.read_csv(
        RAW / "movies.dat",
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["MovieID", "Title", "Genres"],
    )
    movies["Year"] = movies["Title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    movies["Year"] = movies["Year"].fillna(movies["Year"].median())
    genre_dummies = movies["Genres"].str.get_dummies(sep="|").add_prefix("genre_")
    for col in genre_cols:
        if col not in genre_dummies.columns:
            genre_dummies[col] = 0
    genre_dummies = genre_dummies[genre_cols]

    users = pd.read_csv(
        RAW / "users.dat",
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["UserID", "Gender", "Age", "Occupation", "Zip-code"],
    ).set_index("UserID")

    clusters_path = PROCESSED / "user_clusters.csv"
    if clusters_path.exists():
        user_clusters = pd.read_csv(clusters_path).set_index("UserID")["Cluster"]
    else:
        user_clusters = pd.Series(dtype=int)

    global_mean = float(train["Rating"].mean())
    median_rating_year = float(train["RatingYear"].median())

    # Statistiques des films calculées uniquement sur le train
    m_stats = train.groupby("MovieID").agg(
        movie_mean=("Rating", "mean"),
        movie_count=("Rating", "size"),
    )
    catalog = movies[["MovieID", "Title", "Genres", "Year"]].join(m_stats, on="MovieID")
    catalog["movie_count"] = catalog["movie_count"].fillna(0).astype(int)
    catalog["movie_mean"] = catalog["movie_mean"].fillna(global_mean)
    catalog["MovieAge"] = median_rating_year - catalog["Year"]

    # Moyenne bayésienne (lissage avec m=20 votes) pour éviter le biais des films très peu notés
    m_prior = 20.0
    catalog["movie_bayesian"] = (
        catalog["movie_count"] * catalog["movie_mean"] + m_prior * global_mean
    ) / (catalog["movie_count"] + m_prior)
    catalog = pd.concat([catalog, genre_dummies], axis=1).reset_index(drop=True)

    # Entraînement du meilleur modèle de régression (Polynomiale degré 3) sur le train
    reg_model = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(3, include_bias=False),
        StandardScaler(),
        LinearRegression(),
    )
    reg_model.fit(train[POLY_COLS], train["Rating"])

    # Statistiques des utilisateurs sur le train
    u_stats = train.groupby("UserID").agg(
        user_mean=("Rating", "mean"),
        user_count=("Rating", "size"),
    )
    user_seen = train.groupby("UserID")["MovieID"].apply(set).to_dict()

    # Profil de genres appréciés par utilisateur (notes >= 4, repli sur toutes les notes)
    liked = train[train["Liked"] == 1]
    liked_genres = liked.groupby("UserID")[genre_cols].mean()
    all_genres_user = train.groupby("UserID")[genre_cols].mean()
    user_genre_pref = liked_genres.reindex(u_stats.index).fillna(all_genres_user)
    norms = np.linalg.norm(user_genre_pref.values, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    user_genre_unit = pd.DataFrame(
        user_genre_pref.values / norms,
        index=user_genre_pref.index,
        columns=genre_cols,
    )

    # Matrice des genres des films normalisée pour la similarité cosinus
    movie_g_mat = catalog[genre_cols].values.astype(float)
    m_norms = np.linalg.norm(movie_g_mat, axis=1, keepdims=True)
    m_norms = np.where(m_norms == 0, 1.0, m_norms)
    movie_genre_unit = movie_g_mat / m_norms

    # Moyenne par (Cluster, MovieID) calculée sur le train
    if not user_clusters.empty:
        train_with_cluster = train[["UserID", "MovieID", "Rating"]].copy()
        train_with_cluster["Cluster"] = train_with_cluster["UserID"].map(user_clusters)
        train_with_cluster = train_with_cluster.dropna(subset=["Cluster"])
        train_with_cluster["Cluster"] = train_with_cluster["Cluster"].astype(int)
        cluster_movie_stats = (
            train_with_cluster.groupby(["Cluster", "MovieID"])["Rating"]
            .agg(c_mean="mean", c_count="size")
            .reset_index()
        )
    else:
        cluster_movie_stats = pd.DataFrame(columns=["Cluster", "MovieID", "c_mean", "c_count"])

    return {
        "train": train,
        "catalog": catalog,
        "users": users,
        "user_clusters": user_clusters,
        "u_stats": u_stats,
        "user_seen": user_seen,
        "user_genre_unit": user_genre_unit,
        "user_genre_raw": user_genre_pref,
        "movie_genre_unit": movie_genre_unit,
        "cluster_movie_stats": cluster_movie_stats,
        "reg_model": reg_model,
        "genre_cols": genre_cols,
        "global_mean": global_mean,
    }


def recommander(user_id, n=10, min_ratings=20, genres=None):
    """Retourne les n meilleurs films recommandés pour un utilisateur donné.

    Paramètres
    ----------
    user_id : int
        Identifiant de l'utilisateur (ex: 1 à 6040). Si inconnu, applique une
        stratégie de démarrage à froid basée sur la popularité bayésienne.
    n : int, défaut=10
        Nombre de films à recommander.
    min_ratings : int, défaut=20
        Nombre minimal de notes dans le jeu d'entraînement pour qu'un film soit éligible.
    genres : list[str] | None, défaut=None
        Liste optionnelle de genres à conserver (ex: ["Action", "Sci-Fi"]).

    Retour
    ------
    pandas.DataFrame
        Top-n des films recommandés triés par score décroissant.
    """
    if n <= 0:
        raise ValueError("n doit être strictement positif.")

    ctx = _build_context()
    catalog = ctx["catalog"].copy()
    u_stats = ctx["u_stats"]
    user_clusters = ctx["user_clusters"]

    is_known = user_id in u_stats.index
    seen = ctx["user_seen"].get(user_id, set())

    # Exclure les films déjà notés dans le jeu d'entraînement et les films trop rares
    mask = ~catalog["MovieID"].isin(seen)
    if min_ratings > 0:
        mask &= catalog["movie_count"] >= min_ratings
    if genres:
        wanted = set(genres)
        mask &= catalog["Genres"].apply(lambda g: bool(wanted.intersection(g.split("|"))))

    candidates_idx = np.where(mask.values)[0]
    candidates = catalog.iloc[candidates_idx].copy()
    if candidates.empty:
        return pd.DataFrame(
            columns=[
                "MovieID", "Title", "Genres", "Year",
                "predicted_rating", "cluster_rating", "genre_match",
                "score", "movie_mean", "movie_count",
            ]
        )

    if is_known:
        user_mean = float(u_stats.loc[user_id, "user_mean"])
        user_count = float(u_stats.loc[user_id, "user_count"])
    else:
        user_mean = ctx["global_mean"]
        user_count = float(u_stats["user_count"].median())

    # 1. Prédiction par le modèle de régression (Polynomiale degré 3)
    X_pred = pd.DataFrame({
        "user_mean": user_mean,
        "movie_mean": candidates["movie_bayesian"].values,
        "user_count": user_count,
        "movie_count": candidates["movie_count"].values,
        "Year": candidates["Year"].values,
        "MovieAge": candidates["MovieAge"].values,
    })
    candidates["predicted_rating"] = np.clip(ctx["reg_model"].predict(X_pred), 1.0, 5.0)

    # 2. Score moyen dans le cluster de l'utilisateur (avec lissage vers movie_bayesian)
    cluster_id = int(user_clusters.loc[user_id]) if user_id in user_clusters.index else None
    if cluster_id is not None and not ctx["cluster_movie_stats"].empty:
        c_df = ctx["cluster_movie_stats"]
        c_sub = c_df[c_df["Cluster"] == cluster_id][["MovieID", "c_mean", "c_count"]]
        candidates = candidates.merge(c_sub, on="MovieID", how="left")
        candidates["c_count"] = candidates["c_count"].fillna(0.0)
        candidates["c_mean"] = candidates["c_mean"].fillna(candidates["movie_bayesian"])
        candidates["cluster_rating"] = (
            candidates["c_count"] * candidates["c_mean"] + 10.0 * candidates["movie_bayesian"]
        ) / (candidates["c_count"] + 10.0)
    else:
        candidates["cluster_rating"] = candidates["movie_bayesian"]

    # 3. Similarité cosinus avec le profil de genres aimés de l'utilisateur
    if is_known and user_id in ctx["user_genre_unit"].index:
        u_vec = ctx["user_genre_unit"].loc[user_id].values
        candidates["genre_match"] = ctx["movie_genre_unit"][candidates_idx] @ u_vec
    else:
        candidates["genre_match"] = 0.0

    # Score hybride final ramené sur l'échelle [1, 5]
    if is_known:
        genre_component = 1.0 + 4.0 * candidates["genre_match"]
        candidates["score"] = (
            0.50 * candidates["predicted_rating"]
            + 0.30 * candidates["cluster_rating"]
            + 0.20 * genre_component
        )
    else:
        candidates["score"] = (
            0.50 * candidates["predicted_rating"] + 0.50 * candidates["movie_bayesian"]
        )

    out_cols = [
        "MovieID",
        "Title",
        "Genres",
        "Year",
        "predicted_rating",
        "cluster_rating",
        "genre_match",
        "score",
        "movie_mean",
        "movie_count",
    ]
    res = candidates.sort_values("score", ascending=False).head(n)[out_cols].reset_index(drop=True)
    res["Year"] = res["Year"].astype(int)
    for col in ["predicted_rating", "cluster_rating", "genre_match", "score", "movie_mean"]:
        res[col] = res[col].round(3)
    return res


def get_user_summary(user_id):
    """Retourne les informations de profil, cluster et genres préférés d'un utilisateur."""
    ctx = _build_context()
    is_known = user_id in ctx["u_stats"].index

    info = {
        "user_id": user_id,
        "known": is_known,
        "gender": None,
        "age_label": None,
        "n_ratings_train": 0,
        "mean_rating": ctx["global_mean"],
        "cluster_id": None,
        "cluster_name": "Nouvel utilisateur (démarrage à froid)",
        "top_genres": [],
    }

    if user_id in ctx["users"].index:
        u_row = ctx["users"].loc[user_id]
        info["gender"] = "Homme" if u_row["Gender"] == "M" else "Femme"
        info["age_label"] = AGE_LABELS.get(int(u_row["Age"]), str(u_row["Age"]))

    if is_known:
        info["n_ratings_train"] = int(ctx["u_stats"].loc[user_id, "user_count"])
        info["mean_rating"] = round(float(ctx["u_stats"].loc[user_id, "user_mean"]), 3)
        top_g = ctx["user_genre_raw"].loc[user_id].sort_values(ascending=False).head(3)
        info["top_genres"] = [
            (col.replace("genre_", ""), round(float(val), 3))
            for col, val in top_g.items()
            if val > 0
        ]

    if user_id in ctx["user_clusters"].index:
        cid = int(ctx["user_clusters"].loc[user_id])
        info["cluster_id"] = cid
        info["cluster_name"] = CLUSTER_NAMES.get(cid, f"Cluster {cid}")

    return info


def get_user_history(user_id, n=10):
    """Retourne les n films les mieux notés par l'utilisateur dans le train."""
    ctx = _build_context()
    train = ctx["train"]
    sub = train[train["UserID"] == user_id][["MovieID", "Rating"]].copy()
    if sub.empty:
        return pd.DataFrame(columns=["MovieID", "Title", "Genres", "Year", "Rating"])
    merged = sub.merge(
        ctx["catalog"][["MovieID", "Title", "Genres", "Year"]],
        on="MovieID",
        how="left",
    )
    merged["Year"] = merged["Year"].astype(int)
    return (
        merged.sort_values(["Rating", "Year"], ascending=[False, False])
        .head(n)
        .reset_index(drop=True)
    )


def get_available_users():
    """Retourne la liste triée des identifiants utilisateurs présents dans le train."""
    ctx = _build_context()
    return sorted(ctx["u_stats"].index.astype(int).tolist())


def get_all_genres():
    """Retourne la liste triée des genres disponibles."""
    ctx = _build_context()
    return sorted(c.replace("genre_", "") for c in ctx["genre_cols"])
