"""Prétraitement MovieLens 1M.

Usage :
    python src/preprocessing.py          -> crée data/processed/train.csv et test.csv

Dans un notebook :
    import sys; sys.path.append("..")
    from src.preprocessing import load_data
    X_train, X_test, yr_train, yr_test, yc_train, yc_test = load_data()
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ml-1m"
PROCESSED = ROOT / "data" / "processed"

# Colonnes qui ne sont pas des variables explicatives
NON_FEATURES = ["UserID", "MovieID", "Timestamp", "Rating", "Liked"]


def load_raw():
    """Charge les trois fichiers bruts."""
    ratings = pd.read_csv(
        RAW / "ratings.dat", sep="::", engine="python", encoding="latin-1",
        names=["UserID", "MovieID", "Rating", "Timestamp"],
    )
    movies = pd.read_csv(
        RAW / "movies.dat", sep="::", engine="python", encoding="latin-1",
        names=["MovieID", "Title", "Genres"],
    )
    users = pd.read_csv(
        RAW / "users.dat", sep="::", engine="python", encoding="latin-1",
        names=["UserID", "Gender", "Age", "Occupation", "Zip-code"],
    )
    return ratings, movies, users


def build_features():
    """Fusionne les tables et construit les variables de base."""
    ratings, movies, users = load_raw()

    # Films : année + genres en multi-hot
    movies["Year"] = movies["Title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    genres = movies["Genres"].str.get_dummies(sep="|").add_prefix("genre_")
    movies = pd.concat([movies[["MovieID", "Year"]], genres], axis=1)

    # Utilisateurs : genre binaire + métier en one-hot (Zip-code ignoré)
    users["Gender_M"] = (users["Gender"] == "M").astype(int)
    occupations = pd.get_dummies(users["Occupation"], prefix="occ").astype(int)
    users = pd.concat([users[["UserID", "Gender_M", "Age"]], occupations], axis=1)

    df = ratings.merge(users, on="UserID").merge(movies, on="MovieID")

    # Variables temporelles
    df["RatingYear"] = pd.to_datetime(df["Timestamp"], unit="s").dt.year
    df["MovieAge"] = df["RatingYear"] - df["Year"]

    # Cible de classification
    df["Liked"] = (df["Rating"] >= 4).astype(int)
    return df


def add_target_stats(train, test, key, prefix, n_splits=5):
    """Ajoute <prefix>_mean et <prefix>_count, calculées sur le train seulement.

    - train : moyenne out-of-fold (une ligne n'influence jamais sa propre moyenne)
    - test  : moyenne sur tout le train
    - clé inconnue : moyenne globale du train
    """
    global_mean = train["Rating"].mean()
    mean_col, count_col = f"{prefix}_mean", f"{prefix}_count"
    mean_pos = train.columns.get_loc(mean_col) if mean_col in train else None

    train[mean_col] = np.nan
    mean_pos = train.columns.get_loc(mean_col)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for fit_idx, apply_idx in kf.split(train):
        means = train.iloc[fit_idx].groupby(key)["Rating"].mean()
        train.iloc[apply_idx, mean_pos] = train.iloc[apply_idx][key].map(means).values
    train[mean_col] = train[mean_col].fillna(global_mean)

    means_full = train.groupby(key)["Rating"].mean()
    test[mean_col] = test[key].map(means_full).fillna(global_mean)

    counts = train.groupby(key)["Rating"].size()
    train[count_col] = train[key].map(counts)
    test[count_col] = test[key].map(counts).fillna(0)


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)

    df = build_features()
    print("Données fusionnées :", df.shape)

    # Séparation AVANT tout calcul de statistiques (évite les fuites de données)
    train, test = train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=df["Liked"]
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    add_target_stats(train, test, key="UserID", prefix="user")
    add_target_stats(train, test, key="MovieID", prefix="movie")

    train.to_csv(PROCESSED / "train.csv", index=False)
    test.to_csv(PROCESSED / "test.csv", index=False)

    n_features = len([c for c in train.columns if c not in NON_FEATURES])
    print(f"Train : {train.shape} | Test : {test.shape} | Variables : {n_features}")
    print("Fichiers créés dans", PROCESSED)


def load_data():
    """Retourne X_train, X_test, y_reg_train, y_reg_test, y_cls_train, y_cls_test."""
    train = pd.read_csv(PROCESSED / "train.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    features = [c for c in train.columns if c not in NON_FEATURES]
    return (
        train[features], test[features],
        train["Rating"], test["Rating"],
        train["Liked"], test["Liked"],
    )


if __name__ == "__main__":
    main()