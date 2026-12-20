
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "ml-1m"
PROCESSED = ROOT / "data" / "processed"
TRAIN_PATH = PROCESSED / "train.csv"
CLUSTERS_PATH = PROCESSED / "user_clusters.csv"
MODEL_PATH = ROOT / "models" / "regression_poly3.joblib"

SEGMENTS = {
    0: "Famille et animation",
    1: "Drame, comédie et romance",
    2: "Action et science-fiction",
}

GENRE_ICONS = {
    "Action": "💥", "Adventure": "🧭", "Animation": "🎨",
    "Children's": "🧸", "Comedy": "😂", "Crime": "🕶️",
    "Documentary": "🎥", "Drama": "🎭", "Fantasy": "🧙",
    "Film-Noir": "🎞️", "Horror": "👻", "Musical": "🎵",
    "Mystery": "🔍", "Romance": "❤️", "Sci-Fi": "🚀",
    "Thriller": "🔪", "War": "⚔️", "Western": "🤠",
}

HAS_BADGE = hasattr(st, "badge")

st.set_page_config(
    page_title="Recommandation de films",
    layout="wide"
)


# ----------------------------------------------------------------
# UTILITAIRES
# ----------------------------------------------------------------

def badge(text, color="green"):
    """Pastille colorée si Streamlit la gère."""
    return f":{color}-badge[{text}]" if HAS_BADGE else f"**{text}**"


def clean_title(title):
    """Matrix, The (1999) devient The Matrix."""
    title = re.sub(r"\s*\(\d{4}\)\s*$", "", title)
    m = re.match(r"^(.*), (The|A|An)$", title)
    return f"{m.group(2)} {m.group(1)}" if m else title


def fmt_note(x):
    return f"{x:.1f}".replace(".", ",")


def check_files():
    """Vérifie les fichiers indispensables."""
    needed = {
        RAW / "ratings.dat": r"python src\download_data.py",
        RAW / "movies.dat": r"python src\download_data.py",
        TRAIN_PATH: r"python src\preprocessing.py",
    }

    missing = [(p, c) for p, c in needed.items() if not p.exists()]

    for p, c in missing:
        st.error(f"Fichier introuvable : {p.name}. Lance : `{c}`")

    if missing:
        st.stop()


# ----------------------------------------------------------------
# CHARGEMENT DES DONNÉES
# ----------------------------------------------------------------

@st.cache_resource(show_spinner="Chargement des données...")
def load_data():

    ratings = pd.read_csv(
        RAW / "ratings.dat",
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["UserID", "MovieID", "Rating", "Timestamp"],
    )

    movies = pd.read_csv(
        RAW / "movies.dat",
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["MovieID", "Title", "Genres"],
    )

    movies["Year"] = movies["Title"].str.extract(
        r"\((\d{4})\)\s*$"
    )[0].astype(float)

    movies["GenreList"] = movies["Genres"].str.split("|")

    # Statistiques calculées sur le train uniquement
    train = pd.read_csv(
        TRAIN_PATH,
        usecols=["UserID", "MovieID", "Rating", "RatingYear"]
    )

    user_stats = train.groupby("UserID")["Rating"].agg(
        user_mean="mean",
        user_count="size"
    )

    movie_stats = train.groupby("MovieID")["Rating"].agg(
        movie_mean="mean",
        movie_count="size"
    )

    rating_year = int(train["RatingYear"].mode().iloc[0])
    global_mean = float(train["Rating"].mean())

    # Segments et part de films aimés par segment
    clusters, seg_stats = None, None

    if CLUSTERS_PATH.exists():

        clusters = pd.read_csv(CLUSTERS_PATH).set_index(
            "UserID"
        )["Cluster"]

        t = train.join(clusters, on="UserID")
        t["Liked"] = t["Rating"] >= 4

        seg_stats = t.groupby(
            ["Cluster", "MovieID"]
        )["Liked"].agg(
            seg_n="size",
            seg_like="mean"
        )

    return {
        "ratings": ratings,
        "movies": movies,
        "user_stats": user_stats,
        "movie_stats": movie_stats,
        "rating_year": rating_year,
        "global_mean": global_mean,
        "clusters": clusters,
        "seg_stats": seg_stats,
    }


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


# ----------------------------------------------------------------
# CALCULS
# ----------------------------------------------------------------

def genre_shares(urat, movies):
    """Part des films notés par l'utilisateur appartenant à chaque genre."""

    r = urat.merge(
        movies[["MovieID", "GenreList"]],
        on="MovieID"
    ).explode("GenreList")

    return (
        r.groupby("GenreList").size() / len(urat)
    ).sort_values(ascending=False)


def recommend(uid, urat, d, bundle):
    """Films non vus, classés par note prédite."""

    movies = d["movies"]

    # Exclure les films déjà notés
    cand = movies[
        ~movies["MovieID"].isin(urat["MovieID"])
    ].copy()

    # Ajouter les statistiques des films
    cand = cand.join(d["movie_stats"], on="MovieID")

    cand["movie_count"] = cand["movie_count"].fillna(0)

    cand["movie_mean"] = cand["movie_mean"].fillna(
        d["global_mean"]
    )

    if cand.empty:
        return cand

    # Statistiques utilisateur
    us = d["user_stats"]

    cand["user_mean"] = us["user_mean"].get(
        uid, d["global_mean"]
    )

    cand["user_count"] = us["user_count"].get(uid, 0)

    # Préparation des variables
    cand["Year"] = cand["Year"].fillna(
        cand["Year"].median()
    )

    cand["MovieAge"] = d["rating_year"] - cand["Year"]

    # Prédiction avec la régression polynomiale
    if bundle is not None:

        cand["Pred"] = np.clip(
            bundle["model"].predict(
                cand[bundle["columns"]]
            ),
            1,
            5
        )

    else:
        # Solution de secours si le modèle est absent
        cand["Pred"] = cand["movie_mean"]

    # Classement décroissant
    return cand.sort_values(
        "Pred",
        ascending=False
    )


def segment_like(d, cluster, movie_id):
    """Part de films aimés dans le segment."""

    ss = d["seg_stats"]

    if ss is None or cluster is None:
        return None

    try:
        row = ss.loc[(cluster, movie_id)]
    except KeyError:
        return None

    return (
        float(row["seg_like"])
        if row["seg_n"] >= 20
        else None
    )


# ----------------------------------------------------------------
# AFFICHAGE DES CARTES
# ----------------------------------------------------------------

def render_card(row, favorites, cluster, d):

    genres = row.GenreList

    with st.container(border=True):

        st.markdown(
            f"<div style='font-size:2rem'>"
            f"{GENRE_ICONS.get(genres[0], '🎬')}"
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown(f"**{clean_title(row.Title)}**")

        st.caption(
            f"{int(row.Year)} · {', '.join(genres)}"
        )

        st.progress(
            float(row.Pred) / 5,
            text=f"{fmt_note(row.Pred)} / 5"
        )

        share = segment_like(
            d, cluster, row.MovieID
        )

        if share is not None:
            st.markdown(
                badge(
                    f"Aimé par {share * 100:.0f} % de votre segment",
                    "green"
                )
            )

        matched = [
            g for g in genres if g in favorites
        ]

        if matched:
            st.caption(
                f"Vos genres favoris : {', '.join(matched)}"
            )
        else:
            st.markdown(
                badge("Découverte", "orange")
                + " Hors de vos genres favoris"
            )


# ----------------------------------------------------------------
# PAGE RECOMMANDATION
# ----------------------------------------------------------------

check_files()

d = load_data()
bundle = load_model()

st.session_state.setdefault("uid", 1234)


def random_user():
    st.session_state["uid"] = int(
        np.random.randint(1, 6041)
    )


left, right = st.columns(
    [1, 3],
    gap="large"
)


# ----------------------------------------------------------------
# COLONNE GAUCHE : PROFIL UTILISATEUR
# ----------------------------------------------------------------

with left:

    st.number_input(
        "Utilisateur (UserID)",
        min_value=1,
        max_value=6040,
        step=1,
        key="uid"
    )

    st.button(
        "Utilisateur au hasard",
        on_click=random_user
    )

    uid = int(st.session_state["uid"])

    urat = d["ratings"][
        d["ratings"]["UserID"] == uid
    ]

    if urat.empty:
        st.warning(
            "Cet utilisateur n'existe pas dans les données."
        )
        st.stop()

    cluster = None

    if (
        d["clusters"] is not None
        and uid in d["clusters"].index
    ):
        cluster = int(
            d["clusters"].loc[uid]
        )

    if cluster is not None:
        st.markdown(
            badge(
                f"Segment : {SEGMENTS[cluster]}",
                "blue"
            )
        )

    st.metric(
        "Films notés",
        len(urat)
    )

    st.metric(
        "Note moyenne",
        fmt_note(urat["Rating"].mean())
    )

    st.markdown("**Profil de goûts**")

    shares = genre_shares(
        urat,
        d["movies"]
    )

    for genre, value in shares.head(5).items():

        st.caption(
            f"{genre} : {value * 100:.0f} %"
        )

        st.progress(
            min(float(value), 1.0)
        )

    st.caption(
        "Part des films notés appartenant au genre"
    )

    favorites = list(
        shares.head(3).index
    )


# ----------------------------------------------------------------
# COLONNE DROITE : RECOMMANDATIONS
# ----------------------------------------------------------------

with right:

    st.subheader(
        f"Recommandations pour l'utilisateur {uid}"
    )

    if bundle is None:
        st.warning(
            "Modèle de régression introuvable "
            "(models/regression_poly3.joblib). "
            "Ouvre notebooks/03_Regression.ipynb "
            "et clique sur Run All. "
            "En attendant, les films sont classés "
            "par note moyenne."
        )

    if d["clusters"] is None:
        st.warning(
            "Fichier user_clusters.csv introuvable : "
            "exécute les cellules 1 à 5 de "
            "notebooks/05_Clustering.ipynb "
            "pour afficher le segment."
        )

    all_genres = sorted({
        g
        for lst in d["movies"]["GenreList"]
        for g in lst
    })

    # Deux filtres uniquement
    c1, c2 = st.columns([2, 1])

    selected = c1.multiselect(
        "Filtrer par genre",
        all_genres
    )

    n_films = c2.slider(
        "Nombre de films",
        1,
        20,
        9
    )

    # Calcul des recommandations
    cand = recommend(
        uid,
        urat,
        d,
        bundle
    )

    # Filtrage par genre
    if selected and not cand.empty:
        cand = cand[
            cand["GenreList"].apply(
                lambda lst: any(
                    g in lst for g in selected
                )
            )
        ]

    # Affichage des recommandations
    if cand.empty:

        st.info(
            "Aucun film ne correspond à ces critères."
        )

    else:

        for i, row in enumerate(
            cand.head(n_films).itertuples()
        ):

            if i % 3 == 0:
                cols = st.columns(3)

            with cols[i % 3]:
                render_card(
                    row,
                    favorites,
                    cluster,
                    d
                )

    label = (
        "Note prédite par la polynomiale de degré 3"
        if bundle is not None
        else "Note moyenne du film (modèle absent)"
    )

    st.caption(
        f"{label}. Films déjà notés par l'utilisateur exclus."
    )
