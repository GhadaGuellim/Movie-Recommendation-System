"""
Interface Streamlit - MovieLens
Régression, Clustering et Recommandation.

Lancement : streamlit run app.py
"""
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ================= CONFIGURATION =================
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw" / "ml-1m"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
TRAIN_PATH = PROCESSED_DIR / "train.csv"
CLUSTERS_PATH = PROCESSED_DIR / "user_clusters.csv"
MODEL_PATH = ROOT / "models" / "regression_poly3.joblib"

CLUSTER_NAMES = {0: "Famille et animation", 1: "Drame, comédie et romance",
                 2: "Action et science-fiction"}
AGE_LABELS = {1: "Moins de 18 ans", 18: "18-24 ans", 25: "25-34 ans", 35: "35-44 ans",
              45: "45-49 ans", 50: "50-55 ans", 56: "56 ans et plus"}
GENRE_ICONS = {
    "Action": "💥", "Adventure": "🧭", "Animation": "🎨", "Children's": "🧸",
    "Comedy": "😂", "Crime": "🕶️", "Documentary": "🎥", "Drama": "🎭",
    "Fantasy": "🧙", "Film-Noir": "🎞️", "Horror": "👻", "Musical": "🎵",
    "Mystery": "🔍", "Romance": "❤️", "Sci-Fi": "🚀", "Thriller": "🎬",
    "War": "⚔️", "Western": "🤠",
}
MIN_NOTES = 50  # minimum de notes (train) pour qu'un film soit recommandé
HAS_BADGE = hasattr(st, "badge")

st.set_page_config(page_title="MovieLens - Projet ML", page_icon="🎬", layout="wide")


# ================= CHARGEMENT =================
def load_raw_file(filename, columns):
    path = RAW_DIR / filename
    if not path.exists():
        return None
    return pd.read_csv(path, sep="::", encoding="latin-1", header=None,
                       engine="python", names=columns)


@st.cache_data
def load_ratings():
    return load_raw_file("ratings.dat", ["UserID", "MovieID", "Rating", "Timestamp"])


@st.cache_data
def load_movies():
    df = load_raw_file("movies.dat", ["MovieID", "Title", "Genres"])
    if df is not None:
        df["Year"] = pd.to_numeric(df["Title"].str.extract(r"\((\d{4})\)\s*$")[0],
                                   errors="coerce")
        df["GenreList"] = df["Genres"].str.split("|")
    return df


@st.cache_data
def load_users():
    return load_raw_file("users.dat", ["UserID", "Gender", "Age", "Occupation", "Zip-code"])


@st.cache_data
def load_csv(path):
    return pd.read_csv(path) if Path(path).exists() else None


@st.cache_resource
def load_regression_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


# ================= UTILITAIRES =================
def show_image(filename, caption=None):
    path = RESULTS_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


def table(df):
    st.dataframe(df, width="stretch", hide_index=True)


def clean_title(title):
    title = re.sub(r"\s*\(\d{4}\)\s*$", "", title)
    m = re.match(r"^(.*), (The|A|An)$", title)
    return f"{m.group(2)} {m.group(1)}" if m else title


def fr(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


def badge(text, color="green"):
    return f":{color}-badge[{text}]" if HAS_BADGE else f"**{text}**"


# ================= ACCUEIL =================
def page_accueil():
    st.title("🎬 MovieLens")
    st.subheader("Système de recommandation de films")
    st.write("Ce projet utilise plusieurs algorithmes pour analyser les préférences "
             "des utilisateurs et proposer des recommandations de films.")

    ratings, users, movies = load_ratings(), load_users(), load_movies()
    if any(x is None for x in [ratings, users, movies]):
        st.warning("Données brutes introuvables.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Nombre de notes", f"{len(ratings):,}")
    c2.metric("Utilisateurs", f"{len(users):,}")
    c3.metric("Films", f"{len(movies):,}")

    st.divider()
    st.subheader("Les méthodes utilisées")
    c1, c2 = st.columns(2)
    c1.info("📈 Régression\n\nPrédiction des notes.")
    c2.info("🧩 Clustering\n\nSegmentation des utilisateurs.")
    st.success("Notre objectif : construire un système de recommandation personnalisé.")


# ================= DONNEES =================
def page_donnees():
    st.header("📊 Données et analyse exploratoire")
    ratings, movies = load_ratings(), load_movies()
    if ratings is None or movies is None:
        st.warning("Données introuvables.")
        return

    st.metric("Note moyenne globale", f"{ratings['Rating'].mean():.3f} / 5")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Distribution des notes")
        st.bar_chart(ratings["Rating"].value_counts().sort_index())
    with c2:
        st.subheader("Nombre de notes par genre")
        exploded = movies.explode("GenreList")[["MovieID", "GenreList"]]
        merged = ratings[["MovieID"]].merge(exploded, on="MovieID", how="left")
        st.bar_chart(merged["GenreList"].value_counts())

    st.subheader("Visualisations EDA")
    images = [("01_distribution_notes.png", "Distribution des notes"),
              ("02_activite_popularite.png", "Activité et popularité"),
              ("03_genres.png", "Analyse des genres"),
              ("04_profil_utilisateurs.png", "Profil des utilisateurs")]
    cols = st.columns(2)
    for i, (filename, caption) in enumerate(images):
        with cols[i % 2]:
            show_image(filename, caption)


# ================= REGRESSION =================
def page_regression():
    st.header("📈 Régression : prédiction des notes")
    df = load_csv(RESULTS_DIR / "regression_results.csv")
    if df is None:
        st.warning("Fichier regression_results.csv introuvable.")
        return

    df = df.sort_values("RMSE").reset_index(drop=True)
    best = df.iloc[0]
    st.success(f"Meilleur modèle : {best['Modèle']} (RMSE = {best['RMSE']:.4f}, "
               f"MAE = {best['MAE']:.4f}, R² = {best['R²']:.4f})")
    table(df)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("RMSE par modèle")
        st.bar_chart(df.set_index("Modèle")["RMSE"])
    with c2:
        show_image("05_regression_rmse.png", "Comparaison RMSE")


# ================= CLUSTERING =================
def page_clustering():
    st.header("🧩 Clustering des utilisateurs")
    tab1, tab2 = st.tabs(["K-Means", "DBSCAN"])

    with tab1:
        st.subheader("K-Means et K-Means++")
        st.write("Les segments sont créés avec **K-Means++** (K = 3).")
        comparaison = load_csv(RESULTS_DIR / "clustering_results.csv")
        if comparaison is None:
            st.warning("Exécutez notebooks/05_Comparison.ipynb.")
        else:
            table(comparaison)
        c1, c2 = st.columns(2)
        with c1:
            show_image("07_coude_silhouette.png", "Méthode du coude et silhouette")
        with c2:
            show_image("08_clusters_pca.png", "Projection PCA")

        clusters, users = load_csv(CLUSTERS_PATH), load_users()
        if clusters is None:
            st.warning("user_clusters.csv introuvable.")
        else:
            counts = clusters["Cluster"].value_counts()
            st.subheader("Répartition des segments")
            table(pd.DataFrame([
                {"Cluster": cid,
                 "Segment": CLUSTER_NAMES.get(cid, f"Cluster {cid}"),
                 "Utilisateurs": int(counts[cid]),
                 "Part (%)": round(100 * counts[cid] / len(clusters), 2)}
                for cid in sorted(counts.index)
            ]))

            st.subheader("Consulter un utilisateur")
            uid = st.selectbox("UserID", sorted(clusters["UserID"].astype(int).tolist()))
            cid = int(clusters.loc[clusters["UserID"] == uid, "Cluster"].iloc[0])

            gender = age = "Indisponible"
            if users is not None:
                match = users[users["UserID"] == uid]
                if not match.empty:
                    user = match.iloc[0]
                    gender = "Homme" if user["Gender"] == "M" else "Femme"
                    age = AGE_LABELS.get(int(user["Age"]), str(user["Age"]))

            c1, c2, c3 = st.columns([2, 1, 1])
            infos = [
                ("Cluster", f"{cid} - {CLUSTER_NAMES.get(cid, 'Autre')}"),
                ("Genre", gender),
                ("Âge", age),
            ]
            for col, (titre, valeur) in zip((c1, c2, c3), infos):
                col.caption(titre)
                col.markdown(f"### {valeur}")
    with tab2:
        show_image("09_dbscan_kdistance.png", "Courbe des k-distances")
        dbscan = load_csv(RESULTS_DIR / "dbscan_results.csv")
        if dbscan is None:
            st.warning("dbscan_results.csv introuvable.")
        else:
            table(dbscan)
        st.info("Un eps trop petit augmente le nombre de points classés comme bruit. "
                "Un eps trop grand peut fusionner les groupes.")
        st.caption("Score silhouette de K-Means (K=3) : 0,124.")


# ================= MOTEUR DE RECOMMANDATION =================
@st.cache_resource(show_spinner="Chargement des données de recommandation...")
def load_recommendation_data():
    ratings, movies = load_ratings(), load_movies()
    users, clusters = load_users(), load_csv(CLUSTERS_PATH)
    if ratings is None or movies is None or not TRAIN_PATH.exists():
        return None

    train = pd.read_csv(TRAIN_PATH, usecols=["UserID", "MovieID", "Rating", "RatingYear"])
    cluster_series = segment_stats = None
    if clusters is not None:
        cluster_series = clusters.set_index("UserID")["Cluster"]
        temp = train.join(cluster_series, on="UserID")
        temp["Liked"] = (temp["Rating"] >= 4).astype(int)
        segment_stats = temp.groupby(["Cluster", "MovieID"])["Liked"].agg(
            seg_n="size", seg_like="mean")

    return {
        "ratings": ratings, "movies": movies, "users": users,
        "user_stats": train.groupby("UserID")["Rating"].agg(
            user_mean="mean", user_count="size"),
        "movie_stats": train.groupby("MovieID")["Rating"].agg(
            movie_mean="mean", movie_count="size"),
        "global_mean": float(train["Rating"].mean()),
        "rating_year": int(train["RatingYear"].mode().iloc[0]),
        "clusters": cluster_series, "segment_stats": segment_stats,
    }


def genre_preferences(user_ratings, movies):
    history = user_ratings.merge(movies[["MovieID", "GenreList"]],
                                 on="MovieID").explode("GenreList")
    counts = history.groupby("GenreList").size()
    return (counts / counts.sum()).sort_values(ascending=False)


def recommendations(uid, user_ratings, data, bundle, cluster):
    movies = data["movies"]
    cand = movies[~movies["MovieID"].isin(user_ratings["MovieID"])]
    cand = cand.join(data["movie_stats"], on="MovieID")
    cand = cand[cand["movie_count"] >= MIN_NOTES].copy()
    if cand.empty:
        return cand

    us = data["user_stats"]
    cand["user_mean"] = us["user_mean"].get(uid, data["global_mean"])
    cand["user_count"] = us["user_count"].get(uid, 0)
    cand["Year"] = cand["Year"].fillna(cand["Year"].median())
    cand["MovieAge"] = data["rating_year"] - cand["Year"]

    if bundle is not None:
        cand["Pred"] = np.clip(bundle["model"].predict(cand[bundle["columns"]]), 1, 5)
    else:
        cand["Pred"] = cand["movie_mean"]

    cand["SegLike"] = np.nan
    seg = data["segment_stats"]
    if seg is not None and cluster in seg.index.get_level_values("Cluster"):
        cand = cand.join(seg.xs(cluster, level="Cluster"), on="MovieID")
        cand["SegLike"] = cand["seg_like"].where(cand["seg_n"] >= 20)
    return cand.sort_values("Pred", ascending=False)


def render_card(row, favorites):
    genres = row.GenreList
    with st.container(border=True):
        st.markdown(f"<div style='font-size:2rem'>{GENRE_ICONS.get(genres[0], '🎬')}</div>",
                    unsafe_allow_html=True)
        st.markdown(f"**{clean_title(row.Title)}**")
        st.caption(f"{int(row.Year)} · {', '.join(genres)}")
        st.progress(float(row.Pred) / 5, text=f"{fr(row.Pred)} / 5")
        if pd.notna(row.SegLike):
            st.markdown(badge(f"Aimé par {row.SegLike * 100:.0f} % de votre segment"))
        matched = [g for g in genres if g in favorites]
        if matched:
            st.caption(f"Vos genres favoris : {', '.join(matched)}")
        else:
            st.markdown(badge("Découverte", "orange") + " Hors de vos genres favoris")


def random_user():
    st.session_state["reco_uid"] = int(np.random.randint(1, 6041))


# ================= RECOMMANDATION =================
def page_recommandation():
    st.header("🎬 Recommandation de films")
    st.write("Choisissez un utilisateur : son profil de goûts, son segment et les films "
             "recommandés (avec l'explication de chaque choix) s'affichent automatiquement.")
    with st.expander("Comment sont choisis les films ?"):
        st.write(f"""
- Seuls les films que l'utilisateur **n'a pas encore notés** sont candidats, avec au moins **{MIN_NOTES} notes**.
- La **régression polynomiale de degré 3** prédit la note de chacun.
- Les films sont classés par **note prédite** décroissante.
- Les explications viennent des données : utilisateurs du même segment (K-Means) et genres préférés.
""")

    try:
        data = load_recommendation_data()
    except Exception as error:
        st.error(f"Impossible de charger les données : {error}")
        return
    if data is None:
        st.error("Données manquantes : lancez python src\\download_data.py puis "
                 "python src\\preprocessing.py.")
        return

    bundle = load_regression_model()
    st.session_state.setdefault("reco_uid", 1234)
    left, right = st.columns([1, 3], gap="large")

    with left:
        st.number_input("Utilisateur (UserID)", 1, 6040, step=1, key="reco_uid")
        st.button("Utilisateur au hasard", on_click=random_user)
        uid = int(st.session_state["reco_uid"])

        user_ratings = data["ratings"][data["ratings"]["UserID"] == uid]
        if user_ratings.empty:
            st.warning("Cet utilisateur n'existe pas dans les données.")
            return

        cluster = None
        if data["clusters"] is not None and uid in data["clusters"].index:
            cluster = int(data["clusters"].loc[uid])
            st.markdown(badge(f"Segment : {CLUSTER_NAMES.get(cluster, 'Autre')}", "blue"))

        users = data["users"]
        if users is not None:
            match = users[users["UserID"] == uid]
            if not match.empty:
                info = match.iloc[0]
                gender = "Homme" if info["Gender"] == "M" else "Femme"
                st.caption(f"{gender} · {AGE_LABELS.get(int(info['Age']), info['Age'])}")

        st.metric("Films notés", len(user_ratings))
        st.metric("Note moyenne", fr(user_ratings["Rating"].mean(), 2))

        st.markdown("**Profil de goûts**")
        preferences = genre_preferences(user_ratings, data["movies"])
        for genre, value in preferences.head(5).items():
            st.caption(f"{genre} : {value * 100:.0f} %")
            st.progress(min(float(value), 1.0))
        st.caption("Part de chaque genre dans les films notés")
        favorites = list(preferences.head(3).index)

    with right:
        st.subheader(f"Recommandations pour l'utilisateur {uid}")
        if bundle is None:
            st.warning("Modèle introuvable : exécutez notebooks/03_Regression.ipynb. "
                       "La note moyenne des films est utilisée.")
        if data["clusters"] is None:
            st.warning("user_clusters.csv introuvable : exécutez 05_Clustering.ipynb.")

        all_genres = sorted({g for lst in data["movies"]["GenreList"] for g in lst})
        c1, c2 = st.columns([2, 1])
        selected = c1.multiselect("Filtrer par genre", all_genres)
        n_films = c2.slider("Nombre de films", 1, 20, 9)

        try:
            cand = recommendations(uid, user_ratings, data, bundle, cluster)
        except Exception as error:
            st.error(f"Une erreur est survenue : {error}")
            return
        if selected and not cand.empty:
            cand = cand[cand["GenreList"].apply(lambda lst: any(g in lst for g in selected))]

        if cand.empty:
            st.info("Aucun film ne correspond à ces critères.")
        else:
            st.caption(f"{len(cand)} films disponibles après filtrage.")
            for i, row in enumerate(cand.head(n_films).itertuples()):
                if i % 3 == 0:
                    cols = st.columns(3)
                with cols[i % 3]:
                    render_card(row, favorites)

        label = ("Note prédite par la polynomiale de degré 3" if bundle is not None
                 else "Note moyenne du film (modèle absent)")
        st.caption(f"{label}. Les films déjà notés ne sont jamais proposés.")

        with st.expander("🎞️ Films que cet utilisateur a aimés"):
            liked = user_ratings[user_ratings["Rating"] >= 4].merge(
                data["movies"][["MovieID", "Title", "Genres"]], on="MovieID", how="left"
            ).sort_values("Rating", ascending=False)
            if liked.empty:
                st.info("Aucun film noté 4 ou plus dans l'historique.")
            else:
                history = liked[["Title", "Genres", "Rating"]].copy()
                history["Title"] = history["Title"].apply(clean_title)
                table(history)


# ================= NAVIGATION =================
PAGES = {
    "🏠 Accueil": page_accueil,
    "📊 Données": page_donnees,
    "📈 Régression": page_regression,
    "🧩 Clustering": page_clustering,
    "🎬 Recommandation": page_recommandation,
}

st.sidebar.title("🎬 MovieLens")
selection = st.sidebar.radio("Navigation", list(PAGES.keys()))
PAGES[selection]()