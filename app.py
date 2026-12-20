"""Interface Streamlit pour explorer les résultats du projet MovieLens 1M.

Lancement :
    streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw" / "ml-1m"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

CLUSTER_NAMES = {
    0: "Famille et animation",
    1: "Drame, comédie et romance",
    2: "Action et science-fiction",
}

AGE_LABELS = {
    1: "Moins de 18 ans",
    18: "18-24 ans",
    25: "25-34 ans",
    35: "35-44 ans",
    45: "45-49 ans",
    50: "50-55 ans",
    56: "56 ans et plus",
}

st.set_page_config(
    page_title="MovieLens 1M — Projet ML",
    page_icon="🎬",
    layout="wide",
)


@st.cache_data
def load_ratings():
    """Charge la table des notes brutes MovieLens 1M."""
    path = RAW_DIR / "ratings.dat"
    if not path.exists():
        return None
    return pd.read_csv(
        path,
        sep="::",
        encoding="latin-1",
        header=None,
        engine="python",
        names=["UserID", "MovieID", "Rating", "Timestamp"],
    )


@st.cache_data
def load_movies():
    """Charge la table des films bruts MovieLens 1M."""
    path = RAW_DIR / "movies.dat"
    if not path.exists():
        return None
    return pd.read_csv(
        path,
        sep="::",
        encoding="latin-1",
        header=None,
        engine="python",
        names=["MovieID", "Title", "Genres"],
    )


@st.cache_data
def load_users():
    """Charge la table des utilisateurs bruts MovieLens 1M."""
    path = RAW_DIR / "users.dat"
    if not path.exists():
        return None
    return pd.read_csv(
        path,
        sep="::",
        encoding="latin-1",
        header=None,
        engine="python",
        names=["UserID", "Gender", "Age", "Occupation", "Zip-code"],
    )


@st.cache_data
def load_user_clusters():
    """Charge les affectations de clusters K-Means par utilisateur."""
    path = PROCESSED_DIR / "user_clusters.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_regression_results():
    """Charge le tableau comparatif des modèles de régression."""
    path = RESULTS_DIR / "regression_results.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_dbscan_results():
    """Charge les résultats de la grille DBSCAN."""
    path = RESULTS_DIR / "dbscan_results.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_classification_results():
    """Charge le tableau comparatif des modèles de classification."""
    path = RESULTS_DIR / "classification_results.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def show_image_if_exists(filename: str, caption: str | None = None) -> None:
    """Affiche une image du dossier results si elle est présente."""
    img_path = RESULTS_DIR / filename
    if img_path.exists():
        st.image(str(img_path), caption=caption, width="stretch")


def page_accueil() -> None:
    """Page 1 : présentation synthétique et chiffres clés du dataset."""
    st.title("🎬 MovieLens 1M — Système de recommandation")
    st.write(
        "Exploration du jeu de données MovieLens 1M et comparaison des modèles "
        "de régression et de clustering pour la recommandation de films."
    )

    ratings = load_ratings()
    users = load_users()
    movies = load_movies()

    if ratings is None or users is None or movies is None:
        st.warning(
            "Données brutes introuvables dans `data/raw/ml-1m/`. "
            "Lancez : `python src\\download_data.py`"
        )
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Nombre de notes", f"{len(ratings):,}".replace(",", " "))
    col2.metric("Nombre d'utilisateurs", f"{len(users):,}".replace(",", " "))
    col3.metric("Nombre de films", f"{len(movies):,}".replace(",", " "))


def page_donnees() -> None:
    """Page 2 : statistiques descriptives et graphiques exploratoires."""
    st.header("Données et analyse exploratoire")

    ratings = load_ratings()
    movies = load_movies()

    if ratings is None or movies is None:
        st.warning(
            "Données brutes introuvables dans `data/raw/ml-1m/`. "
            "Lancez : `python src\\download_data.py`"
        )
        return

    # Indicateur global et distribution des notes
    st.metric("Note moyenne globale", f"{ratings['Rating'].mean():.3f} / 5")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Distribution des notes")
        dist_notes = ratings["Rating"].value_counts().sort_index()
        st.bar_chart(dist_notes)

    with col_right:
        st.subheader("Nombre de notes par genre")
        genres_exploded = movies.assign(Genre=movies["Genres"].str.split("|")).explode("Genre")
        ratings_genres = ratings[["MovieID"]].merge(
            genres_exploded[["MovieID", "Genre"]], on="MovieID", how="left"
        )
        genre_counts = ratings_genres["Genre"].value_counts().sort_values(ascending=False)
        st.bar_chart(genre_counts)

    # Graphiques enregistrés lors de l'EDA
    eda_images = [
        ("01_distribution_notes.png", "Distribution des notes"),
        ("02_activite_popularite.png", "Activité des utilisateurs et popularité des films"),
        ("03_genres.png", "Analyse par genre"),
        ("04_profil_utilisateurs.png", "Profil des utilisateurs"),
    ]
    img_cols = st.columns(2)
    for idx, (fname, caption) in enumerate(eda_images):
        with img_cols[idx % 2]:
            show_image_if_exists(fname, caption=caption)


def page_regression() -> None:
    """Page 3 : résultats et comparaison des modèles de régression."""
    st.header("Régression (prédiction des notes)")

    reg_df = load_regression_results()
    if reg_df is None:
        st.warning(
            "Fichier `results/regression_results.csv` introuvable. "
            "Vérifiez que `python src\\preprocessing.py` a bien été exécuté puis "
            "lancez le notebook `notebooks/03_Regression.ipynb`."
        )
        return

    reg_sorted = reg_df.sort_values("RMSE").reset_index(drop=True)
    best_row = reg_sorted.iloc[0]

    st.success(
        f"Meilleur modèle : **{best_row['Modèle']}** "
        f"(RMSE = {best_row['RMSE']:.4f}, MAE = {best_row['MAE']:.4f}, R² = {best_row['R²']:.4f})."
    )

    st.dataframe(reg_sorted, width="stretch", hide_index=True)

    col_chart, col_img = st.columns(2)
    with col_chart:
        st.subheader("RMSE par modèle")
        st.bar_chart(reg_sorted.set_index("Modèle")["RMSE"])
    with col_img:
        show_image_if_exists("05_regression_rmse.png", caption="Comparaison RMSE (03_Regression.ipynb)")


def page_clustering() -> None:
    """Page 4 : segmentation des utilisateurs (K-Means et DBSCAN)."""
    st.header("Clustering des utilisateurs")
    tab_kmeans, tab_dbscan = st.tabs(["K-Means", "DBSCAN"])

    with tab_kmeans:
        c1, c2 = st.columns(2)
        with c1:
            show_image_if_exists("07_coude_silhouette.png", caption="Méthode du coude et silhouette")
        with c2:
            show_image_if_exists("08_clusters_pca.png", caption="Projection PCA des clusters")

        clusters_df = load_user_clusters()
        users_df = load_users()

        if clusters_df is None:
            st.warning(
                "Fichier `data/processed/user_clusters.csv` introuvable. "
                "Exécutez `python src\\preprocessing.py` puis `notebooks/05_Clustering.ipynb`."
            )
        else:
            counts = clusters_df["Cluster"].value_counts().sort_index()
            total_users = len(clusters_df)
            segments_table = pd.DataFrame([
                {
                    "Cluster": cid,
                    "Nom du segment": CLUSTER_NAMES.get(cid, f"Cluster {cid}"),
                    "Nombre d'utilisateurs": int(counts.get(cid, 0)),
                    "Part (%)": round(100.0 * int(counts.get(cid, 0)) / total_users, 2),
                }
                for cid in sorted(CLUSTER_NAMES)
            ])
            st.subheader("Répartition des 3 segments")
            st.dataframe(segments_table, width="stretch", hide_index=True)

            # Sélecteur d'utilisateur pour consulter son profil et son cluster
            st.subheader("Consulter un utilisateur")
            user_ids = sorted(clusters_df["UserID"].astype(int).tolist())
            selected_uid = st.selectbox("Sélectionner un UserID", options=user_ids, index=0)

            cid = int(clusters_df.loc[clusters_df["UserID"] == selected_uid, "Cluster"].iloc[0])
            segment_name = CLUSTER_NAMES.get(cid, f"Cluster {cid}")

            gender_txt = "Indisponible"
            age_txt = "Indisponible"
            if users_df is None:
                st.warning(
                    "Fichier `data/raw/ml-1m/users.dat` introuvable pour afficher genre et âge. "
                    "Lancez : `python src\\download_data.py`"
                )
            else:
                u_match = users_df[users_df["UserID"] == selected_uid]
                if not u_match.empty:
                    u_row = u_match.iloc[0]
                    gender_txt = "Homme" if u_row["Gender"] == "M" else "Femme"
                    age_txt = AGE_LABELS.get(int(u_row["Age"]), str(u_row["Age"]))

            m1, m2, m3 = st.columns(3)
            m1.metric("Segment", f"{cid} — {segment_name}")
            m2.metric("Genre", gender_txt)
            m3.metric("Tranche d'âge", age_txt)

    with tab_dbscan:
        show_image_if_exists("09_dbscan_kdistance.png", caption="Courbe des k-distances (DBSCAN)")

        dbscan_df = load_dbscan_results()
        if dbscan_df is None:
            st.warning(
                "Fichier `results/dbscan_results.csv` introuvable. "
                "Lancez : `python src\\dbscan_clustering.py`"
            )
        else:
            st.dataframe(dbscan_df, width="stretch", hide_index=True)

        st.info(
            "Aide à la lecture : un `eps` trop petit classe beaucoup d'utilisateurs en bruit (`-1`) ; "
            "un `eps` trop grand fusionne tous les utilisateurs en un seul groupe."
        )
        st.caption("Pour comparaison, le score de silhouette de K-Means (K = 3) vaut 0,124.")


def page_classification() -> None:
    """Page 5 : résultats et comparaison des modèles de classification."""
    st.header("Classification (l'utilisateur va-t-il aimer ce film ?)")
    st.caption("Cible : `Liked` = 1 si la note est supérieure ou égale à 4, sinon 0.")

    clf_df = load_classification_results()
    if clf_df is None:
        st.warning(
            "Fichier `results/classification_results.csv` introuvable. "
            "Vérifiez que `python src\\preprocessing.py` a bien été exécuté puis "
            "lancez le notebook `notebooks/04_Classification.ipynb`."
        )
        return

    clf_sorted = clf_df.sort_values("F1", ascending=False).reset_index(drop=True)
    best_row = clf_sorted.iloc[0]

    st.success(
        f"Meilleur modèle (F1) : **{best_row['Modèle']}** "
        f"(F1 = {best_row['F1']:.4f}, Accuracy = {best_row['Accuracy']:.4f}, "
        f"ROC-AUC = {best_row['ROC-AUC']:.4f})."
    )
    st.caption("Référence à battre : toujours prédire « aime » donne environ 57,5 % d'accuracy.")

    st.dataframe(clf_sorted, width="stretch", hide_index=True)

    col_chart, col_img = st.columns(2)
    with col_chart:
        st.subheader("F1 par modèle")
        st.bar_chart(clf_sorted.set_index("Modèle")["F1"])
    with col_img:
        show_image_if_exists(
            "10_classification_comparaison.png",
            caption="Comparaison des métriques (04_Classification.ipynb)",
        )

    st.subheader("Matrices de confusion")
    show_image_if_exists("11_classification_confusion.png")

    st.subheader("Variables les plus importantes (Random Forest)")
    show_image_if_exists("12_classification_importances.png")


def page_recommandation() -> None:
    """Page 6 : espace réservé pour le système de recommandation."""
    st.header("Recommandation")
    st.info("Disponible après l'étape 9")


PAGES = {
    "Accueil": page_accueil,
    "Données": page_donnees,
    "Régression": page_regression,
    "Clustering": page_clustering,
    "Classification": page_classification,
    "Recommandation": page_recommandation,
}

selection = st.sidebar.radio("Navigation", list(PAGES.keys()))
PAGES[selection]()