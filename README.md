# Système de Recommandation de Films — MovieLens 1M

Projet de Machine Learning appliquant plusieurs approches complémentaires (régression, classification, clustering) sur le dataset **MovieLens 1M** afin de prédire les préférences des utilisateurs et de construire un système de recommandation personnalisé avec une interface **Streamlit**.

---

## 1. Jeu de données

Le dataset **MovieLens 1M** (GroupLens) contient :
- **1 000 209 notes** (de `1` à `5`, note moyenne `3.582`, `57.5%` de notes `>= 4`)
- **6 040 utilisateurs** (genre, tranche d'âge, profession, code postal)
- **3 883 films** (`3 706` notés dans `ratings.dat`, années `1919` à `2000`, `18` genres)
- **Sparsité** de la matrice utilisateur × film : `95.53 %`

---

## 2. Structure du dépôt

```text
Movie-Recommendation-System/
├── app.py                          # Interface interactive Streamlit
├── requirements.txt                # Dépendances Python (incluant Streamlit)
├── README.md                       # Documentation du projet
├── data/
│   ├── raw/ml-1m/                  # Données brutes (ratings.dat, movies.dat, users.dat)
│   └── processed/                  # Données prétraitées (train.csv, test.csv, user_clusters.csv)
├── notebooks/
│   ├── 01_EDA.ipynb                # Compréhension et analyse exploratoire (EDA)
│   ├── 02_Preprocessing.ipynb      # Vérification du prétraitement et baselines
│   ├── 03_Regression.ipynb         # Modèles de régression (prédiction de Rating)
│   ├── 04_Classification.ipynb     # Modèles de classification (prédiction de Liked)
│   ├── 05_Clustering.ipynb         # Segmentation des utilisateurs (K-Means / K-Means++)
│   ├── 06_Comparison.ipynb         # Comparaison des modèles et tableau final commun
│   ├── 06_Recommendation.ipynb     # Système de recommandation final (recommander)
│   └── 07_Tests.ipynb              # Tests, Precision@K, limites et conclusion
├── results/                        # Graphiques et tableaux de résultats (.png, .csv)
└── src/
    ├── download_data.py            # Téléchargement automatique de MovieLens 1M
    ├── preprocessing.py            # Construction des variables et split anti-fuite
    ├── classification.py           # Fonctions/modèles de classification
    └── recommendation.py           # Moteur de recommandation : recommander(user_id, n)
```

---

## 3. Pipeline et résultats principaux

### Prétraitement (`src/preprocessing.py`)
- Séparation stratifiée **80 % train / 20 % test** (`800 167` / `200 042` lignes) sur la cible binaire `Liked = (Rating >= 4)`.
- **48 variables explicatives** : variables démographiques encodées, année et âge du film, multi-hot des 18 genres, et statistiques cibles (`user_mean`, `user_count`, `movie_mean`, `movie_count`) calculées **uniquement sur le train** avec moyenne *out-of-fold* (K=5) pour éviter toute fuite de données.

### Régression (`notebooks/03_Regression.ipynb`)
Prédiction de la note continue `Rating` (bornée entre `1` et `5`) :
- **Référence (moyenne)** : `RMSE = 1.1212`, `MAE = 0.9375`, `R² = 0.0000`
- **Régression linéaire multiple (48 variables)** : `RMSE = 0.9240`, `R² = 0.3208`
- **Ridge (`alpha=1000`)** : `RMSE = 0.9240`, `R² = 0.3208`
- **Polynomiale degré 2 (6 variables)** : `RMSE = 0.9225`, `R² = 0.3230`
- **Polynomiale degré 3 (6 variables)** *(meilleur modèle)* : `RMSE = 0.9215`, `MAE = 0.7307`, `R² = 0.3246`

### Clustering (`notebooks/05_Clustering.ipynb`)
Segmentation des `6 040` utilisateurs (K-Means / K-Means++, `K = 3` retenu via méthode du coude et score de silhouette) :
- **Cluster 0 — Famille et animation** : `374` utilisateurs
- **Cluster 1 — Drame, comédie et romance** : `3 566` utilisateurs
- **Cluster 2 — Action et science-fiction** : `2 100` utilisateurs

### Recommandation finale (`src/recommendation.py`)
- Fonction `recommander(user_id, n=10)` combinant le modèle de régression entraîné sur le train, le profil de cluster de l'utilisateur (`user_clusters.csv`) et la popularité/qualité des films non vus (avec gestion du démarrage à froid pour un utilisateur inconnu).

---

## 4. Installation et lancement

### Prérequis
- Python 3.10+ (environnement virtuel recommandé)

### Étapes

```bash
# 1. Créer et activer l'environnement virtuel
python -m venv venv
# Windows PowerShell :
.\venv\Scripts\Activate.ps1
# Linux / macOS :
source venv/bin/activate

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Télécharger le dataset MovieLens 1M
python src/download_data.py

# 4. Générer les jeux d'entraînement et de test
python src/preprocessing.py

# 5. Lancer l'interface Streamlit
streamlit run app.py
```

---

## 5. Répartition des tâches (équipe)

- **Préparation, EDA, Prétraitement, Régression, Clustering, Recommandation, Comparaison (régression/clustering), Documentation & Squelette Streamlit** : Membre 1
- **Classification, Comparaison (classification), Tests (`Precision@K`) & Page Classification Streamlit** : Membre 2 (Binôme)
