import os
import sys
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.model_selection import train_test_split

# Obtener Dataset
DATASET_PATH = os.path.join(os.path.dirname(__file__), "ml-100k")

required_files = ["u.data", "u.item", "u.user"]
missing = [f for f in required_files if not os.path.exists(os.path.join(DATASET_PATH, f))]
if missing:
    print("=" * 62)
    print("  ❌  DATASET NO ENCONTRADO")
    print("=" * 62)
    print(f"\n  Ruta esperada : {DATASET_PATH}")
    print(f"  Archivos faltantes : {missing}")
    sys.exit(1)

# ─────────────────────────────────────────────────────────────────
# 1.  CARGA DE DATOS
# ─────────────────────────────────────────────────────────────────
print("=" * 62)
print("  SISTEMA DE RECOMENDACIÓN — MovieLens 100k")
print("=" * 62)
print("\nCARGA DE DATOS")
print("-" * 40)

# Ratings
ratings = pd.read_csv(
    os.path.join(DATASET_PATH, "u.data"),
    sep="\t",
    names=["user_id", "movie_id", "rating", "timestamp"],
)

# Géneros del dataset
GENRE_COLS = [
    "unknown","Action","Adventure","Animation","Children","Comedy",
    "Crime","Documentary","Drama","Fantasy","Film-Noir","Horror",
    "Musical","Mystery","Romance","Sci-Fi","Thriller","War","Western",
]

# Películas
movies = pd.read_csv(
    os.path.join(DATASET_PATH, "u.item"),
    sep="|", encoding="latin-1",
    names=["movie_id","title","release_date","video_release","imdb_url"] + GENRE_COLS,
    usecols=["movie_id","title","release_date"] + GENRE_COLS,
)
movies["year"] = pd.to_datetime(movies["release_date"], errors="coerce").dt.year

# Usuarios
users = pd.read_csv(
    os.path.join(DATASET_PATH, "u.user"),
    sep="|",
    names=["user_id","age","gender","occupation","zip"],
)

print(f"  ✔ Usuarios        : {users.shape[0]}")
print(f"  ✔ Películas       : {movies.shape[0]}")
print(f"  ✔ Valoraciones    : {ratings.shape[0]}")
print(f"  ✔ Escala de rating: {ratings.rating.min()} – {ratings.rating.max()}")
print(f"  ✔ Densidad matriz : {ratings.shape[0] / (users.shape[0]*movies.shape[0]):.2%}")

# ─────────────────────────────────────────────────────────────────
# 2.  PREPROCESAMIENTO
# ─────────────────────────────────────────────────────────────────
print("\nPREPROCESAMIENTO")
print("-" * 40)

# --- Estadísticas por usuario ---
user_stats = ratings.groupby("user_id").agg(
    avg_rating = ("rating", "mean"),
    n_ratings  = ("rating", "count"),
    rating_std = ("rating", "std"),
).fillna(0)

# --- Preferencias de género (rating promedio por género) ---
ratings_movies = ratings.merge(movies[["movie_id"] + GENRE_COLS], on="movie_id")

genre_pref = {}
for g in GENRE_COLS:
    # Sólo películas de ese género
    sub = ratings_movies[ratings_movies[g] == 1]
    gp  = sub.groupby("user_id")["rating"].mean().rename(f"genre_{g}")
    genre_pref[g] = gp

genre_df = pd.concat(genre_pref.values(), axis=1).fillna(0)

# --- Datos demográficos ---
users_idx = users.set_index("user_id")
users_idx["gender_enc"] = (users_idx["gender"] == "M").astype(int)

# --- Feature matrix final ---
features = (
    user_stats
    .join(genre_df,   how="left")
    .join(users_idx[["age", "gender_enc"]], how="left")
    .fillna(0)
)

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(features)

print(f"  • Feature matrix       : {features.shape[0]} usuarios × {features.shape[1]} características")
print(f"  • Características      : rating stats + {len(GENRE_COLS)} géneros + demográficas")
print(f"  • Normalización        : StandardScaler  (µ=0, σ=1)")
print("  ✓ Preprocesamiento completado")

# ─────────────────────────────────────────────────────────────────
# 3.  CLUSTERING — comparar K de 2 a 12
# ─────────────────────────────────────────────────────────────────
print("\nMODELADO — CLUSTERING K-MEANS")
print("-" * 40)

K_RANGE     = range(2, 13)
inertias    = []
silhouettes = []
db_scores   = []
ch_scores   = []

for k in K_RANGE:
    km     = KMeans(n_clusters=k, random_state=42, n_init=15, max_iter=300)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_scaled, labels, sample_size=500, random_state=42))
    db_scores.append(davies_bouldin_score(X_scaled, labels))
    ch_scores.append(calinski_harabasz_score(X_scaled, labels))
    print(".", end="", flush=True)

print()

K_OPT = K_RANGE.start + int(np.argmax(silhouettes))
print(f"  • K óptimo (Silhouette): {K_OPT}")
print(f"  • Silhouette score     : {max(silhouettes):.4f}")
print(f"  • Davies-Bouldin       : {db_scores[K_OPT - K_RANGE.start]:.4f}  (↓ mejor)")
print(f"  • Calinski-Harabasz    : {ch_scores[K_OPT - K_RANGE.start]:.2f}  (↑ mejor)")

# Modelo final
kmeans_final      = KMeans(n_clusters=K_OPT, random_state=42, n_init=15)
features["cluster"] = kmeans_final.fit_predict(X_scaled)
print("  ✓ Clustering completado")

# ─────────────────────────────────────────────────────────────────
# 4.  SISTEMA DE RECOMENDACIÓN
# ─────────────────────────────────────────────────────────────────
print("\nSISTEMA DE RECOMENDACIÓN")
print("-" * 40)

cluster_members = features.groupby("cluster").apply(lambda df: df.index.tolist()).to_dict()

def recomendar(user_id: int, ratings_df: pd.DataFrame,
               feat_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Recomienda top_n películas para user_id usando filtrado colaborativo
    basado en su clúster de K-Means.
    """
    if user_id not in feat_df.index:
        return pd.DataFrame()

    cluster = feat_df.loc[user_id, "cluster"]
    peers   = [u for u in cluster_members.get(cluster, []) if u != user_id]
    vistas  = set(ratings_df[ratings_df.user_id == user_id]["movie_id"])

    peer_r = (
        ratings_df[ratings_df.user_id.isin(peers) & ~ratings_df.movie_id.isin(vistas)]
        .groupby("movie_id")
        .agg(avg_peer_rating=("rating", "mean"), n_peers=("rating", "count"))
        .reset_index()
    )
    if peer_r.empty:
        return pd.DataFrame()

    # Score: calidad × popularidad dentro del clúster
    peer_r["score"] = peer_r["avg_peer_rating"] * np.log1p(peer_r["n_peers"])

    top = (
        peer_r.nlargest(top_n, "score")
        .merge(movies[["movie_id", "title", "year"] + GENRE_COLS], on="movie_id")
    )
    # Género principal
    top["genre"] = top[GENRE_COLS].idxmax(axis=1)
    top["cluster"] = cluster
    return top[["movie_id", "title", "year", "genre",
                "avg_peer_rating", "n_peers", "score", "cluster"]]

# Demostración con 3 usuarios reales
sample_uids = [1, 50, 200]
for uid in sample_uids:
    c    = features.loc[uid, "cluster"]
    recs = recomendar(uid, ratings, features, top_n=5)
    peers_count = len(cluster_members.get(c, [])) - 1
    print(f"\n  Usuario {uid:>3}  (clúster {c}, {peers_count} pares) — Top 5 recomendaciones:")
    for _, row in recs.iterrows():
        print(f"    [{row.genre:<12}] {row.title[:35]:<36} "
              f"⭐ {row.avg_peer_rating:.2f}  score={row.score:.2f}")

print("\n  ✓ Motor de recomendación listo")

# ─────────────────────────────────────────────────────────────────
# 5.  EVALUACIÓN
# ─────────────────────────────────────────────────────────────────
print("\nEVALUACIÓN DE EFECTIVIDAD")
print("-" * 40)

THRESHOLD = 4       # ≥ 4 estrellas = relevante
TOP_K     = 10

# Split 80/20 por fila (estratificado por usuario sería ideal pero esto es rápido)
train_r, test_r = train_test_split(ratings, test_size=0.2, random_state=42)

# Re-entrenar features y clústeres sólo con train
tr_stats = train_r.groupby("user_id").agg(
    avg_rating=("rating","mean"),
    n_ratings =("rating","count"),
    rating_std=("rating","std"),
).fillna(0)

tr_genre_pref = {}
tr_rm = train_r.merge(movies[["movie_id"] + GENRE_COLS], on="movie_id")
for g in GENRE_COLS:
    sub = tr_rm[tr_rm[g] == 1]
    tr_genre_pref[g] = sub.groupby("user_id")["rating"].mean().rename(f"genre_{g}")
tr_genre_df = pd.concat(tr_genre_pref.values(), axis=1).fillna(0)

feat_eval = (
    tr_stats
    .join(tr_genre_df, how="left")
    .join(users_idx[["age","gender_enc"]], how="left")
    .fillna(0)
)
# Alinear columnas
for col in [c for c in features.columns if c != "cluster"]:
    if col not in feat_eval.columns:
        feat_eval[col] = 0
feat_eval = feat_eval[[c for c in features.columns if c != "cluster"]]

X_ev = scaler.fit_transform(feat_eval)
km_ev = KMeans(n_clusters=K_OPT, random_state=42, n_init=15)
feat_eval["cluster"] = km_ev.fit_predict(X_ev)
cm_eval = feat_eval.groupby("cluster").apply(lambda df: df.index.tolist()).to_dict()

def recomendar_eval(uid, top_n=TOP_K):
    if uid not in feat_eval.index:
        return []
    cl    = feat_eval.loc[uid, "cluster"]
    peers = [u for u in cm_eval.get(cl, []) if u != uid]
    seen  = set(train_r[train_r.user_id == uid]["movie_id"])
    pr = (
        train_r[train_r.user_id.isin(peers) & ~train_r.movie_id.isin(seen)]
        .groupby("movie_id")
        .agg(avg=("rating","mean"), cnt=("rating","count"))
        .reset_index()
    )
    if pr.empty:
        return []
    pr["score"] = pr["avg"] * np.log1p(pr["cnt"])
    return pr.nlargest(top_n, "score")["movie_id"].tolist()

def ndcg(recs, relevant_set, k):
    """Normalized Discounted Cumulative Gain @k"""
    dcg  = sum(1 / np.log2(i + 2) for i, m in enumerate(recs[:k]) if m in relevant_set)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(relevant_set), k)))
    return dcg / idcg if idcg > 0 else 0.0

precisions, recalls, f1s, ndcgs = [], [], [], []

eval_users = test_r["user_id"].unique()
print(f"  Evaluando {len(eval_users)} usuarios …", end="", flush=True)

for uid in eval_users:
    relevant = set(
        test_r[(test_r.user_id == uid) & (test_r.rating >= THRESHOLD)]["movie_id"]
    )
    if not relevant:
        continue
    recs = recomendar_eval(uid, top_n=TOP_K)
    if not recs:
        continue
    hits      = len(set(recs) & relevant)
    p         = hits / len(recs)
    r         = hits / len(relevant)
    f1        = 2 * p * r / (p + r) if (p + r) else 0
    precisions.append(p)
    recalls.append(r)
    f1s.append(f1)
    ndcgs.append(ndcg(recs, relevant, TOP_K))

print()
avg_p    = np.mean(precisions)
avg_r    = np.mean(recalls)
avg_f1   = np.mean(f1s)
avg_ndcg = np.mean(ndcgs)

print(f"  • Usuarios evaluados  : {len(precisions)}")
print(f"  • Precision@{TOP_K}        : {avg_p:.4f}")
print(f"  • Recall@{TOP_K}           : {avg_r:.4f}")
print(f"  • F1-Score@{TOP_K}         : {avg_f1:.4f}")
print(f"  • NDCG@{TOP_K}             : {avg_ndcg:.4f}")
print(f"  • Silhouette (K={K_OPT})    : {silhouettes[K_OPT - K_RANGE.start]:.4f}")


# ─────────────────────────────────────────────────────────────────
# 7.  RESUMEN FINAL
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("  RESUMEN FINAL")
print("=" * 62)
print(f"""
  Dataset          : MovieLens 100k
  Usuarios         : {users.shape[0]}  |  Películas: {movies.shape[0]}  |  Ratings: {len(ratings):,}

  Preprocesamiento
    • Feature matrix   : {features.shape[0]} usuarios × {features.shape[1]-1} características
    • Características  : stats de rating + {len(GENRE_COLS)} géneros + demográficas
    • Normalización    : StandardScaler

  Modelado  (K de 2 a 12 evaluados)
    • Algoritmo        : K-Means  (K={K_OPT})
    • Silhouette       : {max(silhouettes):.4f}
    • Davies-Bouldin   : {db_scores[K_OPT - K_RANGE.start]:.4f}
    • Calinski-Harabasz: {ch_scores[K_OPT - K_RANGE.start]:.2f}

  Recomendación
    • Método           : Filtrado colaborativo por clúster
    • Score            : avg_peer_rating × log(1 + n_votos)

  Evaluación  (n={len(precisions)} usuarios, threshold={THRESHOLD}⭐, K={TOP_K})
    • Precision@{TOP_K}       : {avg_p:.4f}
    • Recall@{TOP_K}          : {avg_r:.4f}
    • F1-Score@{TOP_K}        : {avg_f1:.4f}
    • NDCG@{TOP_K}            : {avg_ndcg:.4f}
""")
