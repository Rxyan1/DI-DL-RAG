"""
Couche Gold - Vectorisation et indexation.

Calcule les embeddings de chaque chunk Silver avec sentence-transformers
(all-MiniLM-L6-v2) et les indexe dans LanceDB pour la recherche par similarité.

Modèle d'embeddings : all-MiniLM-L6-v2
  - Dimensions : 384
  - Fenêtre : 256 tokens
  - Taille : ~80 Mo
  - Avantage : léger, rapide, bon compromis qualité/performance
  - Fonctionne entièrement en local (pas d'API externe)

Store vectoriel : LanceDB
  - Format columnar (basé sur Apache Arrow / Lance)
  - Recherche kNN native (cosine similarity par défaut)
  - Pas de serveur à démarrer (embedded, comme SQLite)
  - Supporte les métadonnées dans la même table
"""

import os
import json
import lancedb
import pyarrow as pa
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
SILVER_DIR = os.path.join(BASE_DIR, "data", "silver")
GOLD_DIR = os.path.join(BASE_DIR, "data", "gold")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
DB_NAME = "fastf1_rag"
TABLE_NAME = "chunks"


def build_gold():
    """
    Vectorise les chunks Silver et les indexe dans LanceDB.

    Pipeline :
    1. Charge les chunks depuis Silver (chunks.json)
    2. Initialise le modèle d'embeddings (all-MiniLM-L6-v2)
    3. Calcule les embeddings pour tous les chunks (batch)
    4. Crée la table LanceDB avec embeddings + métadonnées
    5. Vérifie l'index avec une requête test
    """
    os.makedirs(GOLD_DIR, exist_ok=True)

    chunks_path = os.path.join(SILVER_DIR, "chunks.json")
    if not os.path.exists(chunks_path):
        print("ERREUR : chunks.json introuvable. Exécutez d'abord silver.py")
        return

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print("=" * 60)
    print("COUCHE GOLD - Vectorisation & indexation")
    print("=" * 60)

    print(f"\n  Chargement du modèle '{EMBEDDING_MODEL}'...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"  Modèle chargé (dim={EMBEDDING_DIM})")

    texts = [chunk["text"] for chunk in chunks]
    print(f"\n  Calcul des embeddings pour {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)
    print(f"  Embeddings calculés : shape={embeddings.shape}")

    db_path = os.path.join(GOLD_DIR, DB_NAME)
    db = lancedb.connect(db_path)

    records = []
    for i, chunk in enumerate(chunks):
        records.append({
            "vector": embeddings[i].tolist(),
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "source": chunk["source"],
            "format": chunk["format"],
            "source_url": chunk["source_url"],
            "section": chunk["section"],
            "position": chunk["position"],
            "total_chunks": chunk["total_chunks"],
            "char_count": chunk["char_count"],
        })

    print(f"\n  Création de la table LanceDB '{TABLE_NAME}'...")

    if TABLE_NAME in db.table_names():
        db.drop_table(TABLE_NAME)

    table = db.create_table(TABLE_NAME, data=records)
    print(f"  Table créée : {table.count_rows()} lignes")

    print(f"\n  --- Test de recherche par similarité ---")
    test_query = "How to install DuckDB Python API"
    query_embedding = model.encode([test_query])[0].tolist()

    results = table.search(query_embedding).limit(3).to_pandas()
    print(f"  Query: '{test_query}'")
    print(f"  Top-3 résultats :")
    for idx, row in results.iterrows():
        print(f"    [{idx+1}] score={row['_distance']:.4f} | "
              f"source={row['source']} | "
              f"section={row['section'][:40]}")
        print(f"        texte: {row['text'][:100]}...")

    gold_meta = {
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "total_chunks": len(records),
        "db_path": db_path,
        "table_name": TABLE_NAME,
    }
    meta_path = os.path.join(GOLD_DIR, "gold_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(gold_meta, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Gold terminé : {len(records)} chunks vectorisés et indexés")
    print(f"Base LanceDB : {db_path}")
    print(f"Métadonnées : {meta_path}")


if __name__ == "__main__":
    build_gold()
