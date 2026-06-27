"""
Récupération & Évaluation.

Implémente la fonction retrieve(question, k) et évalue la qualité
de la récupération sur 5 questions de référence avec hit@k.

Métriques :
  - hit@k : le chunk attendu est-il dans le top-k ? (booléen par question)
  - precision@k global : proportion de questions dont le bon chunk est dans le top-k
"""

import os
import json
import lancedb
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
GOLD_DIR = os.path.join(BASE_DIR, "data", "gold")
DB_PATH = os.path.join(GOLD_DIR, "fastf1_rag")
TABLE_NAME = "chunks"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ──────────────────────────────────────────────
# 5 questions de référence
# ──────────────────────────────────────────────
# Chaque question est associée au document/chunk source attendu.
# Les réponses sont vérifiablement présentes dans le corpus.

REFERENCE_QUESTIONS = [
    {
        "question": "How to install FastF1 with pip or conda?",
        "expected_source": "fastf1_readme.md",
        "expected_keywords": ["pip install", "conda"],
        "rationale": "Le README mentionne 'pip install fastf1' et l'installation via conda",
    },
    {
        "question": "What are the main data objects in FastF1 core for timing and telemetry?",
        "expected_source": "fastf1_core_api.html",
        "expected_keywords": ["Session", "Laps", "Telemetry"],
        "rationale": "La page core API liste les data objects : Session, Laps, Lap, "
                     "Telemetry, SessionResults, DriverResult",
    },
    {
        "question": "How to get the fastest lap of a driver using pick_fastest in FastF1?",
        "expected_source": "fastf1_core_api.html",
        "expected_keywords": ["pick_fastest", "fastest lap"],
        "rationale": "La page core montre pick_drivers('BOT').pick_fastest() pour "
                     "obtenir le meilleur tour de Bottas",
    },
    {
        "question": "What are the different event formats like conventional and sprint in FastF1?",
        "expected_source": "fastf1_events.html",
        "expected_keywords": ["conventional", "sprint"],
        "rationale": "La page events detaille les formats : conventional, sprint, "
                     "sprint_shootout, sprint_qualifying, testing",
    },
    {
        "question": "How does the Ergast API interface work for accessing historical F1 race results?",
        "expected_source": "fastf1_ergast_api.txt",
        "expected_keywords": ["Ergast", "endpoint"],
        "rationale": "La doc Ergast explique l'interface Ergast() et ses methodes "
                     "get_race_results, get_driver_standings, etc.",
    },
]


def retrieve(question: str, k: int = 5, model=None, table=None):
    """
    Récupère les k chunks les plus pertinents pour une question donnée.

    Args:
        question: La question en langage naturel
        k: Nombre de chunks à retourner (défaut: 5)
        model: Instance SentenceTransformer (chargé automatiquement si None)
        table: Table LanceDB (ouverte automatiquement si None)

    Returns:
        Liste de dicts avec : text, source, section, score, chunk_id
    """
    if model is None:
        model = SentenceTransformer(EMBEDDING_MODEL)
    if table is None:
        db = lancedb.connect(DB_PATH)
        table = db.open_table(TABLE_NAME)

    query_embedding = model.encode([question])[0].tolist()

    results = table.search(query_embedding).limit(k).to_pandas()

    retrieved = []
    for _, row in results.iterrows():
        retrieved.append({
            "chunk_id": row["chunk_id"],
            "text": row["text"],
            "source": row["source"],
            "format": row["format"],
            "section": row["section"],
            "score": float(row["_distance"]),
        })

    return retrieved


def evaluate_retrieval(k: int = 5):
    """
    Évalue la qualité de la récupération sur les 5 questions de référence.

    Pour chaque question :
    1. Appelle retrieve(question, k)
    2. Vérifie si le chunk attendu (par source + mots-clés) est dans le top-k
    3. Calcule hit@k et precision@k global

    Returns:
        Dict avec les résultats détaillés et la métrique globale
    """
    print("=" * 60)
    print(f"ÉVALUATION DE LA RÉCUPÉRATION (k={k})")
    print("=" * 60)

    model = SentenceTransformer(EMBEDDING_MODEL)
    db = lancedb.connect(DB_PATH)
    table = db.open_table(TABLE_NAME)

    results = []
    hits = 0

    for i, ref in enumerate(REFERENCE_QUESTIONS, 1):
        question = ref["question"]
        expected_source = ref["expected_source"]
        expected_keywords = ref["expected_keywords"]

        print(f"\n  Q{i}: {question}")

        retrieved = retrieve(question, k=k, model=model, table=table)

        hit = False
        hit_rank = None
        for rank, chunk in enumerate(retrieved, 1):
            source_match = chunk["source"] == expected_source
            text_lower = chunk["text"].lower()
            keyword_match = any(kw.lower() in text_lower for kw in expected_keywords)

            if source_match and keyword_match:
                hit = True
                hit_rank = rank
                break

        if hit:
            hits += 1
            print(f"      -> HIT @ rang {hit_rank} [OK]")
        else:
            print(f"      -> MISS [X]")
            print(f"         Source attendue : {expected_source}")
            print(f"         Mots-clés attendus : {expected_keywords}")

        print(f"      Top-{k} récupérés :")
        for rank, chunk in enumerate(retrieved, 1):
            marker = " <<< HIT" if (hit and rank == hit_rank) else ""
            print(f"        [{rank}] score={chunk['score']:.4f} | "
                  f"src={chunk['source']} | "
                  f"section={chunk['section'][:30]}{marker}")
            print(f"            {chunk['text'][:120]}...")

        results.append({
            "question": question,
            "expected_source": expected_source,
            "expected_keywords": expected_keywords,
            "hit": hit,
            "hit_rank": hit_rank,
            "top_k_sources": [c["source"] for c in retrieved],
        })

    precision_at_k = hits / len(REFERENCE_QUESTIONS)

    print(f"\n{'='*60}")
    print(f"RÉSULTATS GLOBAUX")
    print(f"{'='*60}")
    print(f"  Questions : {len(REFERENCE_QUESTIONS)}")
    print(f"  Hits : {hits}/{len(REFERENCE_QUESTIONS)}")
    print(f"  Precision@{k} : {precision_at_k:.2%}")
    print()

    if precision_at_k < 1.0:
        print("  ANALYSE DES ÉCHECS :")
        for r in results:
            if not r["hit"]:
                print(f"    - Q: '{r['question'][:60]}...'")
                print(f"      Attendu: {r['expected_source']}")
                print(f"      Récupéré: {r['top_k_sources']}")
                print(f"      Cause probable : la question est trop éloignée "
                      f"sémantiquement du vocabulaire du chunk, ou le chunk "
                      f"pertinent a été fragmenté par le découpage.")
    else:
        print("  Tous les chunks pertinents ont été récupérés dans le top-k.")
        print("  La stratégie de chunking et le modèle d'embeddings fonctionnent bien")
        print("  pour ce corpus.")

    eval_results = {
        "k": k,
        "precision_at_k": precision_at_k,
        "total_questions": len(REFERENCE_QUESTIONS),
        "hits": hits,
        "details": results,
    }

    eval_path = os.path.join(GOLD_DIR, "evaluation_results.json")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2, ensure_ascii=False)
    print(f"\n  Résultats sauvegardés : {eval_path}")

    return eval_results


if __name__ == "__main__":
    evaluate_retrieval(k=5)
