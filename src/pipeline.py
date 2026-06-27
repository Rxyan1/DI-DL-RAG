"""
Pipeline principal - Orchestre toutes les couches du RAG.

Usage :
    py src/pipeline.py              # Exécute le pipeline complet (Bronze -> Gold -> Eval)
    py src/pipeline.py --fetch      # Inclut le téléchargement du corpus
    py src/pipeline.py --query "?"  # Exécute une requête RAG après le pipeline
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from fetch_corpus import fetch_corpus
from bronze import ingest_bronze
from silver import process_silver
from gold import build_gold
from retrieve import evaluate_retrieval
from generate import rag_answer


def run_pipeline(fetch: bool = False, query: str | None = None):
    """Exécute le pipeline complet Bronze -> Silver -> Gold -> Évaluation."""

    if fetch:
        print("\n" + "=" * 60)
        print("ETAPE 0 : Telechargement du corpus")
        print("=" * 60)
        fetch_corpus()

    print("\n" + "=" * 60)
    print("ETAPE 1 : BRONZE - Ingestion brute")
    print("=" * 60)
    ingest_bronze()

    print("\n" + "=" * 60)
    print("ETAPE 2 : SILVER - Parsing & chunking")
    print("=" * 60)
    process_silver()

    print("\n" + "=" * 60)
    print("ETAPE 3 : GOLD - Vectorisation & indexation")
    print("=" * 60)
    build_gold()

    print("\n" + "=" * 60)
    print("ETAPE 4 : EVALUATION")
    print("=" * 60)
    evaluate_retrieval(k=5)

    if query:
        print("\n" + "=" * 60)
        print("ETAPE 5 : GENERATION RAG")
        print("=" * 60)
        rag_answer(query)

    print("\n" + "=" * 60)
    print("PIPELINE TERMINE")
    print("=" * 60)


if __name__ == "__main__":
    fetch = "--fetch" in sys.argv
    query = None
    if "--query" in sys.argv:
        idx = sys.argv.index("--query")
        if idx + 1 < len(sys.argv):
            query = sys.argv[idx + 1]

    run_pipeline(fetch=fetch, query=query)
