"""
Couche Bronze - Ingestion brute.

Copie les documents du corpus vers data/bronze/ SANS aucune transformation.
Chaque document est accompagné de ses métadonnées de traçabilité :
  - origine (URL ou nom de fichier)
  - format d'origine
  - date d'ingestion
  - taille en octets
  - hash SHA-256 pour vérification d'intégrité

Architecture médaillon : Bronze = données brutes, telles quelles.
"""

import os
import json
import shutil
import hashlib
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
CORPUS_DIR = os.path.join(BASE_DIR, "corpus")
BRONZE_DIR = os.path.join(BASE_DIR, "data", "bronze")


def compute_sha256(filepath: str) -> str:
    """Calcule le hash SHA-256 d'un fichier."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def ingest_bronze():
    """
    Ingère les documents bruts du corpus dans la couche Bronze.

    Processus :
    1. Lit le manifeste du corpus (généré par fetch_corpus.py)
    2. Copie chaque fichier tel quel dans data/bronze/
    3. Enrichit les métadonnées avec la date d'ingestion et le hash
    4. Sauvegarde un registre Bronze (bronze_registry.json)
    """
    os.makedirs(BRONZE_DIR, exist_ok=True)

    manifest_path = os.path.join(CORPUS_DIR, "manifest.json")
    if not os.path.exists(manifest_path):
        print("ERREUR : manifest.json introuvable. Exécutez d'abord fetch_corpus.py")
        return []

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    registry = []
    ingestion_time = datetime.now(timezone.utc).isoformat()

    print("=" * 60)
    print("COUCHE BRONZE - Ingestion brute")
    print("=" * 60)

    for doc in manifest:
        src_path = os.path.join(CORPUS_DIR, doc["filename"])
        dst_path = os.path.join(BRONZE_DIR, doc["filename"])

        if not os.path.exists(src_path):
            print(f"  [SKIP] {doc['filename']} - fichier source manquant")
            continue

        shutil.copy2(src_path, dst_path)

        record = {
            "doc_id": f"bronze_{doc['filename'].rsplit('.', 1)[0]}",
            "filename": doc["filename"],
            "format": doc["format"],
            "source_url": doc["source_url"],
            "description": doc["description"],
            "size_bytes": os.path.getsize(dst_path),
            "sha256": compute_sha256(dst_path),
            "fetch_date": doc["fetch_date"],
            "ingestion_date": ingestion_time,
        }
        registry.append(record)

        print(f"  [OK] {doc['filename']}")
        print(f"       Format: {doc['format']} | "
              f"Taille: {record['size_bytes']:,} octets | "
              f"SHA256: {record['sha256'][:16]}...")

    registry_path = os.path.join(BRONZE_DIR, "bronze_registry.json")
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Bronze terminé : {len(registry)} documents ingérés")
    print(f"Registre : {registry_path}")
    return registry


if __name__ == "__main__":
    ingest_bronze()
