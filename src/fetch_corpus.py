"""
Script de constitution du corpus FastF1.
Télécharge la documentation depuis différentes sources dans différents formats :
- HTML : pages de documentation FastF1 (docs.fastf1.dev)
- Markdown : README et CODE_OF_CONDUCT du dépôt GitHub
- TXT : documentation API convertie en texte brut

Corpus thématique : FastF1, librairie Python pour l'analyse de données
de Formule 1 (télémétrie, chronos, résultats, stratégies).
~7 documents, >= 3 formats différents.
"""

import os
import re
import requests
import json
from datetime import datetime, timezone

CORPUS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "corpus")

SOURCES = [
    # --- HTML (pages du site docs.fastf1.dev, conservées en HTML brut) ---
    {
        "url": "https://docs.fastf1.dev/core.html",
        "filename": "fastf1_core_api.html",
        "format": "html",
        "description": "FastF1 Core API - Session, Laps, Telemetry, Results",
    },
    {
        "url": "https://docs.fastf1.dev/fastf1.html",
        "filename": "fastf1_general_functions.html",
        "format": "html",
        "description": "FastF1 General Functions - get_session, caching, events",
    },
    {
        "url": "https://docs.fastf1.dev/events.html",
        "filename": "fastf1_events.html",
        "format": "html",
        "description": "FastF1 Events & Sessions - EventSchedule, Event, formats",
    },
    # --- Markdown (depuis GitHub) ---
    {
        "url": "https://raw.githubusercontent.com/theOehrly/Fast-F1/main/README.md",
        "filename": "fastf1_readme.md",
        "format": "markdown",
        "description": "FastF1 GitHub README - présentation et installation",
    },
    {
        "url": "https://raw.githubusercontent.com/theOehrly/Fast-F1/main/CODE_OF_CONDUCT.md",
        "filename": "fastf1_code_of_conduct.md",
        "format": "markdown",
        "description": "FastF1 Code of Conduct - règles de la communauté",
    },
    # --- TXT (pages HTML converties en texte brut) ---
    {
        "url": "https://docs.fastf1.dev/ergast.html",
        "filename": "fastf1_ergast_api.txt",
        "format": "txt",
        "description": "FastF1 Ergast API - accès aux données historiques F1",
        "convert_to_text": True,
    },
    {
        "url": "https://docs.fastf1.dev/examples/index.html",
        "filename": "fastf1_examples.txt",
        "format": "txt",
        "description": "FastF1 Examples Gallery - exemples d'utilisation et tutoriels",
        "convert_to_text": True,
    },
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (educational-project) RAG-corpus-builder/1.0"
}


def html_to_text(html_content: str) -> str:
    """Convertit du HTML en texte brut en extrayant le contenu principal."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html_content, "html.parser")

    for tag in soup.find_all(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.find("div", class_="content")
    if main:
        text = main.get_text(separator="\n", strip=True)
    else:
        body = soup.find("body")
        text = (body or soup).get_text(separator="\n", strip=True)

    lines = text.splitlines()
    cleaned = []
    for line in lines:
        line = line.strip()
        if line:
            cleaned.append(line)

    text = "\n\n".join(cleaned)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def fetch_corpus():
    """Télécharge tous les documents du corpus et enregistre un manifeste."""
    os.makedirs(CORPUS_DIR, exist_ok=True)
    manifest = []

    for source in SOURCES:
        url = source["url"]
        filename = source["filename"]
        filepath = os.path.join(CORPUS_DIR, filename)

        print(f"[{source['format'].upper():>8}] {source['description']}...")
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            content = resp.text

            if source.get("convert_to_text"):
                content = html_to_text(content)

            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)

            manifest.append({
                "filename": filename,
                "format": source["format"],
                "source_url": url,
                "description": source["description"],
                "size_bytes": len(content.encode("utf-8")),
                "fetch_date": datetime.now(timezone.utc).isoformat(),
            })
            print(f"           -> OK ({len(content):,} caracteres)")

        except Exception as e:
            print(f"           -> ERREUR : {e}")

    manifest_path = os.path.join(CORPUS_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Corpus constitue : {len(manifest)} documents")
    formats = set(m["format"] for m in manifest)
    print(f"Formats : {', '.join(sorted(formats))}")
    total_size = sum(m["size_bytes"] for m in manifest)
    print(f"Taille totale : {total_size:,} octets ({total_size/1024:.1f} Ko)")
    print(f"Manifeste sauvegarde : {manifest_path}")
    return manifest


if __name__ == "__main__":
    fetch_corpus()
