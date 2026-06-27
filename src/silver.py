"""
Couche Silver - Parsing, nettoyage et chunking.

Pour chaque document Bronze, cette couche :
1. Parse le contenu selon son format (HTML, Markdown, TXT)
2. Nettoie le texte (suppression boilerplate HTML, artefacts, navigation)
3. Découpe en chunks avec métadonnées

=== STRATÉGIE DE CHUNKING (justification) ===

Méthode : Découpage récursif par séparateurs logiques avec recouvrement.

Paramètres choisis :
  - chunk_size = 512 caractères (~100-130 tokens pour all-MiniLM-L6-v2)
  - chunk_overlap = 64 caractères (~12%)

Justification :
  1. TAILLE (512 chars) : Le modèle all-MiniLM-L6-v2 a une fenêtre de 256 tokens.
     512 caractères ≈ 100-130 tokens, ce qui reste dans la fenêtre du modèle tout
     en étant assez long pour capturer un concept complet (un paragraphe ou un
     exemple de code avec son explication).

  2. RECOUVREMENT (64 chars, ~12%) : Assure la continuité sémantique entre chunks
     adjacents. Un recouvrement trop faible risque de couper une idée entre deux
     chunks ; trop élevé crée de la redondance inutile qui pollue le recall.
     12% est un bon compromis empirique (recommandation LangChain/LlamaIndex).

  3. SÉPARATEURS RÉCURSIFS : On découpe d'abord par les séparateurs les plus
     "significatifs" (titres, doubles retours à la ligne, puis simples retours,
     puis espaces). Cela préserve la structure logique du document : un chunk
     correspond idéalement à une section ou un paragraphe, pas à une coupe
     arbitraire au milieu d'une phrase.

Métadonnées par chunk :
  - source : nom du fichier d'origine
  - format : format du document source
  - chunk_id : identifiant unique (source + index)
  - section : titre de section le plus proche (si détecté)
  - position : index du chunk dans le document
  - total_chunks : nombre total de chunks pour ce document
"""

import os
import re
import json

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
BRONZE_DIR = os.path.join(BASE_DIR, "data", "bronze")
SILVER_DIR = os.path.join(BASE_DIR, "data", "silver")

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

SEPARATORS = [
    "\n## ",      # Titre H2 markdown
    "\n### ",     # Titre H3 markdown
    "\n# ",       # Titre H1 markdown
    "\n\n",       # Double retour à la ligne (paragraphe)
    "\n",         # Simple retour à la ligne
    ". ",         # Fin de phrase
    " ",          # Espace (dernier recours)
]


# ──────────────────────────────────────────────
# Parsers par format
# ──────────────────────────────────────────────

def parse_html(content: str) -> str:
    """
    Extrait le texte propre d'une page HTML DuckDB.
    Supprime : navigation, sidebar, footer, scripts, styles, menus.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(content, "html.parser")

    for tag in soup.find_all(["script", "style", "nav", "footer", "header",
                              "aside", "iframe", "noscript"]):
        tag.decompose()

    for el in soup.find_all(class_=re.compile(
        r"sidebar|menu|nav|footer|header|breadcrumb|toc|search|cookie|banner",
        re.IGNORECASE
    )):
        el.decompose()

    main_content = (
        soup.find("main")
        or soup.find("article")
        or soup.find("div", class_=re.compile(r"content|documentation|docs", re.IGNORECASE))
        or soup.find("div", id=re.compile(r"content|main", re.IGNORECASE))
    )

    target = main_content if main_content else soup.find("body") or soup

    lines = []
    for element in target.stripped_strings:
        text = element.strip()
        if text:
            lines.append(text)

    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def parse_markdown(content: str) -> str:
    """
    Nettoie du Markdown brut.
    Conserve la structure (titres, listes) mais supprime les badges/images/liens bruts.
    """
    text = re.sub(r"!\[.*?\]\(.*?\)", "", content)
    text = re.sub(r"<img[^>]*>", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    text = re.sub(r"</?[a-zA-Z][^>]*>", "", text)
    text = re.sub(r"^\s*\|?\s*[-:]+\s*\|.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_txt(content: str) -> str:
    """
    Nettoie du texte brut.
    Supprime les lignes vides excessives et normalise les espaces.
    """
    text = re.sub(r"\n{3,}", "\n\n", content)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


PARSERS = {
    "html": parse_html,
    "markdown": parse_markdown,
    "txt": parse_txt,
}


# ──────────────────────────────────────────────
# Chunking récursif
# ──────────────────────────────────────────────

def detect_section(text: str, position: int, full_text: str) -> str:
    """Détecte le titre de section le plus proche avant la position donnée."""
    preceding = full_text[:position]
    patterns = [
        r"^(#{1,3})\s+(.+)$",
        r"^([A-Z][A-Za-z\s&:]+)$",
    ]
    for pattern in patterns:
        matches = list(re.finditer(pattern, preceding, re.MULTILINE))
        if matches:
            return matches[-1].group(0).strip().lstrip("#").strip()
    return "Introduction"


def recursive_chunk(text: str, chunk_size: int, chunk_overlap: int,
                    separators: list[str]) -> list[str]:
    """
    Découpe récursive par séparateurs logiques.

    Algorithme :
    1. Essaie de couper par le séparateur le plus significatif
    2. Si un segment est encore trop long, passe au séparateur suivant
    3. Fusionne les petits segments pour atteindre la taille cible
    4. Ajoute le recouvrement entre chunks adjacents
    """
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    separator = separators[0] if separators else " "
    remaining_seps = separators[1:] if len(separators) > 1 else [" "]

    parts = text.split(separator)
    if len(parts) == 1 and separators:
        return recursive_chunk(text, chunk_size, chunk_overlap, remaining_seps)

    chunks = []
    current = ""

    for part in parts:
        candidate = (current + separator + part) if current else part

        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current.strip():
                chunks.append(current.strip())
            if len(part) > chunk_size:
                sub_chunks = recursive_chunk(part, chunk_size, chunk_overlap, remaining_seps)
                chunks.extend(sub_chunks)
                current = ""
            else:
                current = part

    if current.strip():
        chunks.append(current.strip())

    if chunk_overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev = chunks[i - 1]
            overlap_text = prev[-chunk_overlap:] if len(prev) > chunk_overlap else prev
            last_space = overlap_text.rfind(" ")
            if last_space > 0:
                overlap_text = overlap_text[last_space + 1:]
            overlapped.append(overlap_text + " " + chunks[i])
        chunks = overlapped

    return [c for c in chunks if c.strip()]


# ──────────────────────────────────────────────
# Pipeline Silver
# ──────────────────────────────────────────────

def process_silver():
    """
    Traite tous les documents Bronze -> Silver.

    Pour chaque document :
    1. Lit le fichier brut depuis Bronze
    2. Applique le parser adapté au format
    3. Découpe en chunks avec la stratégie récursive
    4. Attache les métadonnées à chaque chunk
    5. Sauvegarde le tout dans data/silver/
    """
    os.makedirs(SILVER_DIR, exist_ok=True)

    registry_path = os.path.join(BRONZE_DIR, "bronze_registry.json")
    if not os.path.exists(registry_path):
        print("ERREUR : bronze_registry.json introuvable. Exécutez d'abord bronze.py")
        return []

    with open(registry_path, "r", encoding="utf-8") as f:
        bronze_registry = json.load(f)

    all_chunks = []

    print("=" * 60)
    print("COUCHE SILVER - Parsing, nettoyage & chunking")
    print(f"Stratégie : chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}")
    print(f"Séparateurs : titres -> paragraphes -> lignes -> phrases -> mots")
    print("=" * 60)

    for doc in bronze_registry:
        filepath = os.path.join(BRONZE_DIR, doc["filename"])
        fmt = doc["format"]

        print(f"\n  [{fmt.upper():>8}] {doc['filename']}")

        with open(filepath, "r", encoding="utf-8") as f:
            raw_content = f.read()

        print(f"           Taille brute : {len(raw_content):,} chars")

        parser = PARSERS.get(fmt, parse_txt)
        clean_text = parser(raw_content)

        print(f"           Après nettoyage : {len(clean_text):,} chars "
              f"(ratio: {len(clean_text)/max(len(raw_content),1)*100:.1f}%)")

        chunks_text = recursive_chunk(clean_text, CHUNK_SIZE, CHUNK_OVERLAP, SEPARATORS)

        print(f"           Chunks générés : {len(chunks_text)}")

        for i, chunk_text in enumerate(chunks_text):
            char_pos = clean_text.find(chunk_text[:50])
            section = detect_section(chunk_text, max(char_pos, 0), clean_text)

            chunk = {
                "chunk_id": f"{doc['filename']}__chunk_{i:04d}",
                "text": chunk_text,
                "source": doc["filename"],
                "format": fmt,
                "source_url": doc["source_url"],
                "section": section,
                "position": i,
                "total_chunks": len(chunks_text),
                "char_count": len(chunk_text),
            }
            all_chunks.append(chunk)

    chunks_path = os.path.join(SILVER_DIR, "chunks.json")
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    stats = {
        "total_chunks": len(all_chunks),
        "total_documents": len(bronze_registry),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "avg_chunk_length": sum(c["char_count"] for c in all_chunks) / max(len(all_chunks), 1),
        "chunks_per_document": {
            doc["filename"]: sum(1 for c in all_chunks if c["source"] == doc["filename"])
            for doc in bronze_registry
        },
    }

    stats_path = os.path.join(SILVER_DIR, "silver_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Silver terminé : {len(all_chunks)} chunks générés")
    print(f"Taille moyenne : {stats['avg_chunk_length']:.0f} chars/chunk")
    print(f"Chunks par document :")
    for doc_name, count in stats["chunks_per_document"].items():
        print(f"  - {doc_name}: {count} chunks")
    print(f"Données : {chunks_path}")
    return all_chunks


if __name__ == "__main__":
    process_silver()
