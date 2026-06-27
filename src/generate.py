"""
Couche Génération - Réponse augmentée par les chunks récupérés.

Branche un LLM (via Ollama) pour répondre à une question en s'appuyant
UNIQUEMENT sur les chunks récupérés par retrieve(). Les sources sont citées.

Usage :
    py src/generate.py "Votre question ici"
    py src/generate.py  (utilise une question par défaut)
"""

import sys
import json
import requests

from retrieve import retrieve, EMBEDDING_MODEL
from sentence_transformers import SentenceTransformer

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma3:1b"


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Construit le prompt RAG avec les chunks comme contexte."""
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Source {i}: {chunk['source']}, section: {chunk['section']}]\n"
            f"{chunk['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""Tu es un assistant technique. Réponds à la question en te basant
UNIQUEMENT sur les extraits de documentation fournis ci-dessous.
Si l'information n'est pas dans les extraits, dis-le explicitement.
Cite les sources utilisées à la fin de ta réponse.

=== EXTRAITS DE DOCUMENTATION ===
{context}
=== FIN DES EXTRAITS ===

Question : {question}

Réponse :"""
    return prompt


def generate_with_ollama(prompt: str) -> str | None:
    """Tente de générer une réponse via Ollama."""
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=5,
        )
        resp.raise_for_status()
        return resp.json().get("response", "")
    except Exception:
        return None


def generate_extractive(question: str, chunks: list[dict]) -> str:
    """
    Mode extractif (fallback sans LLM).
    Assemble les passages pertinents en réponse structurée.
    """
    lines = [f"Question : {question}", "", "Reponse basee sur les documents recuperes :", ""]
    for i, chunk in enumerate(chunks[:3], 1):
        text = chunk["text"][:500].strip()
        lines.append(f"  [{i}] (Source: {chunk['source']}, section: {chunk['section']})")
        lines.append(f"      {text}")
        lines.append("")

    lines.append("Sources citees :")
    seen = set()
    for chunk in chunks[:3]:
        src = chunk["source"]
        if src not in seen:
            seen.add(src)
            lines.append(f"  - {src}")

    return "\n".join(lines)


def rag_answer(question: str, k: int = 5):
    """
    Pipeline RAG complet : retrieve + generate.

    1. Récupère les k chunks les plus pertinents
    2. Construit le prompt avec le contexte
    3. Génère la réponse via Ollama (ou mode extractif en fallback)
    4. Cite les sources
    """
    print("=" * 60)
    print("GENERATION RAG")
    print("=" * 60)

    print(f"\n  Question : {question}")
    print(f"\n  Recuperation des {k} chunks les plus pertinents...")

    model = SentenceTransformer(EMBEDDING_MODEL)
    chunks = retrieve(question, k=k, model=model)

    print(f"  {len(chunks)} chunks recuperes")
    for i, c in enumerate(chunks[:3], 1):
        print(f"    [{i}] score={c['score']:.4f} | {c['source']} | {c['section'][:30]}")

    prompt = build_prompt(question, chunks)

    print(f"\n  Tentative de generation via Ollama ({OLLAMA_MODEL})...")
    answer = generate_with_ollama(prompt)

    if answer:
        print("  -> Reponse generee par LLM")
        generation_mode = "ollama"
    else:
        print("  -> Ollama indisponible, mode extractif")
        answer = generate_extractive(question, chunks)
        generation_mode = "extractive"

    print(f"\n{'='*60}")
    print("REPONSE")
    print("=" * 60)
    print(answer)

    sources = list(dict.fromkeys(c["source"] for c in chunks[:3]))
    if generation_mode == "ollama":
        print(f"\nSources utilisees :")
        for src in sources:
            print(f"  - {src}")

    result = {
        "question": question,
        "answer": answer,
        "generation_mode": generation_mode,
        "sources": sources,
        "chunks_used": len(chunks),
    }

    return result


if __name__ == "__main__":
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = "How to get the fastest lap of a driver in FastF1?"

    rag_answer(question)
