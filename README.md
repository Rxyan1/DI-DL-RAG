# DI-DL-RAG : Pipeline RAG sur corpus non-structuré

**EFREI - Data Intégration & Data Lakes - M1 DE**
Rayane Zangui - 2025-2026

## Objectif

Construction d'un pipeline d'ingestion complet structuré selon l'architecture **médaillon (Bronze / Silver / Gold)** pour alimenter une chaîne RAG (Retrieval-Augmented Generation) sur un corpus de documentation technique.

## Corpus

**Thème : FastF1**, librairie Python pour l'accès et l'analyse de données de Formule 1 (télémétrie, chronos, résultats, stratégies).

| Document | Format | Source | Description |
|----------|--------|--------|-------------|
| `fastf1_core_api.html` | HTML | docs.fastf1.dev | API Core : Session, Laps, Telemetry, Results |
| `fastf1_general_functions.html` | HTML | docs.fastf1.dev | Fonctions générales : get_session, caching |
| `fastf1_events.html` | HTML | docs.fastf1.dev | Events et Sessions : EventSchedule, formats |
| `fastf1_readme.md` | Markdown | GitHub | README principal, présentation et installation |
| `fastf1_code_of_conduct.md` | Markdown | GitHub | Code of Conduct de la communauté |
| `fastf1_ergast_api.txt` | TXT | docs.fastf1.dev | Interface Ergast API, données historiques F1 |
| `fastf1_examples.txt` | TXT | docs.fastf1.dev | Galerie d'exemples et tutoriels |

**7 documents, 3 formats (HTML, Markdown, TXT)**, environ 478 Ko de données brutes.

Le script `src/fetch_corpus.py` permet de reconstituer intégralement le corpus.

## Architecture

```
corpus/              <- Documents sources bruts
data/
  bronze/            <- Ingestion brute + registre de traçabilité
  silver/            <- Texte nettoyé, découpé en chunks avec métadonnées
  gold/              <- Embeddings vectorisés dans LanceDB
src/
  fetch_corpus.py    <- Téléchargement du corpus
  bronze.py          <- Couche Bronze (ingestion brute)
  silver.py          <- Couche Silver (parsing, nettoyage, chunking)
  gold.py            <- Couche Gold (vectorisation, indexation)
  retrieve.py        <- Récupération + évaluation hit@k
  generate.py        <- Génération RAG (Ollama ou extractif)
  pipeline.py        <- Orchestrateur du pipeline complet
```

## Stack technique

| Composant | Outil | Justification |
|-----------|-------|---------------|
| Parsing HTML | BeautifulSoup4 | Robuste, gère le HTML malformé, extraction sélective du contenu |
| Parsing Markdown | Regex | Léger, suffisant pour nettoyer badges/images/liens |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | Local, rapide, 384 dimensions, bonne qualité sémantique |
| Store vectoriel | LanceDB | Embedded (pas de serveur), basé sur Apache Arrow, recherche kNN native |
| Génération | Ollama (gemma3) / fallback extractif | Local, gratuit, modèle léger |

## Stratégie de chunking (justification détaillée)

### Méthode : Découpage récursif par séparateurs logiques

**Paramètres :**
- `chunk_size = 512 caractères` (environ 100 à 130 tokens)
- `chunk_overlap = 64 caractères` (environ 12%)
- Séparateurs récursifs : `## ` puis `### ` puis `# ` puis `\n\n` puis `\n` puis `. ` puis ` `

### Pourquoi ces paramètres ?

**1. Taille de chunk (512 chars)**

Le modèle all-MiniLM-L6-v2 a une fenêtre de 256 tokens. 512 caractères représentent environ 100 à 130 tokens en anglais technique, ce qui :
- Reste dans la fenêtre du modèle (pas de troncature)
- Capture un concept complet (un paragraphe, une signature de méthode avec description)
- Donne assez de contexte pour une recherche sémantique précise

Un chunk trop petit (100 chars) perdrait le contexte sémantique. Un chunk trop grand (2000 chars) diluerait le signal dans le bruit et dépasserait la fenêtre du modèle.

**2. Recouvrement (64 chars, environ 12%)**

Le recouvrement assure la continuité entre chunks adjacents :
- Évite de couper une idée entre deux chunks
- 12% est le compromis empirique recommandé (LangChain, LlamaIndex)
- Trop de recouvrement (>25%) = redondance qui pollue le recall
- Pas de recouvrement = risque de perte d'information aux frontières

**3. Séparateurs récursifs**

Le découpage essaie d'abord les séparateurs les plus "significatifs" :
1. **Titres Markdown** (`##`, `###`, `#`) : préserve les sections logiques
2. **Paragraphes** (`\n\n`) : respecte la structure du texte
3. **Lignes** (`\n`) : découpe fine si nécessaire
4. **Phrases** (`. `) puis **mots** (` `) : dernier recours

Cela garantit qu'un chunk correspond idéalement à une section ou un paragraphe cohérent, et non à une coupe arbitraire au milieu d'une phrase.

### Résultats du chunking

| Document | Format | Taille brute | Après nettoyage | Ratio | Chunks |
|----------|--------|-------------|----------------|-------|--------|
| core_api.html | HTML | 254K | 55K | 21.7% | 113 |
| general_functions.html | HTML | 90K | 17K | 19.1% | 38 |
| events.html | HTML | 69K | 12K | 16.6% | 24 |
| readme.md | MD | 2.6K | 2.1K | 82.0% | 8 |
| code_of_conduct.md | MD | 10.9K | 10.9K | 100% | 30 |
| ergast_api.txt | TXT | 58.7K | 54.4K | 92.7% | 111 |
| examples.txt | TXT | 1.8K | 1.8K | 100% | 5 |
| **Total** | | **478 Ko** | **153K** | | **329 chunks** |

Le nettoyage HTML supprime environ 80% du boilerplate (navigation, sidebar, scripts, CSS).

## Modèle d'embeddings

**all-MiniLM-L6-v2** (sentence-transformers)

| Propriété | Valeur |
|-----------|--------|
| Dimensions | 384 |
| Fenêtre max | 256 tokens |
| Taille du modèle | environ 80 Mo |
| Métrique de similarité | Cosine similarity |
| Exécution | Locale (CPU), pas d'API externe |

**Pourquoi ce modèle ?**
- Léger et rapide (vectorisation de 329 chunks en environ 7 secondes)
- Bonne qualité sémantique pour la recherche documentaire
- Recommandé par le sujet, largement validé par la communauté
- Fonctionne sans GPU ni connexion API

## Résultats de l'évaluation

### Questions de référence

| # | Question | Source attendue | Hit@5 | Rang |
|---|----------|----------------|-------|------|
| 1 | How to install FastF1 with pip or conda? | fastf1_readme.md | **OUI** | 1 |
| 2 | What are the main data objects in FastF1 core? | fastf1_core_api.html | **OUI** | 1 |
| 3 | How to get the fastest lap using pick_fastest? | fastf1_core_api.html | **OUI** | 1 |
| 4 | What are event formats (conventional, sprint)? | fastf1_events.html | **OUI** | 1 |
| 5 | How does the Ergast API interface work? | fastf1_ergast_api.txt | **OUI** | 2 |

### Métriques

| Métrique | Valeur |
|----------|--------|
| **Precision@5** | **100% (5/5)** |
| Hit@1 | 80% (4/5) |
| Rang moyen des hits | 1.2 |

### Commentaire

Les 5 questions ont trouvé le bon chunk dans le top-5. Le score moyen de distance est faible (0.2 à 0.8), ce qui indique une bonne correspondance sémantique. La seule question qui n'est pas au rang 1 est Q5 (Ergast API, rang 2) car un chunk de la page events mentionnant "Ergast API" apparaît légèrement avant le chunk dédié de la documentation Ergast. C'est un résultat cohérent puisque les deux documents parlent de l'Ergast API.

La stratégie de chunking récursif et le modèle all-MiniLM-L6-v2 fonctionnent très bien pour ce corpus de documentation technique F1.

## RAG vs Long Context

### Le problème

Faut-il mettre tout le corpus dans le contexte d'un LLM (long context), ou implémenter un pipeline RAG qui récupère sélectivement les passages pertinents ?

### Chiffres de notre corpus

| Métrique | Valeur |
|----------|--------|
| Taille brute du corpus | 478 Ko (environ 125 000 tokens) |
| Après nettoyage | 153 Ko (environ 40 000 tokens) |
| Chunks générés | 329 |
| Tokens par requête RAG | environ 500 à 2 500 tokens (top-5 chunks) |

### Fenêtres de contexte des LLM actuels (2025)

| Modèle | Fenêtre de contexte | Coût input (par 1M tokens) |
|--------|---------------------|---------------------------|
| GPT-4o | 128K tokens | environ 2,50 $ |
| Claude 3.5 Sonnet | 200K tokens | environ 3,00 $ |
| Gemini 1.5 Pro | 2M tokens | environ 1,25 $ |
| Gemma 3 (local, 4B) | 128K tokens | Gratuit (local) |
| Llama 3 (local, 8B) | 128K tokens | Gratuit (local) |

### Analyse comparative

| Critère | Long Context | RAG |
|---------|-------------|-----|
| **Latence** | Élevée (5 à 30s pour 100K tokens) | Faible (1 à 3s pour 2K tokens) |
| **Coût par requête** (API) | 0,02 à 0,40 $ pour 125K tokens | 0,001 à 0,008 $ pour 2K tokens |
| **Coût 100 requêtes/jour** | 2 à 40 $/jour | 0,10 à 0,80 $/jour |
| **Précision** | Bonne si le corpus tient dans la fenêtre | Dépend de la qualité du retrieval (100% ici) |
| **Fraîcheur** | Recharger tout le contexte à chaque mise à jour | Ré-indexer seulement les documents modifiés |
| **Scalabilité** | Limitée par la fenêtre de contexte | Linéaire (store vectoriel supporte des millions de chunks) |

### Seuil de basculement

Pour notre corpus nettoyé (environ 40K tokens) : le **long context suffit**. Le corpus tient dans la fenêtre de la plupart des LLM, la latence est acceptable.

Le **RAG devient préférable** quand :
- **Taille** : le corpus dépasse 50K à 100K tokens (au-delà, la latence et les coûts du long context explosent, et les LLM perdent en précision avec le phénomène "lost in the middle")
- **Coût** : à partir d'environ 50 requêtes/jour sur un corpus de 100K+ tokens, le RAG est 10 à 100 fois moins cher
- **Fraîcheur** : si les documents changent fréquemment (nouvelles saisons F1, mises à jour de la doc FastF1), le RAG permet des mises à jour incrémentales
- **Volume** : pour des corpus de plus d'1M de tokens (toute la documentation F1 historique depuis 1950), le RAG est la seule option viable

### Ordre de grandeur

| Taille corpus | Recommandation | Raison |
|---------------|---------------|--------|
| Moins de 50K tokens | Long context | Simple, précis, coût raisonnable |
| 50K à 200K tokens | Dépend du cas d'usage | Long context si haute précision requise, RAG si coût/latence importants |
| Plus de 200K tokens | RAG | Nécessaire pour la scalabilité, le coût et la latence |
| Plus d'1M de tokens | RAG obligatoire | Aucun LLM ne peut traiter efficacement ce volume en contexte |

### Quelle place pour le long context ?

Le long context n'est pas un concurrent du RAG mais un **complément** :
- **Étape de synthèse** : après retrieval, injecter les chunks dans un long context pour une réponse plus nuancée
- **Petits corpus spécialisés** : documentation d'une seule librairie (moins de 50 pages)
- **Prototypage** : tester rapidement un concept avant d'investir dans un pipeline RAG
- **Tâches mono-document** : résumé, traduction, analyse d'un seul document

Le futur est probablement dans les **architectures hybrides** : RAG pour la sélection grossière des documents pertinents, puis long context pour l'analyse fine des passages récupérés.

## Installation et exécution

```bash
# 1. Installer les dépendances
py -m pip install -r requirements.txt

# 2. Télécharger le corpus et exécuter le pipeline complet
py src/pipeline.py --fetch

# 3. Ou étape par étape :
py src/fetch_corpus.py        # Télécharger le corpus
py src/bronze.py              # Ingestion brute
py src/silver.py              # Parsing et chunking
py src/gold.py                # Vectorisation et indexation
py src/retrieve.py            # Évaluation hit@k

# 4. Poser une question
py src/generate.py "How to get telemetry data for a specific driver?"

# 5. Pipeline complet avec question
py src/pipeline.py --fetch --query "What event formats exist in FastF1?"
```

### Prérequis

- Python 3.9+
- Environ 500 Mo d'espace disque (modèle d'embeddings + données)
- (Optionnel) Ollama avec gemma3 pour la génération LLM

## Auteur

Rayane Zangui - EFREI M1 Data Engineering - 2025-2026
