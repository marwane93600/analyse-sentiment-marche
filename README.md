# Analyse de Sentiment d'Articles Économiques

> Projet Python — NLP | L3 CMI Data Science, Université Paris Nanterre

Pipeline complet pour collecter des actualités économiques françaises, analyser leur sentiment et visualiser les tendances.

## Aperçu

```
NewsAPI → Prétraitement → TextBlob (NLP) → Classification → CSV + Graphique
```

**3 labels :** Positif · Neutre · Négatif (polarité TextBlob ∈ [-1, 1])

## Structure

```
analyse-sentiment-marche/
├── src/
│   ├── app.py               # Pipeline principal
│   └── sentiment_utils.py   # Fonctions NLP
├── tests/
│   └── test_sentiment.py    # Tests unitaires (pytest)
├── requirements.txt
├── .env.example             # Template clé API
└── README.md
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

```bash
cp .env.example .env
# Renseigner NEWS_API_KEY dans .env
# Clé gratuite sur https://newsapi.org/
```

## Exécution

```bash
python src/app.py
```

**Sorties générées :**
- `articles_sentiment.csv` — résultats avec scores de polarité
- `sentiment_graphique.png` — répartition Positif / Neutre / Négatif

## Tests

```bash
pytest tests/ -v
```

## Stack technique

| Outil | Usage |
|-------|-------|
| Python 3.10+ | Langage principal |
| requests | Appels API NewsAPI |
| pandas | Manipulation des données |
| TextBlob + NLTK | Analyse de sentiment |
| matplotlib | Visualisation |
| python-dotenv | Gestion des secrets |
| pytest | Tests unitaires |

## Auteur

**Marwane El Bachir** — [LinkedIn](https://www.linkedin.com/in/marwane-el-bachir-400b8a389/)  
L3 CMI Data Science — Université Paris Nanterre
