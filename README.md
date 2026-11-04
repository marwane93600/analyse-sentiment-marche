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

## Comparaison avec un modèle français

`src/comparer_modeles.py` compare TextBlob à DistilCamemBERT-Sentiment, entraîné sur des avis Amazon et Allociné. Sur 97 articles sans doublon :

| Ton | TextBlob | DistilCamemBERT |
|-----|----------|-----------------|
| Neutre | 80 | 0 |
| Positif | 8 | 85 |
| Négatif | 9 | 12 |

Les deux outils ne sont d'accord que sur 8 articles et se contredisent sur 9. Il n'y a pas de classement humain de référence, donc ce test ne dit pas lequel a raison. Le modèle n'a pas été entraîné sur ce type de texte, et le ton d'un article est difficile à trancher, même à la main.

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
