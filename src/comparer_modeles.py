"""Compare TextBlob et un modèle français sur les articles de articles_sentiment.csv.

Il n'y a pas de classement humain de référence : ce script mesure si les deux
outils sont d'accord, pas lequel a raison.

Utilisation : pip install torch transformers
              python src/comparer_modeles.py articles_sentiment.csv
"""
import sys
from collections import Counter

import pandas as pd
from transformers import pipeline

MODELE = "cmarkea/distilcamembert-base-sentiment"


def etoiles_vers_ton(scores):
    """1-2 étoiles : négatif, 3 : neutre, 4-5 : positif."""
    p = {s["label"]: s["score"] for s in scores}
    tons = {
        "Négatif": p["1 star"] + p["2 stars"],
        "Neutre": p["3 stars"],
        "Positif": p["4 stars"] + p["5 stars"],
    }
    return max(tons, key=tons.get)


def main(chemin):
    articles = pd.read_csv(chemin).drop_duplicates(subset="title")
    classifieur = pipeline("text-classification", model=MODELE, top_k=None,
                           truncation=True, max_length=512, device="cpu")
    textes = (articles["title"] + ". " + articles["description"]).tolist()
    articles["modele"] = [etoiles_vers_ton(s) for s in classifieur(textes, batch_size=8)]

    print(len(articles), "articles")
    print("TextBlob :", dict(Counter(articles["sentiment"])))
    print("Modèle   :", dict(Counter(articles["modele"])))
    print("Accord   :", int((articles["sentiment"] == articles["modele"]).sum()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "articles_sentiment.csv")
