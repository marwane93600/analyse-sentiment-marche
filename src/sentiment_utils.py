
from textblob import TextBlob
from textblob_fr import PatternTagger, PatternAnalyzer
import nltk

def ensure_nltk():
    """Télécharge les ressources NLTK si absentes (best-effort)."""
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        try:
            nltk.download("punkt", quiet=True)
        except Exception:
            pass  # Pas bloquant si réseau indisponible

def get_polarity(text: str) -> float:
    """Retourne la polarité d'un texte français (entre -1 et 1)."""
    blob = TextBlob(text, pos_tagger=PatternTagger(), analyzer=PatternAnalyzer())
    return blob.sentiment[0]

def get_sentiment_label(polarity: float) -> str:
    """Classe la polarité en Positif / Neutre / Négatif."""
    if polarity > 0.05:
        return "Positif"
    elif polarity < -0.05:
        return "Négatif"
    return "Neutre"
