import re
from pathlib import Path

import joblib
import nltk
import pandas as pd
from nltk.corpus import stopwords
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")


def get_bilingual_stopwords() -> set[str]:
    """Télécharge (si besoin) et fusionne les stopwords anglais et français."""
    try:
        en_stops = set(stopwords.words("english"))
        fr_stops = set(stopwords.words("french"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        en_stops = set(stopwords.words("english"))
        fr_stops = set(stopwords.words("french"))

    return en_stops.union(fr_stops)


def clean_text(text: str, stop_words: set[str]) -> str:
    """Nettoie un message texte bilingue (EN/FR) avant vectorisation."""
    text = str(text).lower()

    # Remplace les URLs et e-mails par des balises sémantiques utiles au détecteur
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\S+@\S+", " emailtoken ", text)

    # Garde uniquement les lettres (y compris les accents français) et les espaces
    text = re.sub(r"[^a-zàâäéèêëïîôöùûüÿçœæ\s]", " ", text)

    # Découpe en mots, retire les stopwords et les mots d'une seule lettre
    tokens = [
        word for word in text.split()
        if word not in stop_words and len(word) > 1
    ]
    return " ".join(tokens)


def run_preprocessing() -> tuple[csr_matrix, pd.Series, csr_matrix, pd.Series]:
    """Charge les données préparées, nettoie le texte et génère les matrices TF-IDF."""
    train_df = pd.read_csv(PROCESSED_DIR / "train_bilingual.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test_bilingual.csv")

    print("1. Chargement des stopwords bilingues (EN + FR)...")
    stop_words = get_bilingual_stopwords()

    print("2. Nettoyage NLP des messages...")
    train_clean = train_df["message"].apply(lambda msg: clean_text(msg, stop_words))
    test_clean = test_df["message"].apply(lambda msg: clean_text(msg, stop_words))

    print("3. Vectorisation TF-IDF (unigrammes + bigrammes)...")
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )

    # fit_transform UNIQUEMENT sur Train pour éviter toute fuite d'information
    X_train = vectorizer.fit_transform(train_clean)
    X_test = vectorizer.transform(test_clean)

    y_train = train_df["target"]
    y_test = test_df["target"]

    # Sauvegarde du vectoriseur pour l'inférence future (Étape 5)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    vec_path = MODELS_DIR / "tfidf_vectorizer.joblib"
    joblib.dump(vectorizer, vec_path)

    print(f"   Matrice X_train : {X_train.shape} (messages, caractéristiques)")
    print(f"   Matrice X_test  : {X_test.shape} (messages, caractéristiques)")
    print(f"   Vectoriseur sauvegardé -> {vec_path}")

    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    run_preprocessing()