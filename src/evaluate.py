from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


def clean_for_eval(text: str, stop_words: set[str]) -> str:
    """Réapplique exactement le même nettoyage NLP qu'à l'entraînement."""
    import re

    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\S+@\S+", " emailtoken ", text)
    text = re.sub(r"[^a-zàâäéèêëïîôöùûüÿçœæ\s]", " ", text)
    tokens = [
        word for word in text.split()
        if word not in stop_words and len(word) > 1
    ]
    return " ".join(tokens)


def compute_metrics(name: str, y_true: pd.Series, y_pred) -> dict:
    """Calcule les métriques clés d'un modèle sur le jeu de test."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "Modèle": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Précision (Spam)": precision_score(y_true, y_pred, zero_division=0),
        "Rappel (Spam)": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score (Spam)": f1_score(y_true, y_pred, zero_division=0),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def run_evaluation() -> None:
    """Évalue les deux modèles sauvegardés sur le jeu de test bilingue."""
    from src.preprocessing import get_bilingual_stopwords

    test_df = pd.read_csv(PROCESSED_DIR / "test_bilingual.csv")
    vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
    nb_model = joblib.load(MODELS_DIR / "model_1_nb.joblib")
    lr_model = joblib.load(MODELS_DIR / "model_2_lr.joblib")

    stop_words = get_bilingual_stopwords()
    test_clean = test_df["message"].apply(lambda msg: clean_for_eval(msg, stop_words))
    X_test = vectorizer.transform(test_clean)
    y_test = test_df["target"]

    nb_pred = nb_model.predict(X_test)
    lr_pred = lr_model.predict(X_test)

    results = [
        compute_metrics("MultinomialNB", y_test, nb_pred),
        compute_metrics("LogisticRegression (balanced)", y_test, lr_pred),
    ]

    summary_df = pd.DataFrame(results)

    lines = [
        "=== COMPARAISON DES MODÈLES SUR LE JEU DE TEST BILINGUE (EN + FR) ===",
        f"Nombre de messages de test : {len(y_test)}",
        "",
    ]

    for row in results:
        lines.extend([
            f"--- {row['Modèle']} ---",
            f"  Accuracy         : {row['Accuracy'] * 100:.2f} %",
            f"  Précision (Spam) : {row['Précision (Spam)'] * 100:.2f} %",
            f"  Rappel (Spam)    : {row['Rappel (Spam)'] * 100:.2f} %",
            f"  F1-Score (Spam)  : {row['F1-Score (Spam)'] * 100:.2f} %",
            f"  Matrice confusion: TN={row['TN']} | FP={row['FP']} | FN={row['FN']} | TP={row['TP']}",
            "",
        ])

    report_text = "\n".join(lines)
    print(report_text)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "evaluation_comparison.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"Rapport sauvegardé -> {report_path}")


if __name__ == "__main__":
    run_evaluation()