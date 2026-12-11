import argparse
from pathlib import Path

import joblib

from src.preprocessing import clean_text, get_bilingual_stopwords

MODELS_DIR = Path("models")


def load_artifacts():
    """Charge le vectoriseur TF-IDF et les deux modèles entraînés."""
    vec_path = MODELS_DIR / "tfidf_vectorizer.joblib"
    nb_path = MODELS_DIR / "model_1_nb.joblib"
    lr_path = MODELS_DIR / "model_2_lr.joblib"

    for path in (vec_path, nb_path, lr_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Artefact manquant : {path}. Lance d'abord 'python -m src.train_models'."
            )

    vectorizer = joblib.load(vec_path)
    nb_model = joblib.load(nb_path)
    lr_model = joblib.load(lr_path)
    stop_words = get_bilingual_stopwords()
    return vectorizer, nb_model, lr_model, stop_words


def predict_email(email_text: str, vectorizer, nb_model, lr_model, stop_words: set[str]) -> dict:
    """Prédit si un e-mail est un spam (1) ou légitime (0) avec les deux modèles."""
    cleaned = clean_text(email_text, stop_words)
    X_vec = vectorizer.transform([cleaned])

    nb_pred = int(nb_model.predict(X_vec)[0])
    nb_proba = float(nb_model.predict_proba(X_vec)[0][1])

    lr_pred = int(lr_model.predict(X_vec)[0])
    lr_proba = float(lr_model.predict_proba(X_vec)[0][1])

    return {
        "original": email_text,
        "cleaned": cleaned,
        "nb_label": "SPAM" if nb_pred == 1 else "LÉGITIME",
        "nb_spam_proba": nb_proba * 100,
        "lr_label": "SPAM" if lr_pred == 1 else "LÉGITIME",
        "lr_spam_proba": lr_proba * 100,
    }


def run_demo_predictions() -> None:
    """Teste les modèles sur un échantillon bilingue (FR et EN)."""
    vectorizer, nb_model, lr_model, stop_words = load_artifacts()

    samples = [
        "Bonjour Ralph, peux-tu m'envoyer le compte rendu du TP d'informatique avant demain 14h ?",
        "URGENT : Votre compte est suspendu ! Cliquez ici pour vérifier vos identifiants : http://bit.ly/fake-bank",
        "Hey, are we still meeting at the library at 3 PM to review the algorithm notes?",
        "Congratulations! You won a $5,000 cash prize. Send your bank details to claim now.",
    ]

    print("=== TESTS DE PRÉDICTION SUR NOUVEAUX E-MAILS (BILINGUE) ===\n")
    for idx, msg in enumerate(samples, start=1):
        res = predict_email(msg, vectorizer, nb_model, lr_model, stop_words)
        print(f"[{idx}] Message : {res['original']}")
        print(f"    Nettoyé : {res['cleaned'] or '(aucun mot clé retenu)'}")
        print(f"    -> MultinomialNB      : {res['nb_label']} (proba spam : {res['nb_spam_proba']:.2f} %)")
        print(f"    -> LogisticRegression : {res['lr_label']} (proba spam : {res['lr_spam_proba']:.2f} %)\n")


def run_interactive_mode() -> None:
    """Permet de tester des messages saisis manuellement dans le terminal."""
    vectorizer, nb_model, lr_model, stop_words = load_artifacts()
    print("=== MODE INTERACTIF (Tape 'quit' ou 'exit' pour quitter) ===")

    while True:
        try:
            user_input = input("\nMessage à analyser > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nFermeture du mode interactif.")
            break

        if user_input.lower() in {"quit", "exit", "q"}:
            print("Au revoir !")
            break

        if not user_input:
            continue

        res = predict_email(user_input, vectorizer, nb_model, lr_model, stop_words)
        print(f"  MultinomialNB      : {res['nb_label']} ({res['nb_spam_proba']:.2f} % spam)")
        print(f"  LogisticRegression : {res['lr_label']} ({res['lr_spam_proba']:.2f} % spam)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prédiction de spam sur nouveaux e-mails.")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Lance une boucle interactive pour tester des messages en direct.",
    )
    args = parser.parse_args()

    if args.interactive:
        run_interactive_mode()
    else:
        run_demo_predictions()