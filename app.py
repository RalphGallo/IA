from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request
from src.preprocessing import clean_text, get_bilingual_stopwords

app = Flask(__name__)

MODELS_DIR = Path("models")

# Chargement des artefacts une seule fois au démarrage du serveur
vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
nb_model = joblib.load(MODELS_DIR / "model_1_nb.joblib")
lr_model = joblib.load(MODELS_DIR / "model_2_lr.joblib")
stop_words = get_bilingual_stopwords()


def build_simple_explanation(cleaned_text: str, nb_pred: int, lr_pred: int, lr_proba: float) -> str:
    """Génère une explication claire en quelques lignes selon les indices détectés."""
    tokens = cleaned_text.split()
    clues = []

    if "urltoken" in tokens:
        clues.append("la présence d'un lien externe (urltoken)")
    if "emailtoken" in tokens:
        clues.append("une adresse e-mail intégrée (emailtoken)")

    suspect_keywords = {
        "urgent", "urgente", "gratuit", "gratuite", "free", "win", "won", "gagne",
        "gagné", "prix", "prize", "cash", "argent", "compte", "account", "suspendu",
        "suspended", "cliquez", "click", "vérifier", "verify", "banque", "bank",
        "identifiants", "password", "offre", "offer", "cadeau", "félicitations",
        "congratulations", "claim", "réclamer", "virement", "loterie", "lottery",
    }
    found_suspects = [w for w in dict.fromkeys(tokens) if w in suspect_keywords][:4]
    if found_suspects:
        clues.append(f"des termes fréquents dans les fraudes ({', '.join(found_suspects)})")

    if nb_pred == 1 and lr_pred == 1:
        reason = " ; ".join(clues) if clues else "une combinaison de mots typique des campagnes indésirables"
        return (
            f"Les deux modèles classent ce message comme SPAM. "
            f"Le système a notamment repéré {reason}."
        )

    if nb_pred == 0 and lr_pred == 1:
        reason = " ; ".join(clues) if clues else "certains mots-clés sensibles détectés par le modèle pondéré"
        return (
            f"Verdict partagé : MultinomialNB reste prudent et le juge LÉGITIME, "
            f"mais LogisticRegression (plus sensible aux fraudes, {lr_proba:.1f} %) le signale comme SPAM "
            f"en raison de {reason}. Vérifiez l'expéditeur avant de cliquer."
        )

    if nb_pred == 1 and lr_pred == 0:
        return (
            "Verdict partagé : MultinomialNB suspecte un SPAM d'après la fréquence des mots, "
            "tandis que LogisticRegression le considère LÉGITIME. Restez vigilant."
        )

    if not tokens:
        return (
            "Ce message contient très peu de mots significatifs après nettoyage. "
            "Par défaut, les deux modèles le considèrent comme LÉGITIME."
        )

    return (
        "Les deux modèles s'accordent : ce message est LÉGITIME. "
        "Son vocabulaire correspond à une conversation normale et ne présente pas de signaux d'hameçonnage."
    )


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()

    if not text:
        return jsonify({"error": "Veuillez saisir un message avant de lancer l'analyse."}), 400

    cleaned = clean_text(text, stop_words)
    X_vec = vectorizer.transform([cleaned])

    nb_pred = int(nb_model.predict(X_vec)[0])
    nb_proba = float(nb_model.predict_proba(X_vec)[0][1]) * 100

    lr_pred = int(lr_model.predict(X_vec)[0])
    lr_proba = float(lr_model.predict_proba(X_vec)[0][1]) * 100

    explanation = build_simple_explanation(cleaned, nb_pred, lr_pred, lr_proba)

    return jsonify({
        "cleaned": cleaned,
        "nb": {
            "label": "SPAM" if nb_pred == 1 else "LÉGITIME",
            "is_spam": nb_pred == 1,
            "proba": round(nb_proba, 2),
        },
        "lr": {
            "label": "SPAM" if lr_pred == 1 else "LÉGITIME",
            "is_spam": lr_pred == 1,
            "proba": round(lr_proba, 2),
        },
        "explanation": explanation,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)