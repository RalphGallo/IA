from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from src.preprocessing import run_preprocessing

MODELS_DIR = Path("models")


def train_two_models() -> tuple[MultinomialNB, LogisticRegression]:
    """Entraîne deux modèles distincts sur les matrices TF-IDF et les sauvegarde."""
    X_train, y_train, _, _ = run_preprocessing()

    print("\n1. Entraînement du Modèle 1 : Multinomial Naive Bayes...")
    nb_model = MultinomialNB(alpha=0.5) # L'hyperparamètre alpha est utilisé pour le lissage de Laplace, ce qui permet d'éviter les problèmes liés aux probabilités nulles pour les mots qui n'apparaissent pas dans l'ensemble d'entraînement. Un alpha de 0.5 est un compromis entre le lissage et la préservation des probabilités observées.
    nb_model.fit(X_train, y_train) # Entraîne le modèle Naive Bayes sur les données d'entraînement (X_train) et les étiquettes correspondantes (y_train). Le modèle apprend les probabilités conditionnelles des mots en fonction de la classe (spam ou légitime) à partir de l'ensemble d'entraînement.

    print("2. Entraînement du Modèle 2 : Régression Logistique (pondérée)...")
    lr_model = LogisticRegression(
        C=2.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    ) # C=2.0 : L'hyperparamètre de régularisation C contrôle la force de la régularisation dans le modèle de régression logistique. Une valeur plus élevée de C signifie moins de régularisation, ce qui peut permettre au modèle de mieux s'adapter aux données d'entraînement, mais peut également entraîner un surapprentissage. Ici, C=2.0 est choisi pour trouver un équilibre entre l'ajustement aux données et la généralisation.
    lr_model.fit(X_train, y_train) # Entraîne le modèle de régression logistique sur les données d'entraînement (X_train) et les étiquettes correspondantes (y_train). Le modèle apprend à prédire la probabilité qu'un message soit un spam ou légitime en fonction des caractéristiques extraites des messages.

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    nb_path = MODELS_DIR / "model_1_nb.joblib"
    lr_path = MODELS_DIR / "model_2_lr.joblib"

    joblib.dump(nb_model, nb_path)
    joblib.dump(lr_model, lr_path)

    print(f"   Modèle 1 sauvegardé -> {nb_path}")
    print(f"   Modèle 2 sauvegardé -> {lr_path}")

    return nb_model, lr_model


if __name__ == "__main__":
    train_two_models()