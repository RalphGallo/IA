from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DATA_PATH = Path("data/raw/data-augmented.csv")
PROCESSED_DIR = Path("data/processed")

#  Transformaton en liste bilingue 
def build_bilingual_set(sub_df: pd.DataFrame) -> pd.DataFrame:
    #Empile la colonne anglaise (text) et française (text_fr) en une seule colonne 'message'.
    en_part = sub_df[["text", "target"]].rename(columns={"text": "message"}).copy() # renomme la colonne text en message
    en_part["lang"] = "en" # rajoute une colonne lang pour indiquer la langue du message

    fr_part = sub_df[["text_fr", "target"]].rename(columns={"text_fr": "message"}).copy() # renomme la colonne text_fr en message
    fr_part["lang"] = "fr" # rajoute une colonne lang pour indiquer la langue du message

    combined = pd.concat([en_part, fr_part], ignore_index=True) # empile les deux parties sous une seule colonne message avec la colonne lang pour indiquer la langue
    return combined.sample(frac=1.0, random_state=42).reset_index(drop=True) # mélange les lignes de manière aléatoire pour éviter tout biais dans l'ordre des messages et réinitialise les index pour avoir une séquence continue.


def run_data_preparation() -> None:
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {RAW_DATA_PATH}. Vérifie qu'il est bien dans data/raw/."
        )

    #  Chargement et filtrage des colonnes
    df = pd.read_csv(RAW_DATA_PATH, index_col=0)
    df = df[["labels", "text", "text_fr"]].copy()

    #  Nettoyage des valeurs vides et des doublons
    df.dropna(inplace=True) # supprime les lignes contenant des valeurs manquantes dans n'importe quelle colonne
    df["text"] = df["text"].astype(str).str.strip() # supprime les espaces vides au début et à la fin de chaque message en anglais
    df["text_fr"] = df["text_fr"].astype(str).str.strip() # supprime les espaces vides au début et à la fin de chaque message en français
    df = df[(df["text"] != "") & (df["text_fr"] != "")]# elimine les lignes où les messages en anglais ou en français sont vides après le nettoyage des espaces
    df.drop_duplicates(subset=["text"], inplace=True) # supprime les doublons en se basant sur la colonne "text" (messages en anglais) pour ne conserver qu'une seule occurrence de chaque message unique.

    #  Encodage de la cible en valeurs numériques (0 = légitime, 1 = spam)
    df["target"] = (
        df["labels"]
        .astype(str) # convertit les valeurs de la colonne "labels" en chaînes de caractères pour pouvoir appliquer les méthodes suivantes
        .str.strip()
        .str.lower() # convertit les valeurs de la colonne "labels" en minuscules pour uniformiser les étiquettes, supprime les espaces vides au début et à la fin, puis encode les valeurs en 0 ou 1
        .apply(lambda x: 1 if x == "spam" else 0)
    ) # crée une nouvelle colonne "target" en encodant les valeurs de la colonne "labels" : si le label est "spam", la valeur correspondante dans "target" sera 1, sinon elle sera 0 (légitime).

    counts = df["target"].value_counts()
    pct = df["target"].value_counts(normalize=True) * 100
    print(f"Messages uniques retenus : {len(df)}")
    print(f"Légitimes (0) : {counts.get(0, 0)} ({pct.get(0, 0):.2f} %)")
    print(f"Spams (1)     : {counts.get(1, 0)} ({pct.get(1, 0):.2f} %)")

    #  Séparation stricte Train (80%) / Test (20%) AVANT empilement EN + FR
    train_raw, test_raw = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["target"]
    ) # stratify=df["target"] permet de s'assurer que la proportion de messages légitimes et de spams est maintenue dans les ensembles d'entraînement et de test, en fonction de la distribution de la colonne "target" dans l'ensemble de données d'origine.

    train_bilingual = build_bilingual_set(train_raw) # construit l'ensemble de données bilingue pour l'entraînement
    test_bilingual = build_bilingual_set(test_raw) # construit l'ensemble de données bilingue pour le test

    #  Sauvegarde dans data/processed/
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_out = PROCESSED_DIR / "train_bilingual.csv"
    test_out = PROCESSED_DIR / "test_bilingual.csv"

    train_bilingual.to_csv(train_out, index=False, encoding="utf-8")
    test_bilingual.to_csv(test_out, index=False, encoding="utf-8")

    print("\n Sauvegarde terminée :")
    print(f"  Train : {len(train_bilingual)} messages -> {train_out}")
    print(f"  Test  : {len(test_bilingual)} messages -> {test_out}")


if __name__ == "__main__":
    run_data_preparation()