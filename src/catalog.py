"""Učitavanje kataloga telefona i min-max normalizacija osobina.

Model nikad ne vidi sirove vrijednosti, nego samo razliku Δx = x_A − x_B,
pa je bitno da sve četiri osobine budu na istoj skali.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Redoslijed je FIKSAN: on definiše šta znači w[0], w[1], w[2], w[3] u cijelom projektu.
FEATURES = ["price_eur", "battery_mah", "screen_in", "weight_g"]

# Nazivi za korisnički interfejs (faza 6) i za objašnjenje preporuke (faza 4).
FEATURE_LABELS = {
    "price_eur": "cijena (€)",
    "battery_mah": "baterija (mAh)",
    "screen_in": "ekran (inč)",
    "weight_g": "težina (g)",
}

# Putanja se računa od lokacije ovog fajla, a ne od trenutnog direktorijuma,
# da bi i testovi i Streamlit aplikacija našli katalog bez obzira odakle se pokreću.
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "phones.csv"


def load_catalog(path=DEFAULT_PATH):
    """Učita katalog i provjeri da je ispravan. Vraća pandas DataFrame."""
    df = pd.read_csv(path)

    expected = ["name"] + FEATURES
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"U katalogu nedostaju kolone: {missing}")

    # Zadržavamo samo očekivane kolone i to u očekivanom redoslijedu.
    df = df[expected].copy()

    if df.isnull().to_numpy().any():
        raise ValueError("Katalog sadrži prazne vrijednosti.")

    duplicates = df.loc[df["name"].duplicated(), "name"].tolist()
    if duplicates:
        raise ValueError(f"Katalog sadrži duplirane nazive: {duplicates}")

    return df.reset_index(drop=True)


def normalize_features(df):
    """Min-max normalizacija po koloni: x' = (x − min) / (max − min).

    Rezultat je matrica oblika (n, 4) sa vrijednostima u [0, 1], gdje je
    0 najmanja, a 1 najveća vrijednost te osobine u katalogu. Red i matrice
    odgovara telefonu df.iloc[i].
    """
    X = df[FEATURES].to_numpy(dtype=float)
    lo = X.min(axis=0)
    hi = X.max(axis=0)
    span = hi - lo

    if np.any(span == 0):
        constant = [FEATURES[j] for j in np.flatnonzero(span == 0)]
        raise ValueError(
            f"Osobine imaju istu vrijednost za sve telefone, ne mogu se normalizovati: {constant}"
        )

    return (X - lo) / span


def load_normalized_catalog(path=DEFAULT_PATH):
    """Prečica: vraća (df, X) da se normalizacija nigdje u projektu ne ponavlja."""
    df = load_catalog(path)
    return df, normalize_features(df)
