"""Preporuka Top 3 i objašnjenje naučenih preferencija.

Skor telefona je s_i = w · x_i nad NORMALIZOVANIM osobinama, isto kao što
model uči nad Δx = x_A − x_B: ako je w·Δx > 0, onda je s_A > s_B, pa su
rangiranje i predviđanje parova ista stvar.

Funkcije su čiste i razdvojene: one koje vraćaju podatke (skorovi, rang,
udjeli) ne proizvode tekst, a one koje proizvode tekst ne računaju rang.
Faza 5 (evaluacija) i faza 6 (aplikacija) koriste ISTU funkciju rank_phones,
da Top-1/Top-3 u izvještaju bude identično onome što korisnik vidi.
"""

import numpy as np

from src.catalog import FEATURES, FEATURE_LABELS

# --- Pragovi za pošteno objašnjenje ---------------------------------------
#
# CLOSE_RATIO je UKLONJEN posle faze 5. Tekst je ranije dijelio objašnjenja na
# "najvažnije ti je bilo X" i "podjednako su ti bili važni X i Y" (prag 0.8).
# Evaluacija je pokazala da nijedna od te dvije tvrdnje nije opravdana:
#   * prava najvažnija osobina se pogađa u 52.1% slučajeva (T1), a slučajno
#     pogađanje među 4 osobine je 25% — bolje od slučaja, ali daleko od tvrdnje;
#   * okidač "podjednako" palio se u 29.5% slučajeva kod korisnika kojima su
#     osobine STVARNO bliske i u 24.1% kod onih kojima nisu (T5), pa o korisniku
#     nije govorio gotovo ništa.
# Zato tekst sada iznosi samo ono što znamo tačno — udjele — i uokviruje ih
# sa "tvoji odgovori". Pravilo praga živi još samo u src/simulate.py, da bi
# tabela T5 ostala reproducibilna.

# NEGLIGIBLE_SHARE: udio ispod 10% je manje od 40% onoga što bi osobina dobila
# pri potpunoj ravnodušnosti (0.25), pa je njen smjer vjerovatnije posljedica
# šuma u odgovorima nego prave preferencije. Takvu osobinu ne tumačimo.
NEGLIGIBLE_SHARE = 0.10

# Ispod ove norme nema nikakve informacije (nijedan odgovor), pa rangiranje
# nije definisano i funkcije podižu ValueError umjesto da vrate proizvoljan red.
MIN_WEIGHT_NORM = 1e-12

# Riječi za smjer, za OBA predznaka svake osobine:
#   kratka forma  -> za poređenje sa jedinicom ("200 € jeftiniji")
#   puna forma    -> za rečenicu o važnosti ("da je jeftiniji")
DIRECTIONS = {
    "price_eur": {
        -1: ("jeftiniji", "da je jeftiniji"),
        +1: ("skuplji", "da je skuplji"),
    },
    "battery_mah": {
        +1: ("veća baterija", "da ima veću bateriju"),
        -1: ("manja baterija", "da ima manju bateriju"),
    },
    "screen_in": {
        +1: ("veći ekran", "da ima veći ekran"),
        -1: ("manji ekran", "da ima manji ekran"),
    },
    "weight_g": {
        -1: ("lakši", "da je lakši"),
        +1: ("teži", "da je teži"),
    },
}

# Imena osobina u nominativu, za nabrajanje nebitnih osobina.
FEATURE_NOUNS = {
    "price_eur": "cijena",
    "battery_mah": "baterija",
    "screen_in": "ekran",
    "weight_g": "težina",
}

# Formati sa stvarnim jedinicama.
UNIT_FORMATS = {
    "price_eur": "{:.0f} €",
    "battery_mah": "{:.0f} mAh",
    "screen_in": "{:.2f}″",
    "weight_g": "{:.0f} g",
}


def _checked_weights(w):
    """Provjeri oblik i da w nije nula-vektor."""
    w = np.asarray(w, dtype=float)
    if w.shape != (len(FEATURES),):
        raise ValueError(f"w mora imati oblik ({len(FEATURES)},), a ima {w.shape}.")
    if np.linalg.norm(w) <= MIN_WEIGHT_NORM:
        raise ValueError(
            "Nema dovoljno podataka: sve težine su nula, pa rangiranje telefona "
            "nije definisano. Potreban je barem jedan odgovor."
        )
    return w


def _direction(feature, value):
    """Riječi za smjer; value >= 0 se tretira kao + (udio je tada ionako nula)."""
    return DIRECTIONS[feature][1 if value >= 0 else -1]


def _join(parts):
    """'a', 'a i b', 'a, b i c' — nabrajanje na crnogorskom."""
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " i " + parts[-1]


# --- Podaci ---------------------------------------------------------------

def scores(w, X):
    """s_i = w · x_i za svaki telefon."""
    return np.asarray(X, dtype=float) @ _checked_weights(w)


def rank_phones(w, X):
    """Indeksi svih telefona, od najboljeg ka najgorem.

    Izjednačenje se rješava deterministički: stabilni argsort čuva izvorni
    redoslijed, pa pri istom skoru pobjeđuje telefon sa manjim indeksom u katalogu.
    """
    return np.argsort(-scores(w, X), kind="stable")


def top_k(w, X, k=3):
    """Top k telefona po skoru."""
    return rank_phones(w, X)[:k]


def feature_importance(w):
    """Udjeli |w_j| / Σ|w| — nenegativni i sabiraju se u 1."""
    absolute = np.abs(_checked_weights(w))
    return absolute / absolute.sum()


# --- Tekst ----------------------------------------------------------------

def importance_sentence(w):
    """Čitanje odgovora, bez tvrdnje o korisniku.

    Rečenica ne proglašava ni pobjednika ("najvažnije ti je bilo X") ni
    izjednačenje ("podjednako"), jer faza 5 pokazuje da ni jedno ni drugo
    nije opravdano sa 6 odgovora (vidi komentar uz prage gore). Iznose se
    udjeli, koji su tačna funkcija naučenog w, uokvireni sa "tvoji odgovori",
    pa je rečenica istinita po konstrukciji.

    Osobine sa udjelom ispod NEGLIGIBLE_SHARE se ne tumače kao "nebitne"
    korisniku, nego kao one o kojima odgovori ne govore mnogo: mali udio
    jednako može značiti da osobina korisniku nije važna i da je 6 pitanja
    nije razdvojilo.
    """
    w = _checked_weights(w)
    shares = feature_importance(w)
    order = np.argsort(-shares, kind="stable")

    # Udjeli se sabiraju u 1, a osobina ih ima 4, pa je najveći bar 0.25:
    # lista `main` nikad nije prazna.
    main = [j for j in order if shares[j] >= NEGLIGIBLE_SHARE]
    minor = [j for j in order if shares[j] < NEGLIGIBLE_SHARE]

    described = [
        f"{_direction(FEATURES[j], w[j])[1]} ({shares[j]:.0%})" for j in main
    ]
    text = f"Tvoji odgovori najviše liče na nekoga kome je važno {_join(described)}."

    if minor:
        unclear = [f"{FEATURE_NOUNS[FEATURES[j]]} ({shares[j]:.0%})" for j in minor]
        text += (" O ovome tvoji odgovori ne govore mnogo: "
                 + ", ".join(unclear) + ".")
    return text


def comparison_sentence(w, df, X, first, second):
    """Po kojim osobinama je telefon `first` bolji od `second`, u pravim jedinicama.

    Doprinos osobine j razlici skorova je w_j·(x_first,j − x_second,j), a suma
    tih doprinosa je točno s_first − s_second. Navodimo najviše dvije osobine
    sa pozitivnim doprinosom, tj. one zbog kojih je prvi telefon pobijedio.
    """
    w = _checked_weights(w)
    Xn = np.asarray(X, dtype=float)
    contributions = w * (Xn[first] - Xn[second])

    name_first = df["name"].iloc[first]
    name_second = df["name"].iloc[second]

    helpful = [j for j in np.argsort(-contributions, kind="stable")
               if contributions[j] > 0]
    if not helpful:
        return f"{name_first} i {name_second} su ti po preferencijama izjednačeni."

    parts = []
    for j in helpful[:2]:
        feature = FEATURES[j]
        raw = float(df[feature].iloc[first]) - float(df[feature].iloc[second])
        word = _direction(feature, raw)[0]
        parts.append(f"{UNIT_FORMATS[feature].format(abs(raw))} {word}")

    return f"{name_first} u odnosu na {name_second}: {_join(parts)}."


def phone_specs(df, index):
    """Osobine jednog telefona u pravim jedinicama, kao parovi (naziv, vrijednost).

    Stoji ovdje, a ne u aplikaciji, da bi app.py ostao samo crtanje: formati
    jedinica su već definisani u UNIT_FORMATS i koriste ih i poređenje #1 vs #2
    i kartice telefona.
    """
    return [
        (FEATURE_LABELS[f].split(" (")[0],
         UNIT_FORMATS[f].format(float(df[f].iloc[index])))
        for f in FEATURES
    ]
