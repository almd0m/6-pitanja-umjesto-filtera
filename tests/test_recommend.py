"""Testovi za fazu 4: Top 3 i objašnjenje."""

import numpy as np
import pytest

from src.catalog import FEATURES, load_normalized_catalog
from src.recommend import (
    DIRECTIONS,
    NEGLIGIBLE_SHARE,
    comparison_sentence,
    feature_importance,
    importance_sentence,
    rank_phones,
    scores,
    top_k,
)

PRICE = FEATURES.index("price_eur")

# Tezine iz primjera faze 3 (korisnik koji voli nisku cijenu, pa bateriju).
W_PHASE3 = np.array([-0.719, 0.587, 0.110, -0.118])

EXPECTED_WORDS = {
    ("price_eur", -1): "jeftiniji",
    ("price_eur", +1): "skuplji",
    ("battery_mah", +1): "veća baterija",
    ("battery_mah", -1): "manja baterija",
    ("screen_in", +1): "veći ekran",
    ("screen_in", -1): "manji ekran",
    ("weight_g", -1): "lakši",
    ("weight_g", +1): "teži",
}


@pytest.fixture(scope="module")
def catalog():
    return load_normalized_catalog()


# --- Top 3 ----------------------------------------------------------------

def test_top3_matches_brute_force_sorting(catalog):
    _, X = catalog
    w = np.array([-2.0, 0.8, 0.4, -1.0])
    s = scores(w, X)
    expected = sorted(range(len(X)), key=lambda i: (-s[i], i))[:3]
    assert list(top_k(w, X)) == expected


def test_price_only_weights_give_three_cheapest(catalog):
    df, X = catalog
    w = np.zeros(len(FEATURES))
    w[PRICE] = -1.0
    cheapest = list(np.argsort(df["price_eur"].to_numpy(), kind="stable")[:3])
    assert list(top_k(w, X)) == cheapest


def test_ranking_is_scale_invariant(catalog):
    _, X = catalog
    w = np.array([-1.3, 0.9, -0.2, 0.6])
    assert np.array_equal(top_k(w, X), top_k(5.0 * w, X))
    assert np.array_equal(rank_phones(w, X), rank_phones(5.0 * w, X))


def test_ranking_breaks_ties_by_catalog_index():
    # Dva telefona sa identicnim osobinama: pobjedjuje manji indeks.
    X = np.array([[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5], [0.0, 0.0, 0.0, 0.0]])
    w = np.array([1.0, 1.0, 1.0, 1.0])
    assert list(rank_phones(w, X)) == [0, 1, 2]


# --- Udjeli ---------------------------------------------------------------

def test_importance_shares_are_nonnegative_and_sum_to_one():
    for w in (W_PHASE3, np.array([3.0, -0.5, 0.0, 2.0]), np.array([0.0, 0.0, 1e-3, 0.0])):
        shares = feature_importance(w)
        assert np.all(shares >= 0)
        assert shares.sum() == pytest.approx(1.0)


# --- Rijeci za smjer, oba predznaka svake osobine -------------------------

def test_direction_words_are_correct_for_both_signs():
    for (feature, sign), word in EXPECTED_WORDS.items():
        assert DIRECTIONS[feature][sign][0] == word


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("sign", [+1, -1])
def test_sentence_uses_right_direction_for_each_sign(feature, sign):
    # Samo jedna osobina je nenulta -> ona je sigurno najvaznija.
    w = np.zeros(len(FEATURES))
    w[FEATURES.index(feature)] = sign * 1.0
    sentence = importance_sentence(w)
    assert DIRECTIONS[feature][sign][1] in sentence
    assert sentence.startswith("Tvoji odgovori najviše liče na nekoga kome je važno")


# --- Postenje prema nesigurnosti -----------------------------------------

# Posle faze 5 tekst ne smije ni proglasiti pobjednika ni tvrditi izjednacenje:
# pogodak najvaznije osobine je 52.1% (T1), a okidac "podjednako" se palio skoro
# jednako cesto kod bliskih i nebliskih korisnika (T5).
FORBIDDEN_WORDS = ("Najvažnije", "najvažnije", "Podjednako", "podjednako",
                   "presudn", "Nije ti bilo bitno")


@pytest.mark.parametrize("w", [
    np.array([-0.7189, 0.5872, 0.1099, -0.1185]),   # dvije bliske osobine
    np.array([-1.0, 0.1, 0.05, 0.05]),              # jedna dominantna
    np.array([-0.3, 0.3, 0.3, -0.3]),               # sve cetiri jednake
])
def test_sentence_never_declares_a_winner_or_a_tie(w):
    sentence = importance_sentence(w)
    for word in FORBIDDEN_WORDS:
        assert word not in sentence, word


def test_sentence_shows_the_share_of_every_feature():
    """Udjeli su tacna funkcija w, pa se svi prikazuju — bilo u glavnom
    nabrajanju, bilo medu onima o kojima odgovori ne govore mnogo."""
    for w in (W_PHASE3, np.array([-1.0, 0.1, 0.05, 0.05])):
        sentence = importance_sentence(w)
        assert sentence.count("%)") == len(FEATURES)


def test_close_weights_are_both_listed_with_their_shares():
    shares = feature_importance(W_PHASE3)
    sentence = importance_sentence(W_PHASE3)
    assert "da je jeftiniji" in sentence
    assert "da ima veću bateriju" in sentence
    for j in range(len(FEATURES)):
        if shares[j] >= NEGLIGIBLE_SHARE:
            assert f"({shares[j]:.0%})" in sentence


def test_small_shares_are_reported_as_unclear_not_as_unimportant():
    shares = feature_importance(W_PHASE3)
    small = [FEATURES[j] for j in range(len(FEATURES)) if shares[j] < NEGLIGIBLE_SHARE]
    assert small, "primjer mora imati barem jednu osobinu sa malim udjelom"

    sentence = importance_sentence(W_PHASE3)
    assert "O ovome tvoji odgovori ne govore mnogo" in sentence
    assert "ekran" in sentence and "težina" in sentence


def test_dominant_weight_is_listed_without_superlative():
    w = np.array([-1.0, 0.1, 0.05, 0.05])
    sentence = importance_sentence(w)
    assert "da je jeftiniji (83%)" in sentence


# --- Poredjenje #1 vs #2 u pravim jedinicama -----------------------------

def test_comparison_uses_real_units_and_correct_amounts(catalog):
    df, X = catalog
    first, second = top_k(W_PHASE3, X, k=2)
    sentence = comparison_sentence(W_PHASE3, df, X, first, second)

    assert df["name"].iloc[first] in sentence
    assert df["name"].iloc[second] in sentence

    # Svaki navedeni iznos mora odgovarati stvarnoj razlici u katalogu.
    contributions = W_PHASE3 * (X[first] - X[second])
    helpful = [j for j in np.argsort(-contributions) if contributions[j] > 0][:2]
    assert helpful, "prvi telefon mora biti bolji po barem jednoj osobini"
    for j in helpful:
        feature = FEATURES[j]
        raw = abs(float(df[feature].iloc[first]) - float(df[feature].iloc[second]))
        unit = {"price_eur": "€", "battery_mah": "mAh", "screen_in": "″", "weight_g": "g"}[feature]
        assert f"{raw:.0f} {unit}" in sentence or f"{raw:.2f}{unit}" in sentence


def test_comparison_reports_a_tie():
    X = np.array([[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]])
    import pandas as pd
    df = pd.DataFrame({
        "name": ["Telefon A", "Telefon B"],
        "price_eur": [500, 500], "battery_mah": [5000, 5000],
        "screen_in": [6.5, 6.5], "weight_g": [180, 180],
    })
    assert "izjednačeni" in comparison_sentence(np.ones(4), df, X, 0, 1)


# --- w = 0: definisano ponasanje -----------------------------------------

def test_zero_weights_raise_everywhere(catalog):
    df, X = catalog
    zero = np.zeros(len(FEATURES))
    for call in (
        lambda: scores(zero, X),
        lambda: rank_phones(zero, X),
        lambda: top_k(zero, X),
        lambda: feature_importance(zero),
        lambda: importance_sentence(zero),
        lambda: comparison_sentence(zero, df, X, 0, 1),
    ):
        with pytest.raises(ValueError, match="Nema dovoljno podataka"):
            call()


def test_wrong_weight_shape_raises(catalog):
    _, X = catalog
    with pytest.raises(ValueError, match="oblik"):
        scores(np.array([1.0, 2.0]), X)
