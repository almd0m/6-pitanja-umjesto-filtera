"""Testovi za fazu 1: ispravnost kataloga i normalizacije."""

import numpy as np
import pytest

from src.catalog import (
    FEATURES,
    FEATURE_LABELS,
    load_catalog,
    load_normalized_catalog,
    normalize_features,
)

# Fizički smislene granice — hvataju grešku u kucanju (npr. 50000 mAh ili 19 g).
PLAUSIBLE_RANGES = {
    "price_eur": (80, 2000),
    "battery_mah": (1500, 7000),
    "screen_in": (4.0, 8.0),
    "weight_g": (100, 300),
}


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


@pytest.fixture(scope="module")
def features(catalog):
    return normalize_features(catalog)


def test_catalog_loads_and_has_expected_columns(catalog):
    assert list(catalog.columns) == ["name"] + FEATURES
    # Svaka osobina mora imati naziv za prikaz u aplikaciji.
    assert set(FEATURE_LABELS) == set(FEATURES)


def test_catalog_size_is_in_range(catalog):
    assert 30 <= len(catalog) <= 50


def test_no_missing_and_no_duplicate_names(catalog):
    assert not catalog.isnull().to_numpy().any()
    assert catalog["name"].is_unique
    assert (catalog["name"].str.strip() != "").all()


def test_values_are_physically_plausible(catalog):
    for feature, (low, high) in PLAUSIBLE_RANGES.items():
        values = catalog[feature]
        assert values.min() >= low, f"{feature}: {values.min()} < {low}"
        assert values.max() <= high, f"{feature}: {values.max()} > {high}"


def test_normalized_matrix_shape_and_range(catalog, features):
    assert features.shape == (len(catalog), len(FEATURES))
    assert features.dtype == float
    assert features.min() >= 0.0
    assert features.max() <= 1.0


def test_each_feature_spans_full_unit_interval(features):
    # Dokaz da je min-max primijenjen PO KOLONI, a ne globalno nad cijelom matricom.
    assert np.allclose(features.min(axis=0), 0.0)
    assert np.allclose(features.max(axis=0), 1.0)


def test_normalization_preserves_ranking(catalog, features):
    # Min-max je monotona transformacija: redoslijed telefona po osobini se ne mijenja.
    for j, feature in enumerate(FEATURES):
        raw_order = np.argsort(catalog[feature].to_numpy(), kind="stable")
        norm_order = np.argsort(features[:, j], kind="stable")
        assert np.array_equal(raw_order, norm_order), feature


def test_known_value_matches_hand_computation(catalog, features):
    # Provjera same formule na jednom konkretnom telefonu, ne samo njenih svojstava.
    i = catalog.index[catalog["name"] == "Google Pixel 9a"][0]
    j = FEATURES.index("battery_mah")
    raw = catalog["battery_mah"].to_numpy(dtype=float)
    expected = (raw[i] - raw.min()) / (raw.max() - raw.min())
    assert features[i, j] == pytest.approx(expected)


def test_each_feature_has_enough_distinct_values(catalog):
    # Ako osobina ima malo različitih vrijednosti, mnogi parovi imaju Δx = 0
    # po toj osobini i model iz njih ne može ništa naučiti.
    for feature in FEATURES:
        distinct = catalog[feature].nunique()
        assert distinct >= 8, f"{feature}: samo {distinct} različitih vrijednosti"


def test_features_not_highly_correlated(catalog):
    # Ako su dvije osobine skoro savršeno korelisane, model ne može razdvojiti
    # njihove težine: svaki par telefona koji razlikuje jednu razlikuje i drugu.
    C = np.corrcoef(catalog[FEATURES].to_numpy(dtype=float), rowvar=False)
    for i in range(len(FEATURES)):
        for j in range(i + 1, len(FEATURES)):
            assert abs(C[i, j]) < 0.8, (
                f"{FEATURES[i]} vs {FEATURES[j]}: korelacija {C[i, j]:.3f}"
            )


def test_load_normalized_catalog_is_consistent():
    df, X = load_normalized_catalog()
    assert len(df) == len(X)
    assert np.array_equal(X, normalize_features(df))
