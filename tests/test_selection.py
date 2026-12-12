"""Testovi za fazu 3: aktivni izbor para i nasumični baseline."""

import numpy as np
import pytest

from src.catalog import load_normalized_catalog
from src.model import fit, sigmoid
from src.selection import MIN_NORM_PCT, build_pairs, select_active, select_random

MODERATE_WEIGHTS = [
    np.array([-2.0, 0.8, 0.4, -1.0]),
    np.array([1.5, -1.5, 0.0, 0.5]),
    np.array([0.2, 0.2, -2.5, 0.9]),
]


@pytest.fixture(scope="module")
def catalog_features():
    _, X = load_normalized_catalog()
    return X


@pytest.fixture(scope="module")
def pool(catalog_features):
    return build_pairs(catalog_features)


def _empty_asked(pool):
    return np.zeros(len(pool.pairs), dtype=bool)


# --- a) poklapanje sa brute-force pretragom po |sigma - 0.5| ---------------

@pytest.mark.parametrize("w", MODERATE_WEIGHTS)
def test_active_matches_brute_force(pool, w):
    asked = _empty_asked(pool)

    # Nezavisna pretraga, kriterijum TOČNO kako piše u CLAUDE.md: |σ(w·Δx) − 0.5|,
    # uz isto pravilo izjednačenja (veća ‖Δx‖, pa najmanji indeks).
    best, best_key = None, None
    for k in np.flatnonzero(pool.allowed):
        key = (abs(float(sigmoid(pool.DX[k] @ w)) - 0.5), -float(pool.norms[k]), int(k))
        if best_key is None or key < best_key:
            best, best_key = int(k), key

    assert select_active(pool, w, asked) == best


# --- b) zasto logit: forma sa sigmoidom se zasicuje -----------------------

def test_logit_criterion_survives_saturation(pool):
    w_big = 1000.0 * np.array([1.0, -0.5, 0.3, -0.8])
    z = pool.DX[pool.allowed] @ w_big

    # Forma sa sigmoidom: |p − 0.5| se zaokruži na točno 0.5 za mnogo parova.
    p = sigmoid(z)
    ties = int(np.sum(np.abs(p - 0.5) == 0.5))
    assert ties > 1

    # Forma sa |z|: minimum je jedinstven, pa je argmin dobro definisan.
    abs_z = np.abs(z)
    assert int(np.sum(abs_z == abs_z.min())) == 1


# --- c) prvo pitanje: najveca ||dx|| medju dopustenim ---------------------

def test_first_question_is_most_different_allowed_pair(pool):
    k = select_active(pool, np.zeros(pool.DX.shape[1]), _empty_asked(pool))
    assert pool.allowed[k]
    assert pool.norms[k] == pool.norms[pool.allowed].max()


# --- d) 6 uzastopnih izbora: prag i bez ponavljanja -----------------------

def test_six_selections_respect_threshold_and_no_repeats(pool):
    asked = _empty_asked(pool)
    w = np.zeros(pool.DX.shape[1])
    rng = np.random.default_rng(0)
    chosen, rows, answers = [], [], []

    for _ in range(6):
        k = select_active(pool, w, asked)
        assert pool.allowed[k], "izabran par ispod praga"
        assert not asked[k], "par se ponovio"
        chosen.append(k)
        asked[k] = True

        rows.append(pool.DX[k])
        answers.append(float(rng.integers(0, 2)))
        w = fit(np.array(rows), np.array(answers))

    assert len(set(chosen)) == 6
    assert pool.norms[chosen].min() >= pool.threshold


# --- e) baseline: reproducibilan i zavisan od seed-a ----------------------

def _random_sequence(pool, seed, n=6):
    asked = _empty_asked(pool)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        k = select_random(pool, asked, rng)
        out.append(k)
        asked[k] = True
    return out


def test_random_baseline_is_reproducible_and_seed_dependent(pool):
    assert _random_sequence(pool, 42) == _random_sequence(pool, 42)
    assert _random_sequence(pool, 42) != _random_sequence(pool, 43)


# --- f) baseline nikad ne bira par ispod praga ----------------------------

def test_random_baseline_never_selects_below_threshold(pool):
    rng = np.random.default_rng(1)
    asked = _empty_asked(pool)
    for _ in range(500):
        k = select_random(pool, asked, rng)
        assert pool.allowed[k]
        assert pool.norms[k] >= pool.threshold


# --- g) sto kad su svi parovi potroseni ----------------------------------

def test_both_selectors_raise_when_exhausted(pool):
    asked = np.ones(len(pool.pairs), dtype=bool)
    with pytest.raises(RuntimeError, match="Nema više dopuštenih parova"):
        select_active(pool, np.zeros(pool.DX.shape[1]), asked)
    with pytest.raises(RuntimeError, match="Nema više dopuštenih parova"):
        select_random(pool, asked, np.random.default_rng(0))


# --- h) parovi su kanonski i jedinstveni ---------------------------------

def test_pairs_are_canonical_and_unique(pool, catalog_features):
    n = len(catalog_features)
    assert len(pool.pairs) == n * (n - 1) // 2
    assert np.all(pool.pairs[:, 0] < pool.pairs[:, 1])
    assert len({tuple(p) for p in pool.pairs}) == len(pool.pairs)


# --- i) prag je zaista percentil ----------------------------------------

def test_threshold_matches_percentile(pool):
    expected = float(np.percentile(pool.norms, MIN_NORM_PCT))
    assert pool.threshold == pytest.approx(expected)
    assert np.array_equal(pool.allowed, pool.norms >= pool.threshold)
    # Priblizno (100 - X)% parova prezivi, za bilo koje podeseno X.
    assert abs(pool.allowed.mean() - (100 - MIN_NORM_PCT) / 100) <= 0.05


# --- j) predracunate vrijednosti su tacne -------------------------------

def test_precomputed_dx_matches_catalog(pool, catalog_features):
    for k in (0, 1, len(pool.pairs) // 2, len(pool.pairs) - 1):
        i, j = pool.pairs[k]
        assert np.allclose(pool.DX[k], catalog_features[i] - catalog_features[j])
    assert np.allclose(pool.norms, np.linalg.norm(pool.DX, axis=1))


# --- select_trace: sekundarna strategija (faza 5) -------------------------

def test_trace_matches_brute_force(pool):
    from src.selection import select_trace

    for w in MODERATE_WEIGHTS:
        best, best_key = None, None
        for k in np.flatnonzero(pool.allowed):
            p = float(sigmoid(pool.DX[k] @ w))
            score = p * (1.0 - p) * float(pool.norms[k]) ** 2
            key = (-score, -float(pool.norms[k]), int(k))
            if best_key is None or key < best_key:
                best, best_key = int(k), key
        assert select_trace(pool, w, _empty_asked(pool)) == best


def test_trace_and_active_agree_on_first_question(pool):
    from src.selection import select_trace

    zero = np.zeros(pool.DX.shape[1])
    asked = _empty_asked(pool)
    # Za w = 0 je p = 0.5 svuda, pa trag postaje max ||dx||^2 — isti par.
    assert select_trace(pool, zero, asked) == select_active(pool, zero, asked)
    assert pool.norms[select_trace(pool, zero, asked)] == pool.norms[pool.allowed].max()


def test_trace_respects_threshold_and_raises_when_exhausted(pool):
    from src.selection import select_trace

    asked = _empty_asked(pool)
    w = MODERATE_WEIGHTS[0]
    for _ in range(6):
        k = select_trace(pool, w, asked)
        assert pool.allowed[k] and not asked[k]
        asked[k] = True

    with pytest.raises(RuntimeError, match="Nema više dopuštenih parova"):
        select_trace(pool, w, np.ones(len(pool.pairs), dtype=bool))
