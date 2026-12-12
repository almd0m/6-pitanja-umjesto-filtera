"""Testovi za fazu 2: sigmoid, gubitak, gradijent i fit."""

import numpy as np
import pytest

from src.catalog import FEATURES, load_normalized_catalog
from src.model import fit, gradient, loss, predict_proba, sigmoid

PRICE = FEATURES.index("price_eur")


def _sample_answers(seed=0, k=7):
    """Nekoliko nasumičnih, ali determinističkih odgovora."""
    rng = np.random.default_rng(seed)
    DX = rng.uniform(-1.0, 1.0, size=(k, len(FEATURES)))
    y = (rng.random(k) < 0.5).astype(float)
    return DX, y


# --- a) gradijent provjeren konačnim razlikama -----------------------------

def test_gradient_matches_finite_differences():
    DX, y = _sample_answers(seed=0)
    w = np.random.default_rng(1).uniform(-2.0, 2.0, size=len(FEATURES))
    lam = 0.7

    analytic = gradient(w, DX, y, lam)

    h = 1e-6
    numeric = np.empty_like(w)
    for i in range(w.size):
        step = np.zeros_like(w)
        step[i] = h
        numeric[i] = (loss(w + step, DX, y, lam) - loss(w - step, DX, y, lam)) / (2 * h)

    assert np.allclose(analytic, numeric, rtol=1e-6, atol=1e-8)


# --- b) simetrija: P(A) + P(B) = 1 ----------------------------------------

def test_probabilities_are_symmetric():
    w = np.array([1.5, -0.7, 0.3, 2.0])
    dx = np.array([0.4, -0.9, 0.1, 0.6])
    assert float(predict_proba(w, dx) + predict_proba(w, -dx)) == pytest.approx(1.0)

    # Isto mora važiti i za ekstremne logite, gdje naivni sigmoid prekorači.
    big = 1000.0 * w
    assert float(predict_proba(big, dx) + predict_proba(big, -dx)) == pytest.approx(1.0)
    assert np.all(np.isfinite(sigmoid(np.array([-1e4, 0.0, 1e4]))))


# --- c) bez odgovora -> w = 0, p = 0.5 ------------------------------------

def test_no_answers_gives_zero_weights():
    w = fit(np.zeros((0, len(FEATURES))), np.zeros(0))
    assert np.array_equal(w, np.zeros(len(FEATURES)))
    assert float(predict_proba(w, np.array([0.4, -0.9, 0.1, 0.6]))) == pytest.approx(0.5)


# --- d1) sinteticka preferencija: razlika samo u cijeni --------------------

def test_learns_price_preference_synthetic():
    # Korisnik svaki put bira A, a A je svaki put jeftiniji (Δcijena < 0).
    DX = np.array([
        [-0.3, 0.0, 0.0, 0.0],
        [-0.5, 0.0, 0.0, 0.0],
        [-0.8, 0.0, 0.0, 0.0],
    ])
    y = np.ones(3)
    w = fit(DX, y)

    assert w[PRICE] < 0
    # Osobine koje se ni u jednom odgovoru ne razlikuju moraju ostati tacno nula:
    # njihov gradijent je samo λ·w_i, a to je nula jedino u w_i = 0.
    assert np.allclose(np.delete(w, PRICE), 0.0, atol=1e-12)


# --- d2) ista preferencija, ali na pravom katalogu -------------------------

def test_learns_price_preference_on_catalog():
    df, X = load_normalized_catalog()
    price = df["price_eur"].to_numpy(dtype=float)
    rng = np.random.default_rng(7)

    rows, labels = [], []
    while len(rows) < 200:
        i, j = rng.integers(0, len(df), size=2)
        if i == j or price[i] == price[j]:
            continue  # preskacemo parove bez jasne razlike u cijeni
        rows.append(X[i] - X[j])
        labels.append(1.0 if price[i] < price[j] else 0.0)

    w = fit(np.array(rows), np.array(labels))

    assert w[PRICE] < 0
    assert int(np.argmax(np.abs(w))) == PRICE


# --- e) vece lambda -> manja norma w --------------------------------------

def test_larger_lambda_shrinks_weights():
    DX, y = _sample_answers(seed=3, k=12)
    norms = [np.linalg.norm(fit(DX, y, lam=lam)) for lam in (0.1, 1.0, 10.0)]
    assert norms[0] > norms[1] > norms[2]


# --- f) poznato rjesenje: jedan odgovor, Δx = (1,0,0,0), y = 1 ------------

def _known_w0(lam):
    """Rijesi λ·w0 = 1 − σ(w0) bisekcijom.

    Optimum za jedan odgovor sa Δx = (1,0,0,0) i y = 1 zadovoljava
        ∂J/∂w0 = (σ(w0) − 1) + λ·w0 = 0
    a f(u) = λ·u − 1 + σ(u) je rastuca, sa f(0) = −0.5 < 0
    i f(1/λ) = σ(1/λ) > 0, pa je korijen u (0, 1/λ).
    """
    f = lambda u: lam * u - 1.0 + float(sigmoid(u))
    lo, hi = 0.0, 1.0 / lam
    assert f(lo) < 0 < f(hi)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@pytest.mark.parametrize("lam", [0.1, 1.0, 10.0])
def test_matches_known_closed_form_solution(lam):
    DX = np.array([[1.0, 0.0, 0.0, 0.0]])
    y = np.array([1.0])

    w = fit(DX, y, lam=lam)

    assert w[PRICE] == pytest.approx(_known_w0(lam), abs=1e-6)
    assert np.allclose(np.delete(w, PRICE), 0.0, atol=1e-12)


# --- g) determinizam ------------------------------------------------------

def test_fit_is_deterministic():
    DX, y = _sample_answers(seed=5, k=9)
    assert np.array_equal(fit(DX, y), fit(DX, y))


# --- h) fit je stvarno konvergirao ---------------------------------------

def test_fit_converges():
    DX, y = _sample_answers(seed=6, k=9)
    tol = 1e-8
    w = fit(DX, y, tol=tol)
    assert np.linalg.norm(gradient(w, DX, y)) <= tol


# --- i) rjesenje je minimum, a ne samo tocka zaustavljanja ---------------

def test_solution_is_a_minimum():
    DX, y = _sample_answers(seed=8, k=9)
    w = fit(DX, y)
    best = loss(w, DX, y)

    rng = np.random.default_rng(9)
    for _ in range(20):
        delta = rng.normal(scale=1e-3, size=w.size)
        assert best <= loss(w + delta, DX, y) + 1e-12


# --- j) warm start samo ubrzava, ne mijenja rezultat ---------------------

def test_warm_start_reaches_same_optimum():
    DX, y = _sample_answers(seed=10, k=9)
    cold = fit(DX, y)
    warm = fit(DX, y, w0=np.array([5.0, -5.0, 5.0, -5.0]))
    assert np.allclose(cold, warm, atol=1e-6)


# --- k) nekonvergencija se prijavljuje, ne presucuje --------------------

def test_fit_raises_when_max_iter_reached():
    DX, y = _sample_answers(seed=11, k=9)
    with pytest.raises(RuntimeError, match="nije konvergirao"):
        fit(DX, y, max_iter=1)
