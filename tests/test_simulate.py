"""Testovi za fazu 5 (simulacija i evaluacija)."""

import numpy as np
import pytest

from src.catalog import load_normalized_catalog
from src.model import sigmoid
from src.recommend import rank_phones
from src.selection import build_pairs
from src import simulate as S


@pytest.fixture(scope="module")
def catalog():
    df, X = load_normalized_catalog()
    return df, X, df["price_eur"].to_numpy(dtype=float)


# --- simulirani korisnik -------------------------------------------------

def test_sample_directions_are_unit_vectors():
    rng = np.random.default_rng(0)
    U = S.sample_directions(500, rng)
    assert U.shape == (500, 4)
    assert np.allclose(np.linalg.norm(U, axis=1), 1.0)
    # uniformnost na sferi: srednja vrijednost svake komponente blizu nule
    assert np.all(np.abs(U.mean(axis=0)) < 0.1)


def test_sample_directions_price_negative_stays_on_sphere():
    rng = np.random.default_rng(1)
    U = S.sample_directions(500, rng, price_negative=True)
    assert np.all(U[:, 0] < 0.0)
    assert np.allclose(np.linalg.norm(U, axis=1), 1.0)


def test_budget_utilities_penalize_only_above_budget(catalog):
    _, X, prices = catalog
    rng = np.random.default_rng(2)
    W = S.sample_directions(5, rng) * S.CONSISTENT_SCALE
    budgets = np.array([300.0, 500.0, 700.0, 1000.0, 300.0])
    lin = S.linear_utilities(W, X)
    bud = S.budget_utilities(W, X, prices, budgets)
    above = prices[None, :] > budgets[:, None]
    assert np.allclose((lin - bud)[above], S.BUDGET_PENALTY)
    assert np.allclose((lin - bud)[~above], 0.0)


def test_huge_weights_answer_deterministically_correctly(catalog):
    """Za ‖w*‖ → ∞ je σ(w*·Δx) ∈ {0, 1}, pa korisnik uvijek bira telefon
    sa većom korisnošću, bez obzira na slučajne brojeve."""
    _, X, _ = catalog
    pool = build_pairs(X)
    rng = np.random.default_rng(3)
    W = S.sample_directions(5, rng) * 500.0
    U = S.linear_utilities(W, X)
    for u in range(5):
        for seed in (0, 1):
            noise = np.random.default_rng(seed).random(6)
            _, picked, rejected = S.run_user(
                pool, U[u], "active", noise, np.random.default_rng(0),
                lam=1.0, q_max=6)
            for q in range(6):
                i, j = (int(v) for v in pool.pairs[picked[q]])
                other = j if int(rejected[q]) == i else i
                assert U[u][int(rejected[q])] < U[u][other]


def test_run_user_never_repeats_a_pair_or_breaks_the_threshold(catalog):
    _, X, _ = catalog
    pool = build_pairs(X)
    rng = np.random.default_rng(4)
    U = S.linear_utilities(S.sample_directions(3, rng) * S.CONSISTENT_SCALE, X)
    for strategy in S.STRATEGIES:
        for u in range(3):
            noise = np.random.default_rng(u).random(10)
            _, picked, _ = S.run_user(pool, U[u], strategy, noise,
                                      np.random.default_rng(u), 1.0, 10)
            assert len(set(picked.tolist())) == 10
            assert np.all(pool.allowed[picked])


# --- metrike --------------------------------------------------------------

def test_true_ranking_matches_rank_phones_for_linear_user(catalog):
    """Trivijalni slučaj w = w*: Top-1 = 1 i kosinus = 1.

    Prava rang-lista se u simulaciji računa iz korisnosti
    (argsort(−u)), a naučena preko recommend.rank_phones. Za linearnog
    korisnika to moraju biti ISTE liste, inače metrike mjere nešto drugo.
    """
    _, X, _ = catalog
    rng = np.random.default_rng(5)
    W = S.sample_directions(200, rng) * S.CONSISTENT_SCALE
    U = S.linear_utilities(W, X)
    for u in range(200):
        by_utility = np.argsort(-U[u], kind="stable")
        by_model = rank_phones(W[u], X)
        assert np.array_equal(by_utility, by_model)
        cos = W[u] @ W[u] / (np.linalg.norm(W[u]) ** 2)
        assert cos == pytest.approx(1.0)


def test_first_question_is_identical_for_both_active_strategies(catalog):
    """Za w = 0 oba aktivna kriterijuma daju max ‖Δx‖ → isti par, pa su im
    i sve metrike na q = 1 identične. Napomena o tome ide u results.md."""
    _, X, prices = catalog
    _, _, _, _, res = S.run_population(X, prices, 25, 42, S.CONSISTENT_SCALE,
                                       1.0, 10, q_max=3, q_main=3)
    for key in ("top1", "top3", "cos", "feat"):
        assert np.array_equal(res["active"][key][:, 0], res["trace"][key][:, 0])


def test_same_seed_gives_identical_results(catalog):
    _, X, prices = catalog
    kw = dict(n_users=20, seed=42, scale=S.CONSISTENT_SCALE, lam=1.0,
              min_norm_pct=10, q_max=4, q_main=3)
    _, W1, _, _, a = S.run_population(X, prices, **kw)
    _, W2, _, _, b = S.run_population(X, prices, **kw)
    assert np.array_equal(W1, W2)
    for s in S.STRATEGIES:
        for key in a[s]:
            assert np.array_equal(a[s][key], b[s][key]), (s, key)


def test_different_seed_gives_different_results(catalog):
    _, X, prices = catalog
    kw = dict(n_users=20, scale=S.CONSISTENT_SCALE, lam=1.0,
              min_norm_pct=10, q_max=4, q_main=3)
    _, W1, _, _, a = S.run_population(X, prices, seed=42, **kw)
    _, W2, _, _, b = S.run_population(X, prices, seed=43, **kw)
    assert not np.array_equal(W1, W2)
    assert not np.array_equal(a["active"]["top3"], b["active"]["top3"])


# --- statistika -----------------------------------------------------------

def test_bootstrap_ci_on_constant_data_is_degenerate():
    rng = np.random.default_rng(6)
    m, lo, hi = S.bootstrap_ci(np.full(50, 0.3), rng, 500)
    assert m == pytest.approx(0.3)
    assert lo == pytest.approx(0.3)
    assert hi == pytest.approx(0.3)


def test_bootstrap_ci_agrees_with_wilson_on_a_proportion():
    rng = np.random.default_rng(7)
    v = np.zeros(1000)
    v[:400] = 1.0                      # p = 0.40, n = 1000
    m, lo, hi = S.bootstrap_ci(v, rng, 5000)
    wlo, whi = S.wilson_ci(0.4, 1000)
    assert m == pytest.approx(0.4)
    assert lo == pytest.approx(wlo, abs=0.01)
    assert hi == pytest.approx(whi, abs=0.01)


def test_wilson_ci_known_value():
    # Rucno: d=1.038416, c=0.5, h=0.0961684 → [0.40383, 0.59617]
    lo, hi = S.wilson_ci(0.5, 100)
    assert lo == pytest.approx(0.40383, abs=1e-4)
    assert hi == pytest.approx(0.59617, abs=1e-4)


def test_significant_flags_only_intervals_excluding_zero():
    assert S.significant(0.01, 0.05) == "da"
    assert S.significant(-0.05, -0.01) == "da"
    assert S.significant(-0.01, 0.05) == "**ne**"


# --- izlaz ----------------------------------------------------------------

def test_main_writes_results_and_plots(tmp_path):
    S.main(n_tune=10, n_validation=10, n_final=20, q_max=3, q_main=2,
           lambda_grid=(1.0,), x_grid=(10,), b_table=100, b_curve=50,
           out_dir=tmp_path)
    md = (tmp_path / "results.md").read_text(encoding="utf-8")
    for marker in ("## T1", "## T2", "## T4", "## T7",
                   str(S.TUNING_SEED), str(S.VALIDATION_SEED),
                   str(S.FINAL_SEED), "Napomena o q = 1"):
        assert marker in md, marker
    assert (tmp_path / "top3_vs_questions.png").stat().st_size > 1000
    assert (tmp_path / "cosine_vs_questions.png").stat().st_size > 1000
