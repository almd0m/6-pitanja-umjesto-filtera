"""Izbor sljedećeg para za poređenje: aktivni kriterijum i nasumični baseline.

GLAVNI KRITERIJUM (CLAUDE.md): među parovima koji nisu pitani i prolaze prag,
izaberi onaj koji minimizuje |σ(w · Δx) − 0.5|.

Računamo ga preko |z| = |w · Δx|, što je ISTA funkcija, jer

    σ(z) − 0.5 = ½·tanh(z/2)   ⟹   |σ(z) − 0.5| = ½·|tanh(z/2)|

a |tanh(z/2)| strogo raste po |z|, pa je rangiranje identično. Razlog za logit
nije kozmetika: za |z| > 40 je σ(z) u float aritmetici TOČNO 1.0, pa |σ(z) − 0.5|
daje točno 0.5 za desetine parova i argmin postaje proizvoljan. Sa |z| to nije moguće.

IZJEDNAČENJE: kad su |z| jednaki (npr. w = 0, kad su svi točno nula), pobjeđuje
par sa većim ‖Δx‖. Opravdanje je trag Hesijanovog člana iz faze 2,
trag(H_k) = p_k(1−p_k)·‖Δx_k‖²: pri istoj neizvjesnosti veća razlika osobina
dodaje više krivine gubitku, tj. više sužava skup w u skladu sa odgovorima.

PRAG: parovi sa malim ‖Δx‖ (skoro isti telefoni) se izbacuju, jer je kod njih
p ≈ 0.5 za svako w pa odgovor ne nosi informaciju. Vidi i dijagnostiku iz faze 5
u CLAUDE.md: kriterijum min|z| strukturno nagrađuje male ‖Δx‖ i prag to samo pomjera.

KANONSKI PAR: čuva se samo (i, j) sa i < j, pa su (A,B) i (B,A) isti par po
konstrukciji. Δx je uvijek x_i − x_j; y se postavlja prema stvarnom izboru korisnika.
"""

from itertools import combinations
from typing import NamedTuple

import numpy as np

from src.model import sigmoid

# Izbacuje se donjih MIN_NORM_PCT % parova po ‖Δx‖. Podešeno u fazi 5 (T7):
# početna vrijednost je bila 10, izabrano je 20 (prag τ = 0.4145, 476 od 595
# parova ostaje dopušteno).
MIN_NORM_PCT = 20


class PairPool(NamedTuple):
    """Svi parovi kataloga, izračunati jednom. Bez stanja i bez ponašanja."""

    pairs: np.ndarray      # (M, 2) indeksi (i, j), i < j
    DX: np.ndarray         # (M, 4) razlike x_i − x_j
    norms: np.ndarray      # (M,)   ‖Δx‖₂
    allowed: np.ndarray    # (M,)   bool, norms >= threshold
    threshold: float       # τ = percentil(norms, MIN_NORM_PCT)


def build_pairs(X, min_norm_pct=MIN_NORM_PCT):
    """Izgradi sve C(n,2) parove i izračunaj Δx, norme i prag — jednom."""
    X = np.asarray(X, dtype=float)
    pairs = np.array(list(combinations(range(len(X)), 2)), dtype=int).reshape(-1, 2)
    DX = X[pairs[:, 0]] - X[pairs[:, 1]]
    norms = np.linalg.norm(DX, axis=1)
    threshold = float(np.percentile(norms, min_norm_pct))
    return PairPool(pairs, DX, norms, norms >= threshold, threshold)


def _eligible_indices(pool, asked):
    """Indeksi parova koji prolaze prag i nisu pitani."""
    eligible = pool.allowed & ~np.asarray(asked, dtype=bool)
    if not eligible.any():
        raise RuntimeError(
            "Nema više dopuštenih parova: svi parovi iznad praga su već postavljeni."
        )
    return np.flatnonzero(eligible)


def select_active(pool, w, asked):
    """Par sa najmanjim |w · Δx|; pri izjednačenju onaj sa većim ‖Δx‖.

    Potpuno determinističan — ne prima rng. Jedan lexsort sa dva rastuća ključa:
    primarni |z|, sekundarni −‖Δx‖. Potpuno izjednačenje rješava najmanji indeks.
    """
    idx = _eligible_indices(pool, asked)
    z = np.abs(pool.DX[idx] @ np.asarray(w, dtype=float))
    order = np.lexsort((-pool.norms[idx], z))
    return int(idx[order[0]])


def select_random(pool, asked, rng):
    """Uniformno među ISTIM dopuštenim parovima kao aktivni izbor.

    Isti prag je jedino pošteno poređenje: eksperiment mjeri kako se pitanje
    bira, a ne koji su parovi dopušteni. rng se prosljeđuje kao np.random.Generator,
    nikad kao globalni seed, da rezultat ne zavisi od ostatka programa.
    """
    return int(rng.choice(_eligible_indices(pool, asked)))


def select_trace(pool, w, asked):
    """SEKUNDARNA strategija (faza 5): maksimizuj p(1−p)·‖Δx‖².

    To je trag Hesijanovog člana jednog odgovora iz faze 2,
    trag(H_k) = p_k(1−p_k)·‖Δx_k‖², tj. krivina koju to pitanje dodaje gubitku.
    Ujedinjuje neizvjesnost (p ≈ 0.5) i veličinu razlike u jedan izraz, umjesto
    kriterijum + razrješenje izjednačenja.

    NIJE optimalni dizajn i ne predstavlja se tako — D-optimalnost i bajesovske
    metode su u CLAUDE.md zabranjene. Ovo je samo izvod gubitka koji i tako
    minimizujemo, bez priora, posteriora i determinanti.

    Za w = 0 je p = 0.5 za svaki par, pa kriterijum postaje max ‖Δx‖² — isti
    prvi par kao select_active. To je očekivano, a ne greška.
    """
    idx = _eligible_indices(pool, asked)
    p = sigmoid(pool.DX[idx] @ np.asarray(w, dtype=float))
    score = p * (1.0 - p) * pool.norms[idx] ** 2
    order = np.lexsort((-pool.norms[idx], -score))
    return int(idx[order[0]])
