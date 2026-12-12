"""Online logistička regresija nad razlikama osobina, sa L2 regularizacijom.

Za par telefona (A, B) model gleda samo razliku osobina:

    Δx = x_A − x_B                          Δx ∈ [−1, 1]^4
    z  = w · Δx
    p  = σ(z) = P(korisnik bira A)

Gubitak je ZBIR binarnih unakrsnih entropija po odgovorima, plus L2 kazna:

    J(w) = − Σ_k [ y_k·ln p_k + (1 − y_k)·ln(1 − p_k) ] + (λ/2)·‖w‖²

Gradijent:

    ∇J(w) = Σ_k (p_k − y_k)·Δx_k + λ·w

Hesijan je H(w) = Σ_k p_k(1−p_k)·Δx_k·Δx_kᵀ + λ·I ⪰ λ·I ≻ 0 za λ > 0,
pa je J strogo konveksna i minimum je jedinstven.

ZBIR, A NE PROSJEK — zašto:
Prosjek je legitiman izbor; mi biramo zbir jer želimo da uticaj L2 kazne
slabi kako odgovori stižu. Kod zbira podatkovni član raste ∝ K, a kazna
ostaje fiksna, pa relativni uticaj kazne pada kao λ/K. Kod prosjeka su i
podatkovni član i kazna reda 1, pa njihov odnos ostaje konstantan u K i
kazna nikad ne slabi. (Za K = 1 su to ionako iste funkcije.)
Interpretacija: zbir + L2 je MAP procjena uz Gaussov prior w ~ N(0, λ⁻¹·I),
gdje prior nosi fiksnu količinu dokaza, a pravi dokazi se gomilaju.
Napomena: to je samo interpretacija — ne radimo bajesovsku inferenciju.

BEZ BIAS ČLANA: zamjena mjesta A i B daje Δx → −Δx i y → 1−y, što ostavlja
gubitak nepromijenjenim. Redoslijed prikazivanja ne može ništa naučiti.
"""

import numpy as np

# Podešeno u fazi 5 (T7): početna vrijednost je bila 1.0, a mreža λ × X na
# seed-u 1234 izabrala je 0.1; na nezavisnom seed-u 777 uparena razlika Top-3
# je bila +5.5 pp [+2.9, +8.1], pa je pravilo odluke naložilo prelazak.
# Cijena: manja λ znači sporiju konvergenciju, jer je linearna stopa (1 − λ/L).
LAMBDA = 0.1


def sigmoid(z):
    """Numerički stabilan sigmoid.

    Naivno 1/(1+e^(−z)) prekorači za jako negativno z (e^800 = inf).
    Zato po granama znaka, gdje se uvijek eksponencira nepozitivan broj:

        z ≥ 0:  σ(z) = 1 / (1 + e^(−z))
        z < 0:  σ(z) = e^z / (1 + e^z)

    Oba oblika su algebarski ista funkcija, ali e^(−|z|) ∈ (0, 1] nikad ne prekorači.
    """
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def loss(w, DX, y, lam=LAMBDA):
    """J(w) — zbir BCE + (λ/2)‖w‖².

    Gubitak se NE računa preko p, jer za |z| ≳ 40 p se zaokruži na 0 ili 1
    i ln p postane −inf, iako je pravi gubitak reda 1e-18. Umjesto toga,
    sa s = 2y − 1 ∈ {−1, +1} oba slučaja se spajaju u jedan izraz:

        BCE_k = ln(1 + e^(−s_k·z_k))

    a to je softplus, koji np.logaddexp(0, u) računa stabilno koristeći
    identitet ln(1 + e^u) = max(u, 0) + ln(1 + e^(−|u|)).
    """
    w = np.asarray(w, dtype=float)
    DX = np.asarray(DX, dtype=float)
    y = np.asarray(y, dtype=float)

    z = DX @ w
    s = 2.0 * y - 1.0
    return float(np.logaddexp(0.0, -s * z).sum() + 0.5 * lam * (w @ w))


def gradient(w, DX, y, lam=LAMBDA):
    """∇J(w) = Σ_k (p_k − y_k)·Δx_k + λ·w, kao vektor oblika (4,)."""
    w = np.asarray(w, dtype=float)
    DX = np.asarray(DX, dtype=float)
    y = np.asarray(y, dtype=float)

    p = sigmoid(DX @ w)
    return DX.T @ (p - y) + lam * w


def fit(DX, y, lam=LAMBDA, w0=None, tol=1e-8, max_iter=10_000):
    """Gradijentni spust nad SVIM dosadašnjim odgovorima, do ‖∇J‖ ≤ tol.

    Korak je izveden, ne pogođen. Pošto je p(1−p) ≤ 1/4 i najveća sopstvena
    vrijednost pozitivno semidefinitne matrice ne prelazi njen trag:

        L ≤ (1/4)·Σ_k ‖Δx_k‖² + λ        (Lipschitzova konstanta gradijenta)
        η = 1/L

    Lema o spustu tada daje J(w⁺) ≤ J(w) − (1/(2L))·‖∇J(w)‖², pa svaki korak
    strogo smanjuje J; uz λ-strogu konveksnost konvergencija je linearna,
    sa faktorom (1 − λ/L) po iteraciji.

    w0 omogućava warm start. Kako je minimum jedinstven, warm start samo
    ubrzava i ne mijenja rezultat. Nema nasumičnosti — rezultat je determinističan.
    """
    if lam <= 0:
        raise ValueError("λ mora biti > 0, inače J nije strogo konveksna.")

    DX = np.asarray(DX, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.zeros(DX.shape[1]) if w0 is None else np.asarray(w0, dtype=float).copy()

    L = 0.25 * float((DX * DX).sum()) + lam
    eta = 1.0 / L

    for _ in range(max_iter):
        g = gradient(w, DX, y, lam)
        if np.linalg.norm(g) <= tol:
            return w
        w = w - eta * g

    g_norm = float(np.linalg.norm(gradient(w, DX, y, lam)))
    if g_norm > tol:
        raise RuntimeError(
            f"Gradijentni spust nije konvergirao: posle {max_iter} iteracija "
            f"‖∇J‖ = {g_norm:.3e} > tol = {tol:.3e}."
        )
    return w


def predict_proba(w, dx):
    """P(korisnik bira A) = σ(w · Δx). Prihvata jedan Δx ili matricu (K, 4)."""
    return sigmoid(np.asarray(dx, dtype=float) @ np.asarray(w, dtype=float))
