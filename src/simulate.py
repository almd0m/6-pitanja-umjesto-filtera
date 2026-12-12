"""Faza 5: simulirani korisnici i evaluacija strategija izbora pitanja.

Pokretanje:  python -m src.simulate
Izlaz:       docs/results.md, docs/top3_vs_questions.png, docs/cosine_vs_questions.png

CILJ
----
Odgovoriti na glavnu tvrdnju projekta: da li aktivni izbor pitanja
(min |sigma(w·dx) − 0.5|) posle 6 pitanja daje bolju preporuku od nasumicnog
izbora pitanja, uz isti broj pitanja.

SIMULIRANI KORISNIK
-------------------
Korisnik ima skriveni vektor w* u R^4 i korisnost telefona u_i = w*·x_i.
Za par (i, j) odgovara po Bernulijevoj raspodjeli:

    P(bira i) = sigma(u_i - u_j) = sigma(w*·dx),   dx = x_i - x_j

Skala ||w*|| odreduje dosljednost: ||w*|| -> 0 daje cisto bacanje novcica, a
||w*|| -> beskonacno savrseno dosljednog korisnika. Smjer w*/||w*|| uzimamo
uniformno na jedinicnoj sferi (Gausov vektor podijeljen svojom normom), pa
nijedna osobina i nijedan predznak nisu povlasceni.

Izmjerene vrijednosti E[max(p, 1-p)] (prosjecna sigurnost odgovora) nad
dopustenim parovima kataloga, po ||w*||:

    1 -> 0.577   2 -> 0.644   3 -> 0.699   4 -> 0.742
    6 -> 0.803   8 -> 0.842  12 -> 0.889

Odatle: ||w*|| = 8 (84 % odgovora u skladu sa pravim preferencijama) za
dosljedne korisnike i ||w*|| = 3 (70 %) za bucne. Oboje je realno za covjeka
koji bira izmedu dva telefona; 100 % dosljednost ne bi bila.

Korisnost se nosi kao vektor duzine 35 (a ne kao w*), jer tako isti kod
pokriva i scenario otpornosti u kojem korisnost NIJE linearna (budzetska
granica, P4 nize).

UPARENI DIZAJN (common random numbers)
--------------------------------------
Sve tri strategije rade nad ISTIM skupom w*, sa ISTIM nizom slucajnih brojeva
za odgovore (u_noise[q]) i ISTIM tokom za nasumicni baseline. Razlika izmedu
strategija je tako razlika zbog strategije, a ne zbog razlicitog uzorka -
uparena razlika ima znatno manju varijansu od razlike dva nezavisna uzorka.
Tokovi se dobijaju preko np.random.SeedSequence.spawn, nikad globalnim seed-om.

OGRANICENJE KOJE SE MORA PRIJAVITI
----------------------------------
U P1-P3 simulirani korisnik odgovara po TACNO onom modelu koji mi
pretpostavljamo (logisticki, linearan po x). To je najblagonaklonija moguca
provjera i rezultati su gornja granica onoga sto se ocekuje od covjeka.
Zato je dodat P4: korisnik sa budzetskom granicom, kome je sve iznad B EUR
neprihvatljivo (korisnost - 10 za takve telefone). Tu je pretpostavka modela
pogresna i vidi se koliko metrike padaju.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")  # bez prozora, da radi i bez GUI-ja
import matplotlib.pyplot as plt

from src.catalog import FEATURES, load_normalized_catalog
from src.model import fit, sigmoid
from src.recommend import MIN_WEIGHT_NORM, feature_importance, rank_phones
from src.selection import build_pairs, select_active, select_random, select_trace

# --- seed-ovi i njihove uloge (zapisuju se u T7) --------------------------
TUNING_SEED = 1234      # izbor najbolje kombinacije lambda x X
VALIDATION_SEED = 777   # poredenje "najbolja vs pocetna" (nezavisno od izbora)
FINAL_SEED = 42         # finalna evaluacija, brojevi koji idu u rad

N_TUNE = 500
N_VALIDATION = 500
N_FINAL = 2000

Q_MAX = 12              # kriva do 12 pokazuje da li je 6 razuman izbor
Q_MAIN = 6              # nas izbor iz naziva projekta

LAMBDA_GRID = (0.1, 0.3, 1.0, 3.0, 10.0)
X_GRID = (0, 5, 10, 20)
INITIAL_LAMBDA = 1.0    # pocetne vrijednosti iz faza 2 i 3
INITIAL_X = 10

CONSISTENT_SCALE = 8.0
NOISY_SCALE = 3.0

BUDGET_PENALTY = 10.0   # kazna za telefon iznad budzeta (P4)
BUDGETS = (300.0, 500.0, 700.0, 1000.0)

B_TABLE = 10_000        # bootstrap uzoraka za brojeve u tabelama
B_CURVE = 2_000         # bootstrap uzoraka za 12 x 3 tocaka na krivama
BOOTSTRAP_SEED = 20250  # odvojen tok, da tabele ne zavise od simulacije

STRATEGIES = ("random", "active", "trace")
STRATEGY_LABELS = {
    "random": "nasumična",
    "active": "aktivna |p−0.5|",
    "trace": "aktivna trag",
}

DOCS = Path(__file__).resolve().parent.parent / "docs"

# Pravilo koje je tekst iz faze 4 koristio prije nego što je uklonjen iz
# recommend.py: "podjednako" se govorilo kad druga osobina po udjelu ima bar
# 80% udjela prve. Ovdje ostaje SAMO zato da tabela T5 — koja mjeri koliko je
# ta formulacija bila kalibrisana, i time obrazlaže zašto je uklonjena —
# ostane reproducibilna.
CLOSE_RATIO = 0.8


def says_close(w):
    """Da li bi stari tekst iz faze 4 rekao „podjednako“ za ovo w."""
    shares = -np.sort(-feature_importance(w))
    return bool(shares[1] >= CLOSE_RATIO * shares[0])


# =========================================================================
# simulirani korisnik
# =========================================================================

def sample_directions(n, rng, price_negative=False):
    """n jediničnih vektora u R^4, uniformno na sferi.

    Gausov vektor podijeljen svojom normom je uniforman na sferi, jer je
    standardna normalna raspodjela rotaciono invarijantna.

    price_negative=True: komponenta cijene se preslika u −|·|, pa dobijamo
    uniformnu raspodjelu na polusferi w*_price < 0. Norma ostaje 1.
    """
    U = rng.standard_normal((n, len(FEATURES)))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    if price_negative:
        U[:, 0] = -np.abs(U[:, 0])
    return U


def linear_utilities(W, X):
    """u_i = w*·x_i za svakog korisnika -> matrica (n, 35)."""
    return W @ X.T


def budget_utilities(W, X, prices, budgets):
    """Korisnost sa budžetskom granicom: u_i = w*·x_i − M·1[cijena_i > B].

    Ovo NIJE linearno po x (prekid na B), pa model iz faze 2 ne može
    savršeno da ga opiše. To je i poenta ovog scenarija.
    """
    return W @ X.T - BUDGET_PENALTY * (prices[None, :] > budgets[:, None])


# =========================================================================
# jedan korisnik, jedna strategija
# =========================================================================

def run_user(pool, utility, strategy, u_noise, rng_baseline, lam, q_max):
    """Odigraj q_max pitanja.

    Vrati (w posle svakog pitanja, izabrani parovi, odbijeni telefoni).
    Posle svakog odgovora model se uči nad SVIM dosadašnjim odgovorima
    (fit iz faze 2, do konvergencije), kako je dogovoreno u fazi 2.
    """
    n_features = pool.DX.shape[1]
    asked = np.zeros(len(pool.pairs), dtype=bool)
    w = np.zeros(n_features)

    DX = np.empty((q_max, n_features))
    y = np.empty(q_max)
    ws = np.empty((q_max, n_features))
    picked = np.empty(q_max, dtype=int)
    rejected = np.empty(q_max, dtype=int)

    for q in range(q_max):
        if strategy == "random":
            k = select_random(pool, asked, rng_baseline)
        elif strategy == "active":
            k = select_active(pool, w, asked)
        elif strategy == "trace":
            k = select_trace(pool, w, asked)
        else:
            raise ValueError(f"Nepoznata strategija: {strategy!r}")

        asked[k] = True
        i, j = (int(v) for v in pool.pairs[k])

        # p = sigma(u_i − u_j); za linearnog korisnika je to tačno sigma(w*·dx)
        p = float(sigmoid(utility[i] - utility[j]))
        y[q] = 1.0 if u_noise[q] < p else 0.0

        DX[q] = pool.DX[k]
        w = fit(DX[: q + 1], y[: q + 1], lam=lam)

        ws[q] = w
        picked[q] = k
        rejected[q] = j if y[q] == 1.0 else i

    return ws, picked, rejected


# =========================================================================
# cijela populacija
# =========================================================================

def run_population(X, prices, n_users, seed, scale, lam, min_norm_pct,
                   price_negative=False, budget=False, q_max=Q_MAX,
                   q_main=Q_MAIN, progress=None):
    """Pokreni sve tri strategije nad istim skupom korisnika.

    Vraća (pool, W, U, q1, rezultati), gdje je q1 prva kvartila ||dx|| nad
    DOPUŠTENIM parovima (referenca za dijagnostiku iz CLAUDE.md).
    """
    if q_main > q_max:
        raise ValueError(f'q_main ({q_main}) ne smije biti veci od q_max ({q_max}).')
    pool = build_pairs(X, min_norm_pct)
    q1 = float(np.percentile(pool.norms[pool.allowed], 25))

    ss_users, ss_noise, ss_base = np.random.SeedSequence(seed).spawn(3)
    rng_users = np.random.default_rng(ss_users)
    W = sample_directions(n_users, rng_users, price_negative) * scale
    if budget:
        bud = rng_users.choice(np.asarray(BUDGETS), size=n_users)
        U = budget_utilities(W, X, prices, bud)
    else:
        U = linear_utilities(W, X)

    noise_seeds = ss_noise.spawn(n_users)
    base_seeds = ss_base.spawn(n_users)

    per_q = ("top1", "top3", "cos", "feat")
    per_user = ("mean_norm", "share_low", "rej_top3", "rej_good", "says_close")
    res = {s: {k: np.zeros((n_users, q_max)) for k in per_q} for s in STRATEGIES}
    for s in STRATEGIES:
        res[s].update({k: np.zeros(n_users) for k in per_user})

    t0 = time.time()
    for u in range(n_users):
        u_noise = np.random.default_rng(noise_seeds[u]).random(q_max)
        true_rank = np.argsort(-U[u], kind="stable")
        best = int(true_rank[0])
        true_top3 = set(int(v) for v in true_rank[:3])
        feat_true = int(np.argmax(np.abs(W[u])))
        norm_true = float(np.linalg.norm(W[u]))

        for s in STRATEGIES:
            rng_base = np.random.default_rng(base_seeds[u])
            ws, picked, rejected = run_user(pool, U[u], s, u_noise,
                                            rng_base, lam, q_max)
            d = res[s]
            for q in range(q_max):
                w = ws[q]
                nw = float(np.linalg.norm(w))
                if nw <= MIN_WEIGHT_NORM:
                    continue  # nema informacije -> sve metrike 0
                r = rank_phones(w, X)
                d["top1"][u, q] = float(int(r[0]) == best)
                d["top3"][u, q] = float(best in r[:3])
                d["cos"][u, q] = float(w @ W[u] / (nw * norm_true))
                d["feat"][u, q] = float(int(np.argmax(np.abs(w))) == feat_true)

            pn = pool.norms[picked[:q_main]]
            d["mean_norm"][u] = float(pn.mean())
            d["share_low"][u] = float((pn < q1).mean())

            w_main = ws[q_main - 1]
            top3_main = set(int(v) for v in rank_phones(w_main, X)[:3])
            rej = set(int(v) for v in rejected[:q_main])
            overlap = rej & top3_main
            d["rej_top3"][u] = float(bool(overlap))
            d["rej_good"][u] = float(bool(overlap & true_top3))
            d["says_close"][u] = float(says_close(w_main))

        if progress and (u + 1) % 250 == 0:
            el = time.time() - t0
            print(f"  {progress}: {u + 1}/{n_users} korisnika "
                  f"({el:.0f} s, {el / (u + 1) * 1000:.1f} ms/kor.)",
                  file=sys.stderr, flush=True)

    return pool, W, U, q1, res


# =========================================================================
# statistika
# =========================================================================

def bootstrap_ci(values, rng, b, alpha=0.05):
    """95 % interval pouzdanosti bootstrap-om NAD KORISNICIMA.

    Korisnik je jedinica uzorkovanja: pri uparenom dizajnu se zajedno sa
    korisnikom uzima i njegov rezultat za sve strategije, pa je korelacija
    između strategija sačuvana. Zato se interval uparene razlike smije
    računati tako što se bootstrap-uje vektor razlika po korisniku.

    Ne pretpostavlja normalnost ni jednake varijanse, a procjene ovdje su
    i proporcije (Top-1/Top-3) i srednje vrijednosti (kosinus).
    """
    v = np.asarray(values, dtype=float)
    n = v.size
    means = np.empty(b)
    step = max(1, 2_000_000 // max(n, 1))
    done = 0
    while done < b:
        m = min(step, b - done)
        idx = rng.integers(0, n, size=(m, n))
        means[done:done + m] = v[idx].mean(axis=1)
        done += m
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(v.mean()), float(lo), float(hi)


def wilson_ci(p_hat, n, z=1.959963984540054):
    """Vilsonov interval za proporciju - kontrola bootstrap-a za Top-1/Top-3."""
    d = 1.0 + z * z / n
    c = (p_hat + z * z / (2 * n)) / d
    h = z * np.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


# =========================================================================
# formatiranje
# =========================================================================

def pct(x):
    return f"{100 * x:.1f}%"


def pct_ci(m, lo, hi):
    return f"{pct(m)} [{pct(lo)}, {pct(hi)}]"


def num_ci(m, lo, hi, nd=3):
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def signed_pct_ci(m, lo, hi):
    return f"{100 * m:+.1f} pp [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def significant(lo, hi):
    return "da" if lo > 0.0 or hi < 0.0 else "**ne**"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


# =========================================================================
# podešavanje lambda x X
# =========================================================================

def tune(X, prices, n_users, lambda_grid, x_grid, q_main):
    """Mreža lambda x X na TUNING_SEED-u.

    Kriterijum: Top-3 posle q_main pitanja, PROSJEČNO preko sve tri strategije.

    Zašto prosjek preko strategija, a ne Top-3 aktivne strategije: lambda i X
    su zajednički dio sistema. Da ih podešavamo po rezultatu aktivne
    strategije, podesili bismo ih u korist baš one strategije koju testiramo,
    pa glavno poređenje ne bi bilo pošteno.
    """
    rows = []
    for lam in lambda_grid:
        for x in x_grid:
            _, _, _, _, res = run_population(
                X, prices, n_users, TUNING_SEED, CONSISTENT_SCALE, lam, x,
                q_max=q_main, q_main=q_main)
            per = {s: float(res[s]["top3"][:, q_main - 1].mean())
                   for s in STRATEGIES}
            rows.append({"lam": lam, "x": x, "per": per,
                         "score": float(np.mean(list(per.values())))})
            print(f"  lambda={lam:<5} X={x:<3} prosjek Top-3 = "
                  f"{rows[-1]['score']:.4f}", file=sys.stderr, flush=True)
    return rows


def validate(X, prices, n_users, best, q_main, rng_boot, b):
    """Poređenje "najbolja vs početna" na nezavisnom VALIDATION_SEED-u.

    Zašto trećim seed-om: kombinacija izabrana na TUNING_SEED-u je izabrana
    kao maksimum nad 20 kandidata, pa je njen rezultat NA TOM SEED-U
    pristrasno visok (pristrasnost pobjednika). Interval uparene razlike
    računat na istom seed-u bio bi previše optimističan i pravilo bi prečesto
    prelazilo na novu kombinaciju.
    """
    vals = {}
    for tag, (lam, x) in (("best", (best["lam"], best["x"])),
                          ("initial", (INITIAL_LAMBDA, INITIAL_X))):
        _, _, _, _, res = run_population(
            X, prices, n_users, VALIDATION_SEED, CONSISTENT_SCALE, lam, x,
            q_max=q_main, q_main=q_main)
        vals[tag] = np.mean([res[s]["top3"][:, q_main - 1] for s in STRATEGIES],
                            axis=0)
    diff = vals["best"] - vals["initial"]
    return vals, bootstrap_ci(diff, rng_boot, b)


# =========================================================================
# grafici
# =========================================================================

COLORS = {"random": "#888888", "active": "#1f77b4", "trace": "#d62728"}


def curve_plot(path, qs, curves, ylabel, title, q_main, refs=()):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for s in STRATEGIES:
        m, lo, hi = curves[s]
        ax.plot(qs, m, marker="o", ms=4, color=COLORS[s],
                label=STRATEGY_LABELS[s])
        ax.fill_between(qs, lo, hi, color=COLORS[s], alpha=0.15, linewidth=0)
    for value, label, style in refs:
        ax.axhline(value, color="black", linewidth=0.9, linestyle=style)
        ax.annotate(label, xy=(qs[-1], value), xytext=(-4, 4),
                    textcoords="offset points", ha="right", fontsize=8)
    ax.axvline(q_main, color="black", linewidth=0.8, linestyle=":")
    ax.annotate(f"naših {q_main} pitanja", xy=(q_main, ax.get_ylim()[0]),
                xytext=(4, 6), textcoords="offset points", fontsize=8)
    ax.set_xlabel("broj pitanja q")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.set_xticks(list(qs))
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(fontsize=9)
    fig.tight_layout()
    # metadata bez datuma -> identični bajtovi pri ponovnom pokretanju
    fig.savefig(path, dpi=150, metadata={"Software": None, "Date": None})
    plt.close(fig)


# =========================================================================
# glavni tok
# =========================================================================

def main(n_tune=N_TUNE, n_validation=N_VALIDATION, n_final=N_FINAL,
         q_max=Q_MAX, q_main=Q_MAIN, lambda_grid=LAMBDA_GRID, x_grid=X_GRID,
         b_table=B_TABLE, b_curve=B_CURVE, out_dir=DOCS):
    t_start = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, X = load_normalized_catalog()
    prices = df["price_eur"].to_numpy(dtype=float)
    n_phones = len(df)
    rng_boot = np.random.default_rng(BOOTSTRAP_SEED)

    # --- 1. podešavanje -------------------------------------------------
    print(f"Podešavanje lambda x X (seed {TUNING_SEED})...",
          file=sys.stderr, flush=True)
    grid = tune(X, prices, n_tune, lambda_grid, x_grid, q_main)
    best = max(grid, key=lambda r: (r["score"], -r["lam"], -r["x"]))

    print(f"Validacija najbolje vs početne (seed {VALIDATION_SEED})...",
          file=sys.stderr, flush=True)
    val_vals, (val_m, val_lo, val_hi) = validate(
        X, prices, n_validation, best, q_main, rng_boot, b_table)
    switched = not (val_lo <= 0.0 <= val_hi)
    if switched:
        lam, min_pct = best["lam"], best["x"]
    else:
        lam, min_pct = INITIAL_LAMBDA, INITIAL_X

    # --- 2. fiksna referenca "tri najčešća pobjednika" ------------------
    # Određuje se na seed-u za podešavanje, pa mjeri na finalnom, da
    # referenca ne bi bila izabrana na istim podacima na kojima se mjeri.
    rng_ref = np.random.default_rng(np.random.SeedSequence(TUNING_SEED).spawn(4)[3])
    W_ref = sample_directions(4000, rng_ref) * CONSISTENT_SCALE
    winners = np.argmax(linear_utilities(W_ref, X), axis=1)
    counts = np.bincount(winners, minlength=n_phones)
    fixed_top3 = np.argsort(-counts, kind="stable")[:3]

    # --- 3. finalna evaluacija ------------------------------------------
    print(f"Finalna evaluacija (seed {FINAL_SEED}, lambda={lam}, X={min_pct})...",
          file=sys.stderr, flush=True)
    pops = {}
    specs = (
        ("P1", "dosljedni, uniformno na sferi (glavna)",
         dict(scale=CONSISTENT_SCALE)),
        ("P2", "bučni, uniformno na sferi", dict(scale=NOISY_SCALE)),
        ("P3", "dosljedni, cijena pretežno negativna",
         dict(scale=CONSISTENT_SCALE, price_negative=True)),
        ("P4", "budžetska granica (otpornost, model pogrešan)",
         dict(scale=CONSISTENT_SCALE, budget=True)),
    )
    for tag, label, kw in specs:
        pool, W, U, q1, res = run_population(
            X, prices, n_final, FINAL_SEED, lam=lam, min_norm_pct=min_pct,
            q_max=q_max, q_main=q_main, progress=tag, **kw)
        pops[tag] = dict(label=label, pool=pool, W=W, U=U, q1=q1, res=res)

    # fiksna referenca na finalnom seed-u (P1)
    true_best1 = np.argmax(pops["P1"]["U"], axis=1)
    fixed_hit = float(np.isin(true_best1, fixed_top3).mean())

    # =====================================================================
    # tabele
    # =====================================================================
    L = []
    A = L.append
    A("# Faza 5 — rezultati simulacije i evaluacije\n")
    A("Generisano komandom `python -m src.simulate`. Sve je determinističko: "
      "isti seed-ovi daju identične brojeve.\n")
    A(f"Katalog: **{n_phones}** telefona, {len(FEATURES)} osobine "
      f"(`{'`, `'.join(FEATURES)}`), normalizovane min-max na [0, 1].\n")
    A(f"Izabrani parametri: **λ = {lam}**, **X = {min_pct}%** "
      f"(prag τ = {pops['P1']['pool'].threshold:.4f}, "
      f"{int(pops['P1']['pool'].allowed.sum())} dopuštenih od "
      f"{len(pops['P1']['pool'].pairs)} parova). Vidi T7.\n")
    A("> **Napomena o q = 1.** Pri prvom pitanju je w = 0, pa je p = 0.5 za "
      "svaki par. Tada se oba aktivna kriterijuma svode na max ‖Δx‖: "
      "`min |σ(w·Δx) − 0.5|` kroz razrješenje izjednačenja, a "
      "`max p(1−p)·‖Δx‖²` jer je p(1−p) = 0.25 konstantno. Zato obje aktivne "
      "strategije na q = 1 biraju **isti par** i imaju identične metrike. "
      "To je posljedica definicija, a ne greška u kodu.\n")

    # ---- T1 ----
    A(f"## T1 — Glavni rezultat: P1, q = {q_main}\n")
    A(f"Populacija: {pops['P1']['label']}, n = {n_final} korisnika, "
      f"‖w*‖ = {CONSISTENT_SCALE}.\n")
    r1 = pops["P1"]["res"]
    rows = []
    t1 = {}
    for s in STRATEGIES:
        d = r1[s]
        cells = [STRATEGY_LABELS[s]]
        for key, fmt in (("top1", "p"), ("top3", "p"), ("cos", "n"),
                         ("feat", "p")):
            v = d[key][:, q_main - 1]
            m, lo, hi = bootstrap_ci(v, rng_boot, b_table)
            t1[(s, key)] = v
            cells.append(pct_ci(m, lo, hi) if fmt == "p" else num_ci(m, lo, hi))
        rows.append(cells)
    rows.append(["*slučajno pogađanje*", pct(1 / n_phones), pct(3 / n_phones),
                 "0.000", pct(1 / len(FEATURES))])
    rows.append(["*fiksna Top 3 (tri najčešća pobjednika)*", "—",
                 pct(fixed_hit), "—", "—"])
    A(table(["strategija", "Top-1", "Top-3", "kosinus(w, w*)",
             "pogodak najvažnije osobine"], rows))
    A("")
    A(f"Kontrola bootstrap-a Vilsonovim intervalom (Top-3, q = {q_main}): "
      + "; ".join(
        f"{STRATEGY_LABELS[s]} {pct(t1[(s, 'top3')].mean())} "
        f"[{pct(wilson_ci(t1[(s, 'top3')].mean(), n_final)[0])}, "
        f"{pct(wilson_ci(t1[(s, 'top3')].mean(), n_final)[1])}]"
        for s in STRATEGIES) + ".\n")

    A("### Uparena razlika: aktivna |p−0.5| − nasumična\n")
    rows = []
    main_claim = None
    for key, label, fmt in (("top1", "Top-1", "p"), ("top3", "Top-3", "p"),
                            ("cos", "kosinus", "n"),
                            ("feat", "najvažnija osobina", "p")):
        diff = t1[("active", key)] - t1[("random", key)]
        m, lo, hi = bootstrap_ci(diff, rng_boot, b_table)
        rows.append([label,
                     signed_pct_ci(m, lo, hi) if fmt == "p" else num_ci(m, lo, hi),
                     significant(lo, hi)])
        if key == "top3":
            main_claim = (m, lo, hi)
    A(table(["metrika", "razlika (95 % CI, bootstrap nad korisnicima)",
             "značajno"], rows))
    A("")
    A(f"**Glavni test projekta** (Top-3, q = {q_main}, aktivna |p−0.5| vs "
      f"nasumična): razlika {signed_pct_ci(*main_claim)}, "
      f"značajno: {significant(main_claim[1], main_claim[2])}.\n")

    # ---- T2 ----
    A("## T2 — Sekundarna strategija: trag Hesijanovog člana\n")
    A("Kriterijum `max p(1−p)·‖Δx‖²` je trag doprinosa jednog odgovora "
      "Hesijanu gubitka iz faze 2. **Nije** optimalni dizajn i ne "
      "predstavlja se tako.\n")
    rows = []
    for a, b_, name in (("trace", "random", "trag − nasumična"),
                        ("trace", "active", "trag − aktivna |p−0.5|")):
        cells = [name]
        for key, fmt in (("top1", "p"), ("top3", "p"), ("cos", "n"),
                         ("feat", "p")):
            diff = t1[(a, key)] - t1[(b_, key)]
            m, lo, hi = bootstrap_ci(diff, rng_boot, b_table)
            cells.append((signed_pct_ci(m, lo, hi) if fmt == "p"
                          else num_ci(m, lo, hi))
                         + (" ✓" if lo > 0 or hi < 0 else ""))
        rows.append(cells)
    A(table(["poređenje", "Top-1", "Top-3", "kosinus", "najvažnija osobina"],
            rows))
    A("\n✓ = interval ne sadrži 0.\n")

    # ---- T3 ----
    A(f"## T3 — Metrike u zavisnosti od broja pitanja (P1, q = 1…{q_max})\n")
    qs = list(range(1, q_max + 1))
    curves = {}
    for key in ("top3", "cos"):
        curves[key] = {}
        for s in STRATEGIES:
            m = np.empty(q_max)
            lo = np.empty(q_max)
            hi = np.empty(q_max)
            for q in range(q_max):
                m[q], lo[q], hi[q] = bootstrap_ci(r1[s][key][:, q], rng_boot,
                                                  b_curve)
            curves[key][s] = (m, lo, hi)
    rows = []
    for q in range(q_max):
        cells = [str(q + 1)]
        cells += [pct(curves["top3"][s][0][q]) for s in STRATEGIES]
        cells += [f"{curves['cos'][s][0][q]:.3f}" for s in STRATEGIES]
        rows.append(cells)
    A(table(["q"] + [f"Top-3 {STRATEGY_LABELS[s]}" for s in STRATEGIES]
            + [f"kosinus {STRATEGY_LABELS[s]}" for s in STRATEGIES], rows))
    A("\nIntervali pouzdanosti su na graficima `top3_vs_questions.png` i "
      f"`cosine_vs_questions.png` (bootstrap, B = {b_curve}).\n")

    # ---- T4 ----
    A(f"## T4 — Dijagnostika kvaliteta izabranih pitanja (P1, prvih {q_main})\n")
    A("Kriterijum `min |w·Δx|` strukturno nagrađuje parove sa malim ‖Δx‖, "
      "jer je |z| ≤ ‖w‖·‖Δx‖ malo za **svako** w. Prag τ taj problem samo "
      "pomjera. Zato se mjeri prosječna ‖Δx‖ izabranih parova i udio u "
      "donjoj četvrtini raspodjele dopuštenih parova.\n")
    pool1, q1_1 = pops["P1"]["pool"], pops["P1"]["q1"]
    rows = []
    share = {}
    for s in STRATEGIES:
        m, lo, hi = bootstrap_ci(r1[s]["mean_norm"], rng_boot, b_table)
        sm, slo, shi = bootstrap_ci(r1[s]["share_low"], rng_boot, b_table)
        share[s] = (sm, slo, shi)
        rows.append([STRATEGY_LABELS[s], num_ci(m, lo, hi),
                     pct_ci(sm, slo, shi)])
    rows.append(["*svi dopušteni parovi*",
                 f"{pool1.norms[pool1.allowed].mean():.3f}", "25.0%"])
    A(table(["strategija", "prosječna ‖Δx‖ izabranih parova",
             "udio u donjoj četvrtini"], rows))
    A(f"\nPrva kvartila ‖Δx‖ dopuštenih parova: q₁ = {q1_1:.4f}; "
      f"prag τ = {pool1.threshold:.4f}.\n")
    dm, dlo, dhi = bootstrap_ci(
        r1["active"]["mean_norm"] - r1["random"]["mean_norm"], rng_boot, b_table)
    A(f"Uparena razlika prosječne ‖Δx‖ (aktivna − nasumična): "
      f"{num_ci(dm, dlo, dhi)}. "
      + ("Aktivna strategija bira **slabija** pitanja (manja ‖Δx‖) od "
         "nasumične — to se prijavljuje bez obzira na ishod Top-1/Top-3."
         if dhi < 0 else
         "Aktivna strategija ne bira sistematski slabija pitanja od "
         "nasumične; bira parove sa **većom** ‖Δx‖."
         if dlo > 0 else
         "Razlika nije značajna.") + "\n")
    # Prosjek nije dovoljna dijagnostika: zato se gleda i donja četvrtina.
    asm, aslo, ashi = share["active"]
    A(f"Udio u donjoj četvrtini za aktivnu |p−0.5|: {pct_ci(asm, aslo, ashi)}, "
      "prema 25 % koliko po definiciji ima nasumična (bira uniformno među "
      "dopuštenim parovima, pa je izmjerenih 25.0 % i kontrola ispravnosti "
      "mjerenja). "
      + ("Interval **ne sadrži 25 %** → strukturna pristrasnost kriterijuma "
         "ka parovima sa malim ‖Δx‖ **postoji i mjerljiva je**, iako nije "
         "dovoljno jaka da snizi prosječnu ‖Δx‖. Prosjek je maskira: prvo "
         "pitanje je po definiciji par sa najvećom ‖Δx‖, a i kasnije se biraju "
         "neki parovi sa velikom normom, pa se pomjeranje u donjem dijelu "
         "raspodjele u prosjeku poništi. **Udio u donjoj četvrtini je zato "
         "bolja dijagnostika od prosjeka**, i upravo zbog toga su u CLAUDE.md "
         "zahtijevane obje mjere."
         if not (aslo <= 0.25 <= ashi) else
         "Interval sadrži 25 % → pristrasnost se ne vidi ni u ovoj mjeri.")
      + "\n")
    A(f"Sekundarna strategija (trag) ima prosječnu ‖Δx‖ "
      f"{r1['trace']['mean_norm'].mean():.3f} i "
      f"{pct(r1['trace']['share_low'].mean())} u donjoj četvrtini — parove sa "
      "malim ‖Δx‖ **ne bira uopšte**, jer joj je ‖Δx‖² eksplicitno u "
      "kriterijumu. To je najdirektnije objašnjenje zašto u T1 i T2 nadmašuje "
      "glavnu strategiju na Top-1 i Top-3.\n")

    # ---- T5 ----
    A(f"## T5 — Kalibracija teksta „podjednako“ (P1, q = {q_main})\n")
    A(f"Faza 4 je govorila „podjednako“ kad druga osobina po važnosti ima najmanje "
      f"{CLOSE_RATIO:.0%} udjela prve. Pitanje: da li to govori baš onim "
      "korisnicima kojima su dvije osobine stvarno blizu?\n")
    W1 = pops["P1"]["W"]
    shares_true = np.abs(W1) / np.abs(W1).sum(axis=1, keepdims=True)
    srt = -np.sort(-shares_true, axis=1)
    truly_close = srt[:, 1] >= CLOSE_RATIO * srt[:, 0]
    rows = []
    for s in STRATEGIES:
        sc = r1[s]["says_close"].astype(bool)
        rows.append([STRATEGY_LABELS[s],
                     pct(sc[truly_close].mean()),
                     pct(sc[~truly_close].mean()),
                     pct(sc.mean())])
    A(table(["strategija", "kaže „podjednako“ kad JESU blizu",
             "kaže „podjednako“ kad NISU blizu", "ukupno"], rows))
    A(f"\nStvarno blizu je {pct(truly_close.mean())} korisnika "
      f"({int(truly_close.sum())} od {n_final}).\n")
    A("Ovaj rezultat je razlog zašto je formulacija „podjednako/presudno“ "
      "uklonjena iz aplikacije (faza 6).\n")

    # ---- T6 ----
    A(f"## T6 — Odbijeni telefon u Top 3 (P1, q = {q_main})\n")
    A("Korisnik je u nekom pitanju eksplicitno izabrao drugi telefon. "
      "Koliko često se odbijeni telefon ipak nađe u preporuci? Dio toga je "
      "legitiman (odbijen zbog šuma, a stvarno je dobar), pa se mjeri i to.\n")
    rows = []
    for s in STRATEGIES:
        a_, alo, ahi = bootstrap_ci(r1[s]["rej_top3"], rng_boot, b_table)
        g_, glo, ghi = bootstrap_ci(r1[s]["rej_good"], rng_boot, b_table)
        rows.append([STRATEGY_LABELS[s], pct_ci(a_, alo, ahi),
                     pct_ci(g_, glo, ghi)])
    A(table(["strategija", "bilo koji odbijeni u Top 3",
             "odbijeni u Top 3, a stvarno u pravom Top 3"], rows))
    A("")

    # ---- T7 ----
    A("## T7 — Podešavanje λ i X, i uloge seed-ova\n")
    A(table(["seed", "uloga", "n korisnika"],
            [[str(TUNING_SEED), "izbor najbolje kombinacije λ × X "
              "(maksimum nad mrežom)", str(n_tune)],
             [str(VALIDATION_SEED), "poređenje „najbolja vs početna“ i interval "
              "uparene razlike — nezavisno od izbora", str(n_validation)],
             [str(FINAL_SEED), "finalna evaluacija; brojevi iz T1–T6 i T8–T10",
              str(n_final)]]))
    A(f"\nZašto tri seed-a: kombinacija izabrana kao maksimum nad "
      f"{len(lambda_grid) * len(x_grid)} kandidata ima na tom istom seed-u "
      "pristrasno visok rezultat (pristrasnost pobjednika). Interval uparene "
      "razlike računat tamo bio bi previše optimističan, pa bi pravilo "
      "prečesto prelazilo na novu kombinaciju.\n")
    A(f"### Mreža (seed {TUNING_SEED}, n = {n_tune}, kriterijum: Top-3 na "
      f"q = {q_main}, prosjek preko tri strategije)\n")
    rows = []
    for r in grid:
        mark = " ←" if (r["lam"], r["x"]) == (best["lam"], best["x"]) else ""
        init = " (početna)" if (r["lam"], r["x"]) == (INITIAL_LAMBDA, INITIAL_X) else ""
        rows.append([f"{r['lam']}{init}", f"{r['x']}%"]
                    + [pct(r["per"][s]) for s in STRATEGIES]
                    + [f"**{pct(r['score'])}**{mark}"])
    A(table(["λ", "X"] + [STRATEGY_LABELS[s] for s in STRATEGIES] + ["prosjek"],
            rows))
    A("")
    A(f"Najbolja na mreži: λ = {best['lam']}, X = {best['x']}% "
      f"(prosjek {pct(best['score'])}). "
      f"Početna: λ = {INITIAL_LAMBDA}, X = {INITIAL_X}%.\n")
    A(f"### Validacija (seed {VALIDATION_SEED}, n = {n_validation})\n")
    A(f"- najbolja: {pct(val_vals['best'].mean())}\n"
      f"- početna: {pct(val_vals['initial'].mean())}\n"
      f"- uparena razlika (najbolja − početna): "
      f"{signed_pct_ci(val_m, val_lo, val_hi)}\n")
    A("**Pravilo odluke:** ako interval sadrži 0, ostaje početna, "
      "jednostavnija vrijednost. "
      + (f"Interval ne sadrži 0 → prelazi se na λ = {lam}, X = {min_pct}%."
         if switched else
         f"Interval sadrži 0 → **ostaje početna** λ = {lam}, X = {min_pct}%.")
      + "\n")
    # Mreža se NE proširuje posle gledanja rezultata: pravilo je zapisano
    # unaprijed, pa bi proširenje bilo naknadno štelovanje.
    by = {(r["lam"], r["x"]): r["per"] for r in grid}
    lam_edge, x_lo, x_hi = min(lambda_grid), min(x_grid), max(x_grid)
    best_active = max(grid, key=lambda r: (r["per"]["active"], -r["lam"], -r["x"]))
    A("**Zašto mreža nije proširena.** Pravilo izbora je zapisano prije "
      "rezultata i primijenjeno je; proširivanje posle gledanja rezultata bilo "
      "bi naknadno štelovanje. Uz to, ivicu po X uglavnom pokreće nasumična "
      f"strategija: za λ = {lam_edge} njen Top-3 raste sa "
      f"{pct(by[(lam_edge, x_lo)]['random'])} na "
      f"{pct(by[(lam_edge, x_hi)]['random'])} kako X ide od {x_lo}% do "
      f"{x_hi}%, dok trag uopšte ne zavisi od X. Veći X bi pustio prag da radi "
      "posao kriterijuma izbora, pa bi poređenje strategija mjerilo prag, a ne "
      "metodu. Glavna strategija sama ima optimum unutar mreže po λ: "
      f"λ = {best_active['lam']}, X = {best_active['x']}% daje "
      f"{pct(best_active['per']['active'])}.\n")

    # ---- T8, T9, T10 ----
    for tag, head in (("P2", f"## T8 — Bučni korisnici (‖w*‖ = {NOISY_SCALE})"),
                      ("P3", "## T9 — Cijena pretežno negativna"),
                      ("P4", "## T10 — Otpornost: korisnik sa budžetskom granicom")):
        A(head + "\n")
        A(f"Populacija: {pops[tag]['label']}, n = {n_final}.\n")
        if tag == "P4":
            A(f"Korisnost: u_i = w*·x_i − {BUDGET_PENALTY:.0f}·1[cijena_i > B], "
              f"B ∈ {{{', '.join(f'{b:.0f} €' for b in BUDGETS)}}} uniformno. "
              "Ovdje je **pretpostavka modela pogrešna** — korisnost nije "
              "linearna po x. Pad metrika je očekivan i to je poenta ovog "
              "scenarija.\n")
        rr = pops[tag]["res"]
        rows = []
        for s in STRATEGIES:
            cells = [STRATEGY_LABELS[s]]
            for key, fmt in (("top1", "p"), ("top3", "p"), ("cos", "n"),
                             ("feat", "p")):
                m, lo, hi = bootstrap_ci(rr[s][key][:, q_main - 1], rng_boot,
                                         b_table)
                cells.append(pct_ci(m, lo, hi) if fmt == "p"
                             else num_ci(m, lo, hi))
            m, lo, hi = bootstrap_ci(rr[s]["mean_norm"], rng_boot, b_table)
            cells.append(f"{m:.3f}")
            rows.append(cells)
        A(table(["strategija", "Top-1", "Top-3", "kosinus",
                 "najvažnija osobina", "pros. ‖Δx‖"], rows))
        diff = (rr["active"]["top3"][:, q_main - 1]
                - rr["random"]["top3"][:, q_main - 1])
        m, lo, hi = bootstrap_ci(diff, rng_boot, b_table)
        A(f"\nUparena razlika Top-3 (aktivna − nasumična): "
          f"{signed_pct_ci(m, lo, hi)}, značajno: {significant(lo, hi)}.\n")
        if tag == "P3":
            A("Napomena: kod ove populacije tri najčešća pobjednika pokrivaju "
              "znatno veći dio korisnika nego kod uniformne raspodjele, jer je "
              "smjer w* ograničen na polusferu. Zato se P3 ne poredi sa P1 "
              "direktno, nego samo strategije unutar P3.\n")
        if tag == "P4":
            A("Kosinus se i dalje računa prema linearnom dijelu w*, jer prava "
              "korisnost nema linearni ekvivalent — tu metriku za P4 treba "
              "čitati sa rezervom.\n")

    # ---- ograničenja ----
    A("## Ograničenja\n")
    A("1. **Korisnik odgovara po istom modelu koji pretpostavljamo** (P1–P3): "
      "logistički, linearan po normalizovanim osobinama. To je "
      "najblagonaklonija provjera i rezultati su gornja granica za čovjeka. "
      "P4 (T10) pokazuje šta se dešava kad pretpostavka padne.\n")
    A("2. **Katalog je fiksan** (35 telefona, 595 parova). Rezultati zavise od "
      "njegove strukture, prije svega od toga koliko telefona uopšte može biti "
      "„pravi najbolji“ za neko w*.\n")
    A("3. **Četiri osobine.** Više osobina znači veći prostor i više pitanja "
      "za istu tačnost.\n")
    A(f"4. **Bootstrap je Monte Karlo približenje**: B = {b_table} za tabele, "
      f"B = {b_curve} za točke na krivama. Granice intervala imaju i sopstvenu "
      "simulacionu grešku reda nekoliko desetinki procentnog poena.\n")
    A("5. **Metrike Top-1/Top-3 su stroge**: traže baš onaj telefon koji je "
      "maksimum po w*. Korisniku koji dobije drugi po redu preporuka nije "
      "beskorisna, ali se tu računa kao promašaj.\n")
    A("6. **Optimum prosjeka je na ivici mreže** (λ = 0.1, X = 20%). Moguće je "
      "da postoje bolje vrijednosti izvan nje, ali ih nismo tražili, da bismo "
      "poštovali unaprijed zapisano pravilo izbora (vidi T7).\n")

    (out_dir / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # --- grafici ---------------------------------------------------------
    curve_plot(out_dir / "top3_vs_questions.png", qs, curves["top3"],
               "Top-3 pogodak",
               f"Top-3 pogodak u zavisnosti od broja pitanja (P1, n = {n_final})",
               q_main,
               refs=((3 / n_phones, "slučajno (3/35)", "--"),
                     (fixed_hit, "fiksna Top 3", "-.")))
    curve_plot(out_dir / "cosine_vs_questions.png", qs, curves["cos"],
               "kosinus(w, w*)",
               f"Kosinusna sličnost u zavisnosti od broja pitanja "
               f"(P1, n = {n_final})",
               q_main,
               refs=((0.0, "bez informacije", "--"),))

    print(f"Gotovo za {time.time() - t_start:.0f} s. Zapisano u {out_dir}",
          file=sys.stderr, flush=True)
    return {"lam": lam, "min_norm_pct": min_pct, "main_claim": main_claim,
            "switched": switched}


if __name__ == "__main__":
    main()
