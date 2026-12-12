"""Faza 6: Streamlit aplikacija — 6 poređenja umjesto filtera.

Pokretanje:  streamlit run app.py

Ovdje nema logike: sve odluke (koji par pitati, kako učiti, kako rangirati,
kako formulisati objašnjenje) dolaze iz src/, da bi aplikacija i simulacija
iz faze 5 radile po istom algoritmu. Ovaj fajl samo drži stanje sesije i crta.

Strategija izbora pitanja je GLAVNA, `min |σ(w·Δx) − 0.5|` iz sažetka projekta.
Sekundarna (trag) se ovdje ne koristi: u T10 se pokazala osjetljivom kad
pretpostavka modela ne važi (korisnik sa budžetskom granicom), a pravi korisnik
sigurno ne odgovara tačno po našem modelu.

Raspored A/B na ekranu je nasumičan. Modelu redoslijed ne smeta — nema bias
člana, pa je gubitak invarijantan na zamjenu (Δx → −Δx, y → 1−y) — ali ljudi
imaju sklonost ka lijevom izboru, pa bi fiksni raspored unio sistematsku grešku
u same odgovore. Δx se bilježi uvijek u kanonskom smjeru (i < j iz kataloga),
a y prema tome koji je telefon stvarno izabran, bez obzira gdje je prikazan.
"""

import numpy as np
import streamlit as st

from src.catalog import FEATURES, FEATURE_LABELS, load_normalized_catalog
from src.model import fit
from src.recommend import (
    comparison_sentence,
    feature_importance,
    importance_sentence,
    phone_specs,
    top_k,
)
from src.selection import build_pairs, select_active

QUESTIONS = 6       # naš izbor iz naziva projekta
MAX_QUESTIONS = 12  # evaluacija iz faze 5 pokriva samo q ≤ 12

df, X = load_normalized_catalog()
pool = build_pairs(X)


# --- stanje sesije --------------------------------------------------------

def reset():
    """Nova sesija: nijedan odgovor, w = 0, novi tok za raspored A/B."""
    st.session_state.DX = []        # Δx u kanonskom smjeru (i < j)
    st.session_state.y = []         # 1 ako je izabran i, 0 ako je izabran j
    st.session_state.asked = np.zeros(len(pool.pairs), dtype=bool)
    st.session_state.w = np.zeros(len(FEATURES))
    st.session_state.limit = QUESTIONS
    st.session_state.rng = np.random.default_rng()
    st.session_state.pair = None     # (indeks para, da li je zamijenjen raspored)


def record_answer(k, chose_canonical_first):
    """Zabilježi odgovor i nauči model nad SVIM dosadašnjim odgovorima."""
    s = st.session_state
    s.DX.append(pool.DX[k])
    s.y.append(1.0 if chose_canonical_first else 0.0)
    s.asked[k] = True
    s.w = fit(np.array(s.DX), np.array(s.y))
    s.pair = None                    # sljedeće pitanje se bira iz novog w


def ask_more():
    st.session_state.limit = min(st.session_state.limit + QUESTIONS, MAX_QUESTIONS)


if "DX" not in st.session_state:
    reset()

state = st.session_state
answered = len(state.y)


# --- crtanje --------------------------------------------------------------

st.set_page_config(page_title="6 pitanja umjesto filtera", page_icon="📱")
st.title("6 pitanja umjesto filtera")


def draw_specs(index):
    for label, value in phone_specs(df, index):
        st.write(f"{label}: **{value}**")


if answered < state.limit:
    # --- pitanje ----------------------------------------------------------
    if state.pair is None:
        k = select_active(pool, state.w, state.asked)
        state.pair = (int(k), bool(state.rng.integers(2)))
    k, swapped = state.pair
    i, j = (int(v) for v in pool.pairs[k])
    left, right = (j, i) if swapped else (i, j)

    st.progress(answered / state.limit)
    st.markdown(f"**Pitanje {answered + 1} od {state.limit}.** "
                "Koji bi telefon radije uzeo?")

    col_left, col_right = st.columns(2)
    for column, index, key in ((col_left, left, "left"),
                               (col_right, right, "right")):
        with column:
            st.markdown(f"**{df['name'].iloc[index]}**")
            draw_specs(index)
            st.button("Biram ovaj", key=key, use_container_width=True,
                      on_click=record_answer, args=(k, index == i))

else:
    # --- rezultat ---------------------------------------------------------
    best = top_k(state.w, X, 3)

    st.header("Tvoja tri telefona")
    for column, index in zip(st.columns(3), best):
        with column:
            st.subheader(df["name"].iloc[index])
            draw_specs(index)

    st.markdown("### Šta pokazuju tvoji odgovori")
    st.write(importance_sentence(state.w))
    shares = feature_importance(state.w)
    for feature, share in zip(FEATURES, shares):
        st.write(f"{FEATURE_LABELS[feature]} — {share:.0%}")
        st.progress(float(share))

    st.write(comparison_sentence(state.w, df, X, int(best[0]), int(best[1])))

    col_more, col_reset = st.columns(2)
    with col_more:
        if state.limit < MAX_QUESTIONS:
            st.button("Odgovori na još pitanja", key="more",
                      use_container_width=True, on_click=ask_more)
    with col_reset:
        st.button("Kreni ispočetka", key="reset", use_container_width=True,
                  on_click=reset)

    st.caption(f"Preporuka je zasnovana na {answered} poređenja "
               f"i {len(FEATURES)} osobine telefona.")
