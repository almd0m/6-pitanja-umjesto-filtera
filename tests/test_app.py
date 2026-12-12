"""Smoke test za fazu 6: aplikacija se pokreće i posle 6 klikova daje Top 3."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.catalog import load_normalized_catalog

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_runs_and_shows_three_phones_after_six_answers():
    names = set(load_normalized_catalog()[0]["name"])

    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception

    # Prvo pitanje: dva telefona i dva dugmeta ("Biram ovaj").
    assert {b.key for b in at.button} == {"left", "right"}

    for q in range(6):
        assert not at.exception
        assert f"Pitanje {q + 1} od 6" in at.markdown[0].value
        at.button(key="left").click().run()

    assert not at.exception
    shown = [s.value for s in at.subheader]
    assert len(shown) == 3
    assert set(shown) <= names
    assert len(set(shown)) == 3          # tri razlicita telefona

    # Posle 6 odgovora postoje oba dugmeta, a napomena navodi broj poredenja.
    assert {"more", "reset"} <= {b.key for b in at.button}
    assert "6 poređenja" in at.caption[0].value


def test_more_questions_button_extends_to_twelve_and_then_disappears():
    at = AppTest.from_file(APP, default_timeout=60).run()
    for _ in range(6):
        at.button(key="left").click().run()

    at.button(key="more").click().run()
    assert not at.exception
    assert "Pitanje 7 od 12" in at.markdown[0].value

    for _ in range(6):
        at.button(key="left").click().run()
    assert not at.exception
    assert len(at.subheader) == 3
    # Granica je 12, pa dugmeta za jos pitanja vise nema.
    assert "more" not in {b.key for b in at.button}
    assert "12 poređenja" in at.caption[0].value


def test_reset_starts_a_new_session():
    at = AppTest.from_file(APP, default_timeout=60).run()
    for _ in range(6):
        at.button(key="left").click().run()
    assert len(at.subheader) == 3

    at.button(key="reset").click().run()
    assert not at.exception
    assert "Pitanje 1 od 6" in at.markdown[0].value
    assert at.subheader == []
