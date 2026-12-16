"""End-to-end Smoke-Test über Streamlits AppTest: Standard, jeder Button, jeder Regler an Minimum und Maximum, jeder Modus, jede Tabellenauswahl, teuerster Randfall."""

import os
import time

import pytest
from streamlit.testing.v1 import AppTest

import bvz_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "600"))


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_die_seite_zeigt_alle_abschnitte():
    at = _fresh_app()
    assert any(m.value.startswith("## 1️⃣ Ein Lauf: Delayed-UCB1") for m in at.markdown)
    koepfe = [s.value for s in at.subheader]
    for titel in ("🔬 Experiment: Wie hoch ist der Zuschlag? (30 Läufe)", "🔬 Langer Horizont: Wächst der Zuschlag mit der Armzahl?", "🔬 Wächst der Zuschlag mit dem Horizont?",
                  "🔬 Wie nah kommt der Zuschlag an D · Σ Δ?", "🔬 Anlauf: die Antworten brauchen ein Fünftel des Horizonts", "🔬 Stapel, zufällige Verzögerung und Lücke", "🚧 Wo die Annahmen enden"):
        assert titel in koepfe
    assert len(at.metric) == 4
    assert len(at.success) + len(at.info) + len(at.warning) >= 8


def test_jeder_button_laeuft_durch():
    labels = [b.label for b in _fresh_app().button]
    assert labels
    for index, label in enumerate(labels):
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


@pytest.mark.parametrize("key", ["d_slider", "k_slider", "luecke_slider", "t_slider"])
@pytest.mark.parametrize("kante", ["min", "max"])
def test_schieberegler_an_den_grenzen(key, kante):
    at = _fresh_app()
    s = at.sidebar.slider(key=key)
    s.set_value(int(s.min if kante == "min" else s.max)).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("kante", ["min", "max"])
def test_stapelgroesse_an_den_grenzen(kante):
    at = _fresh_app()
    at.sidebar.radio(key="modus_radio").set_value(C.MODI.index("batch")).run(timeout=TIMEOUT)
    s = at.sidebar.slider(key="b_slider")
    s.set_value(int(s.min if kante == "min" else s.max)).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("modus", range(len(C.MODI)))
def test_jeder_modus_ohne_und_mit_verzoegerung(modus):
    at = _fresh_app()
    at.sidebar.radio(key="modus_radio").set_value(modus).run(timeout=TIMEOUT)
    assert not at.exception
    key = "b_slider" if C.MODI[modus] == "batch" else "d_slider"
    at.sidebar.slider(key=key).set_value(1 if key == "b_slider" else 0).run(timeout=TIMEOUT)
    assert not at.exception
    assert any("Ohne Verzögerung" in m.value for m in at.info)


@pytest.mark.parametrize("index", range(len(C.VERFAHREN)))
def test_jedes_verfahren_im_einzellauf(index):
    at = _fresh_app()
    at.sidebar.selectbox(key="verfahren_select").set_value(index).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert any(m.value.startswith(f"## 1️⃣ Ein Lauf: {C.KURZ[C.VERFAHREN[index]]}") for m in at.markdown)


@pytest.mark.parametrize("key,werte", [("tab_verfahren", list(C.VERFAHREN)), ("tab_d", list(C.TAB_D_K)), ("tab_t", list(C.TAB_CPS))])
def test_jede_tabellenauswahl_radio(key, werte):
    at = _fresh_app()
    for w in werte:
        at.radio(key=key).set_value(w).run(timeout=TIMEOUT)
        assert not at.exception, (key, w)


def test_jede_tabellenauswahl_selectbox():
    at = _fresh_app()
    for b in [b for b in C.TAB_B if b > 2]:
        at.selectbox(key="tab_b").set_value(b).run(timeout=TIMEOUT)
        assert not at.exception, b
    for md in C.TAB_GEOM:
        at.selectbox(key="tab_md").set_value(md).run(timeout=TIMEOUT)
        assert not at.exception, md


def test_neue_welten_setzt_nur_den_seed():
    at = _fresh_app()
    vorher = at.sidebar.number_input(key="seed_input").value
    next(b for b in at.sidebar.button if b.label == "🎲 Neue Welten").click().run(timeout=TIMEOUT)
    assert not at.exception
    assert at.sidebar.slider(key="k_slider").value == C.DEFAULT_K
    assert 0 <= at.sidebar.number_input(key="seed_input").value <= C.SEED_MAX and vorher == C.DEFAULT_SEED


@pytest.mark.parametrize("modus", range(len(C.MODI)))
def test_teuerster_fall_unter_zwei_minuten(modus):
    """Alle Regler am Maximum: K = 20, T = 3000, D bzw. B maximal, Lücke maximal."""
    at = _fresh_app()
    at.sidebar.radio(key="modus_radio").set_value(modus)
    at.run(timeout=TIMEOUT)
    key = "b_slider" if C.MODI[modus] == "batch" else "d_slider"
    at.sidebar.slider(key=key).set_value(at.sidebar.slider(key=key).max)
    at.sidebar.slider(key="k_slider").set_value(C.K_MAX)
    at.sidebar.slider(key="t_slider").set_value(C.T_MAX)
    at.sidebar.slider(key="luecke_slider").set_value(C.LUECKE_MAX)
    at.sidebar.number_input(key="seed_input").set_value(C.SEED_MAX)
    at.sidebar.selectbox(key="verfahren_select").set_value(0)
    start = time.perf_counter()
    at.run(timeout=TIMEOUT)
    dauer = time.perf_counter() - start
    assert not at.exception, [str(e) for e in at.exception]
    assert dauer < 120, f"{dauer:.0f} s"


def test_alle_regler_am_minimum():
    at = _fresh_app()
    for s in at.sidebar.slider:
        s.set_value(int(s.min))
    at.sidebar.number_input(key="seed_input").set_value(0)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


def test_beschriftung_der_groben_zahl_je_modus():
    """Bei D = 0 und B = 1 darf nicht von zufälliger Verzögerung die Rede sein; im Stapelmodus heißt die Zahl (B − 1) · Σ Δ."""
    def texte(at):
        return " | ".join(c.value for c in at.caption)

    at = _fresh_app()
    at.sidebar.slider(key="t_slider").set_value(C.T_MIN).run(timeout=TIMEOUT)
    at.sidebar.slider(key="d_slider").set_value(0).run(timeout=TIMEOUT)
    assert "Ohne Verzögerung (D = 0 bzw. B = 1)" in texte(at) and "Bei zufälliger Verzögerung gibt es kein festes D" not in texte(at)
    at.sidebar.radio(key="modus_radio").set_value(C.MODI.index("batch")).run(timeout=TIMEOUT)
    assert "(B − 1) · Σ Δ = " in texte(at)
