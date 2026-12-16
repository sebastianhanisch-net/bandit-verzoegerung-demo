"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben, ausblendbare Regler (D, B) behalten ihren Wert."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import bvz_constants as C
import bvz_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der Seitenleiste")


def _schluessel(at) -> set:
    return {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value


def test_beim_start_ist_genau_das_erste_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_setzt_jeden_regler(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    for key, state_key in P.PRESET_KEYS.items():
        if state_key in _schluessel(at):
            assert _regler(at, state_key).value == C.PRESETS[name][key], (name, state_key)
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]


def test_jeder_regler_der_seitenleiste_steht_in_setting_specs():
    at = _app()
    schluessel = _schluessel(at)
    at.sidebar.radio(key="modus_radio").set_value(C.MODI.index("batch")).run()
    schluessel |= _schluessel(at)
    assert schluessel == set(P.SETTING_SPECS)


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    if state_key == "b_slider":
        at.sidebar.button(key="preset_Stapel: B = 250").click().run()
    spec = P.SETTING_SPECS[state_key]
    regler = _regler(at, state_key)
    wert = spec.hi if regler.value != spec.hi else spec.lo
    if state_key == "k_slider":
        wert = spec.lo                                              # K = 20 ist selbst ein Preset („Viele Stationen“) und bliebe zu Recht hervorgehoben
    regler.set_value(wert).run()
    assert not at.exception
    assert "primary" not in _typen(at).values()
    name = next(iter(C.PRESETS))
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"


def test_ausgeblendete_regler_behalten_ihren_wert_beim_moduswechsel():
    at = _app()
    at.sidebar.slider(key="d_slider").set_value(123).run()
    at.sidebar.radio(key="modus_radio").set_value(C.MODI.index("batch")).run()
    assert not [s for s in at.sidebar.slider if s.key == "d_slider"]
    at.sidebar.slider(key="b_slider").set_value(17).run()
    at.sidebar.radio(key="modus_radio").set_value(C.MODI.index("geom")).run()
    assert at.sidebar.slider(key="d_slider").value == 123
    at.sidebar.radio(key="modus_radio").set_value(C.MODI.index("batch")).run()
    assert at.sidebar.slider(key="b_slider").value == 17
    assert not at.exception


def test_permalink_wird_begrenzt_und_auf_das_raster_gebracht():
    at = AppTest.from_file(APP, default_timeout=300)
    for k, v in {"modus": "2", "b": "9999", "k": "1", "t": "1234", "luecke": "abc", "v": "7", "seed": "-3", "d": "40"}.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.sidebar.radio(key="modus_radio").value == 2
    assert at.sidebar.slider(key="b_slider").value == C.B_MAX
    assert at.sidebar.slider(key="k_slider").value == C.K_MIN
    assert at.sidebar.slider(key="t_slider").value == 1200
    assert at.sidebar.slider(key="luecke_slider").value == C.DEFAULT_LUECKE
    assert at.sidebar.selectbox(key="verfahren_select").value == len(C.VERFAHREN) - 1
    assert at.sidebar.number_input(key="seed_input").value == 0
