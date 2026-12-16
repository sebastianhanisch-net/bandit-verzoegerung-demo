"""Verdikte als reine Funktionen: Schwellen, Zweige und die Zahlen im Text an handgesetzten Werten."""

import numpy as np
import pytest

import bvz_constants as C
import bvz_evaluation as ev
import bvz_tables as T


def _e(modus="const", D=50, B=50, K=5, T_=3000):
    return ev.Einstellungen(modus, K, 10, D, B, T_, 1)


def _erg(z_ucb, z_ts):
    n = len(z_ucb)
    leer = np.zeros(n)
    return {v: {"r0": leer, "rd": leer, "z": np.asarray(z, dtype=float), "sumdg": leer, "gtot": leer}
            for v, z in (("ts", z_ts), ("ucb1v", z_ucb), ("ucb1a", z_ucb), ("qpmd", z_ucb))}


@pytest.mark.parametrize("modus,D,B,erwartet", [("const", 0, 50, True), ("geom", 0, 50, True), ("batch", 50, 1, True), ("const", 1, 1, False), ("batch", 0, 2, False)])
def test_ohne_verzoegerung(modus, D, B, erwartet):
    assert _e(modus, D, B).ohne_verzoegerung is erwartet


def test_einzellauf_zweige():
    assert "beide Läufe derselbe" in ev.verdikt_einzellauf("X", 5.0, 5.0, _e(D=0))[1]
    assert "gleich viel" in ev.verdikt_einzellauf("X", 5.0, 5.0, _e())[1]
    assert "3,0 mehr" in ev.verdikt_einzellauf("X", 8.0, 5.0, _e())[1]
    assert "3,0 weniger" in ev.verdikt_einzellauf("X", 5.0, 8.0, _e())[1]


def test_experiment_thompson_zahlt_weniger_oder_mehr_oder_unklar():
    rng = np.arange(30) % 3                              # Streuung mit bekanntem Mittel 1
    art, text = ev.verdikt_experiment(_erg(20 + rng, 2 + rng * 0), _e())
    assert art == "success" and "weniger" in text and "19,0" in text
    art, text = ev.verdikt_experiment(_erg(2 + rng * 0, 20 + rng), _e())
    assert art == "warning" and "mehr" in text
    wechsel = np.where(np.arange(30) % 2 == 0, 10.0, -10.0)
    art, text = ev.verdikt_experiment(_erg(5 + wechsel, 5 + np.zeros(30)), _e())
    assert art == "info" and "nicht klar" in text
    assert "nicht von null zu unterscheiden" in ev.verdikt_experiment(_erg(wechsel, wechsel * 0), _e())[1]


def test_experiment_ohne_verzoegerung_meldet_null():
    art, text = ev.verdikt_experiment(_erg(np.zeros(30), np.zeros(30)), _e(D=0))
    assert art == "info" and "null" in text


@pytest.mark.parametrize("s,art", [(None, "unklar"), (0.69, "schwächer"), (0.7, "etwa proportional"), (1.0, "etwa proportional"), (1.3, "etwa proportional"), (1.31, "stärker")])
def test_art_der_steigung(s, art):
    assert ev.art_der_steigung(s) == art


def _zelle(z, zse=0.1):
    return {"z": z, "zse": zse, "r": 0.0, "rse": 0.0}


def test_armzahl_steigung_nur_bei_klaren_zellen(monkeypatch):
    werte = {2: 1.0, 5: 4.0, 10: 9.0, 20: 19.0}          # genau proportional zu K - 1
    monkeypatch.setattr(T, "zelle", lambda v, K=5, **kw: _zelle(werte[K]))
    assert T.armzahl_steigung("ucb1v", 50, 100000) == pytest.approx(1.0)
    art, text = ev.verdikt_armzahl("ucb1v", 50, 100000)
    assert art == "success" and "etwa proportional" in text and "19,0 (K = 20)" in text
    monkeypatch.setattr(T, "zelle", lambda v, K=5, **kw: _zelle(werte[K], 1.0))   # K = 2: 1,0 ist nicht mehr als zwei Standardfehler
    assert T.armzahl_steigung("ucb1v", 50, 100000) is None
    assert "nicht bestimmbar" in ev.verdikt_armzahl("ucb1v", 50, 100000)[1]


def test_horizont_verdikt_zweige(monkeypatch):
    for z2, art, wort in ((30.0, "success", "3,0-Fache"), (10.0, "info", "etwa gleich"), (3.0, "warning", "schrumpft")):
        monkeypatch.setattr(T, "zelle", lambda v, K=5, t=None, **kw: _zelle(10.0 if t == 1000 else z2))
        a, text = ev.verdikt_horizont("ucb1v", 50)
        assert a == art and wort in text
    monkeypatch.setattr(T, "zelle", lambda v, K=5, t=None, **kw: _zelle(0.1, 1.0))
    assert "nicht bestimmbar" in ev.verdikt_horizont("ucb1v", 50)[1]
    monkeypatch.setattr(T, "zelle", lambda v, K=5, t=None, **kw: _zelle(0.5 if t == 1000 else 8.0, 0.1))     # klar, aber der Nenner ist unter 1
    a, text = ev.verdikt_horizont("ucb1a", 50)
    assert a == "info" and "nicht belastbar" in text and "-Fache" not in text


def test_anlauf_verdikt():
    z = {"r": 80.0, "rse": 0.0, "z": 15.0, "zse": 0.1, "min": 79.9, "max": 80.4}
    art, text = ev.verdikt_anlauf({"ucb1v": z, "qpmd": z, "ts": z}, 80.0, 80.0)
    assert art == "warning" and "gleichverteilten Ziehen" in text and "T = K · D" in text and "79,9 bis 80,4" in text
    art, text = ev.verdikt_anlauf({"ucb1v": z, "qpmd": z, "ts": z}, 180.0, 80.0)
    assert art == "warning" and "T = K · D" not in text
    art, text = ev.verdikt_anlauf({"ucb1v": {**z, "r": 76.0}, "qpmd": z, "ts": z}, 80.0, 80.0)
    assert art == "info" and "gleichverteilten" not in text


def test_geom_verdikt_nennt_gepaarte_einordnung_und_seeds():
    seeds = {"ts": (0, 4), "ucb1v": (4, 4), "qpmd": (4, 4)}
    art, text = ev.verdikt_geom({"ts": (7.7, 7.6, -0.1, 0.9), "ucb1v": (18.0, 37.0, 19.0, 0.8), "qpmd": (50.0, 37.0, -13.0, 0.8)}, 200, seeds)
    assert art == "info" and "klar kleiner als bei fester Verzögerung bei Delayed-UCB1" in text and "nicht klar verschieden bei Thompson" in text and "klar größer bei QPM-D" in text
    assert "Delayed-UCB1 4 von 4" in text and "Thompson 0 von 4" in text


def _stapel(dh, dv, m, s, se=0.1):
    return {"z": 1.0, "dh": dh, "dhse": se, "dv": dv, "dvse": se, "m": m, "mse": se, "s": s, "sse": se}


def test_stapel_lage_zweige():
    assert ev.lage_stapel(_stapel(-1.0, -1.0, -1.0, 0.0)) == "unter beiden"
    assert ev.lage_stapel(_stapel(2.0, -0.5, 0.75, 2.5)) == "näher am Wert für D = B − 1"
    assert ev.lage_stapel(_stapel(0.5, -2.0, -0.75, 2.5)) == "näher am Wert für D = B//2"
    assert ev.lage_stapel(_stapel(0.05, -0.05, 0.0, 0.1)) == "nicht unterscheidbar"
    assert ev.lage_stapel(_stapel(1.0, 1.0, 1.0, 0.0)) == "nicht unterscheidbar"      # die beiden Vergleichswerte sind nicht verschieden
    art, text = ev.verdikt_stapel({"ucb1v": (25.0, 44.3, _stapel(19.0, -0.5, 9.0, 19.3))}, 250)
    assert art == "info" and "D = 125" in text and "D = 249" in text and "näher am Wert für D = B − 1" in text


def test_beschreibung_mit_bei_im_dativ():
    e = ev.Einstellungen("const", 5, 10, 50, 50, 3000, 1)
    assert ev.bei_beschreibung(e) == "bei fester Verzögerung D = 50"
    assert ev.bei_beschreibung(ev.Einstellungen("geom", 5, 10, 500, 50, 3000, 1)) == "bei zufälliger Verzögerung mit Mittel 500"
    assert ev.bei_beschreibung(ev.Einstellungen("batch", 5, 10, 50, 250, 3000, 1)) == "bei Stapeln der Größe B = 250"
    art, text = ev.verdikt_einzellauf("QPM-D", 10.0, 8.0, e)
    assert "verschenkt QPM-D bei fester Verzögerung D = 50 2,0 mehr" in text


def test_format():
    assert ev.zahl(1234.5) == "1.234,5"
    assert ev.zahl(-0.01) == "0,0"
    assert ev.zahl(100000, 0) == "100.000"
    assert ev.prozent(0.875) == "88 %"


def test_hinweis_nennt_die_grenze_der_live_rechnung():
    assert str(C.T_MAX) in ev.hinweis_armzahl() and "nicht ablesen" in ev.hinweis_armzahl()
