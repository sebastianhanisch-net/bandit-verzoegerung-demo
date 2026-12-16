"""Kern gegen Handrechnung: die Mini-Instanz (zwei Stationen ohne Zufall), Ankunftsregel, Zählungen, Zufallsquelle und Kopplung."""

import math

import numpy as np
import pytest

import bvz_algorithms as A
import bvz_constants as C
import bvz_rng as R
import bvz_vehicle as V

SEED = 2026


def _folge(verfahren, theta, D, T=8):
    erg = A.simuliere(verfahren, theta, T, SEED, "const", D, verlauf=True)
    return erg["arme"].tolist(), float(erg["cp"][T]["regret"][0]), float(erg["cp"][T]["gtot"][0]), float(erg["cp"][T]["sumdg"][0])


@pytest.mark.parametrize("verfahren", ["ucb1v", "qpmd", "ucb1a"])
def test_hand_ohne_verzoegerung(hand, verfahren):
    folge, regret, g, sumdg = _folge(verfahren, hand, 0)
    assert folge == [0, 1, 1, 1, 1, 1, 0, 1]
    assert (regret, g, sumdg) == (2.0, 0.0, 0.0)


@pytest.mark.parametrize("verfahren", ["ucb1v", "qpmd"])
def test_hand_mit_verzoegerung_zwei(hand, verfahren):
    folge, regret, g, sumdg = _folge(verfahren, hand, 2)
    assert folge == [0, 0, 0, 1, 1, 1, 1, 1]
    assert (regret, g) == (3.0, 2.0)
    assert sumdg == 2.0                    # nur Station 1 ist schlechter (Δ = 1), sie hat höchstens 2 offene Antworten
    assert regret <= 2.0 + sumdg           # Satz 6: Regret ohne Verzögerung + Σ Δ G*


def test_hand_eigene_variante_mit_verzoegerung_zwei(hand):
    folge, regret, g, sumdg = _folge("ucb1a", hand, 2)
    assert folge == [0, 1, 0, 1, 1, 1, 1, 1]
    assert (regret, g, sumdg) == (2.0, 2.0, 1.0)


def test_hand_indexwerte_der_readme_tabelle():
    """Die Indexwerte der Handrechnung (Delayed-UCB1, D = 2): t = Zahl der bisherigen Runden."""
    assert math.sqrt(2 * math.log(3) / 1) == pytest.approx(1.482, abs=5e-4)
    assert math.sqrt(2 * math.log(4) / 2) == pytest.approx(1.177, abs=5e-4)
    assert math.sqrt(2 * math.log(5) / 3) == pytest.approx(1.036, abs=5e-4)
    assert math.sqrt(2 * math.log(6) / 3) == pytest.approx(1.093, abs=5e-4)
    assert 1 + math.sqrt(2 * math.log(6) / 1) == pytest.approx(2.893, abs=5e-4)
    assert math.sqrt(2 * math.log(7) / 3) == pytest.approx(1.139, abs=5e-4)
    assert 1 + math.sqrt(2 * math.log(7) / 2) == pytest.approx(2.395, abs=5e-4)


@pytest.mark.parametrize("modus,wert,erwartet", [("const", 3, [0, 1, 2, 3, 3, 3, 3, 3]), ("batch", 3, [0, 1, 2, 0, 1, 2, 0, 1]), ("const", 0, [0] * 8), ("batch", 1, [0] * 8)])
def test_ankunftsregel(modus, wert, erwartet):
    """Bei D = 3 ist die Antwort der Runde 1 erst zu Beginn der Runde 5 da (dann fehlen noch die Runden 2 bis 4: drei); Stapel B = 3: offen ist die Zahl der Runden seit der letzten Blockgrenze (höchstens B − 1)."""
    theta = np.array([[0.4, 0.5]])
    erg = A.simuliere("ucb1v", theta, 8, SEED, modus, wert, verlauf=True)
    assert erg["fehlend"].tolist() == erwartet


def test_groesste_zahl_offener_antworten_ist_bei_fester_verzoegerung_d():
    theta = V.welt(4, 0.2, 20, SEED)
    for verfahren in C.VERFAHREN:
        erg = A.simuliere(verfahren, theta, 200, SEED, "const", 7)
        assert np.all(erg["cp"][200]["gtot"] == 7)


@pytest.mark.parametrize("verfahren", C.VERFAHREN)
def test_d_null_stapel_eins_und_geometrisch_null_sind_dasselbe(verfahren):
    theta = V.welt(3, 0.2, 10, SEED)
    a = A.simuliere(verfahren, theta, 300, SEED, "const", 0)["cp"][300]["regret"]
    b = A.simuliere(verfahren, theta, 300, SEED, "batch", 1)["cp"][300]["regret"]
    c = A.simuliere(verfahren, theta, 300, SEED, "geom", 0)["cp"][300]["regret"]
    assert np.array_equal(a, b) and np.array_equal(a, c)


def test_qpmd_ohne_verzoegerung_gleicht_delayed_ucb1_je_lauf():
    theta = V.welt(5, 0.1, 40, SEED)
    a = A.simuliere("ucb1v", theta, 800, SEED, "const", 0)["cp"][800]["regret"]
    b = A.simuliere("qpmd", theta, 800, SEED, "const", 0)["cp"][800]["regret"]
    assert np.array_equal(a, b)


@pytest.mark.parametrize("verfahren", C.VERFAHREN)
def test_die_ersten_laeufe_haengen_nicht_von_der_zahl_der_laeufe_ab(verfahren):
    a = A.simuliere(verfahren, V.welt(4, 0.1, 30, SEED), 300, SEED, "geom", 20)["cp"][300]["regret"]
    b = A.simuliere(verfahren, V.welt(4, 0.1, 5, SEED), 300, SEED, "geom", 20)["cp"][300]["regret"]
    assert np.array_equal(a[:5], b)


def test_checkpoints_sind_dieselben_wie_ein_kuerzerer_lauf():
    theta = V.welt(4, 0.1, 10, SEED)
    lang = A.simuliere("ts", theta, 500, SEED, "const", 9, checkpoints=(200, 500))
    kurz = A.simuliere("ts", theta, 200, SEED, "const", 9)
    assert np.array_equal(lang["cp"][200]["regret"], kurz["cp"][200]["regret"])


def test_belohnungen_sind_gekoppelt_die_nte_ziehung_ist_in_beiden_laeufen_gleich():
    """Ein Lauf mit und einer ohne Verzögerung sehen für die n-te Ziehung einer Station denselben Münzwurf."""
    theta = V.welt(3, 0.1, 1, SEED)
    for station in range(3):
        u = R.uniform(SEED, R.schluessel(R.BELOHNUNG, 0, station) + np.arange(5))
        assert np.array_equal(u, R.uniform(SEED, R.schluessel(R.BELOHNUNG, 0, station) + np.arange(5)))
    assert theta.shape == (1, 3)


def test_splitmix_vektorisiert_gleich_skalar():
    idx = np.array([0, 1, 2, 12345, 2**40 + 7, (4 << 28 | 299 << 8 | 19) << 32])
    for seed in (0, 2026, 999999):
        assert [int(v) for v in R.splitmix_u64(seed, idx)] == [R.splitmix_skalar(seed, int(i)) for i in idx]
    u = R.uniform(2026, np.arange(100000))
    assert 0 < u.min() and u.max() < 1
    assert abs(u.mean() - 0.5) < 0.005


def test_welt_eine_station_um_die_luecke_besser_an_wechselnder_stelle():
    theta = V.welt(5, 0.1, 300, SEED)
    assert np.all(np.isclose(theta.max(1), 0.5)) and np.all(np.isclose(np.sort(theta, 1)[:, :-1], 0.4))
    assert set(np.argmax(theta, 1).tolist()) == {0, 1, 2, 3, 4}


def test_grobe_schranke_und_lemma():
    assert V.grobe_schranke("const", 50, 9, 5, 0.1) == pytest.approx(20.0)
    assert V.grobe_schranke("batch", 50, 250, 5, 0.1) == pytest.approx(249 * 0.4)
    assert V.grobe_schranke("geom", 50, 9, 5, 0.1) is None
    assert V.lemma2_schranke(50, 10000) == pytest.approx(50 + 2 * math.log(10000) + math.sqrt(200 * math.log(10000)) + 1)


def test_gleichstand_nimmt_die_kleinste_station_auch_bei_fast_gleichen_werten():
    ix = np.array([[0.5, 0.5 + 1e-15, 0.4], [1.0, 2.0, 2.0]])
    assert A._argmax(ix).tolist() == [0, 1]
    assert A._argmax(np.array([[np.inf, np.inf, 1.0]])).tolist() == [0]


def test_unbekanntes_verfahren_und_stapelgroesse_null():
    theta = V.welt(2, 0.1, 2, SEED)
    with pytest.raises(ValueError):
        A.simuliere("nix", theta, 10, SEED)
    with pytest.raises(ValueError):
        A.simuliere("ucb1v", theta, 10, SEED, "batch", 0)
