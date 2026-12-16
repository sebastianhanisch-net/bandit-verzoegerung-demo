"""Jede Zahl der README und der App-Texte, nachgerechnet über dieselben Funktionen wie die App.

Zwei Schichten: (1) die Zahlen aus der vorgerechneten Tabelle `bvz_tabellen.json`; (2) Stichproben, die einzelne Zellen der Tabelle neu rechnen.
Die langen Horizonte werden hier nicht neu gerechnet (dafür `python tools/bvz_tabellen.py`)."""
from functools import lru_cache

import numpy as np
import pytest

import bvz_algorithms as A
import bvz_constants as C
import bvz_evaluation as ev
import bvz_tables as T
import bvz_vehicle as V

UCB = ("ucb1v", "qpmd", "ucb1a")


def z(v, K=5, t=None, **kw):
    return T.zelle(v, K, t=t, **kw)


def steigung(v, D, t):
    s = T.armzahl_steigung(v, D, t)
    return None if s is None else round(s, 2)


# --- Armzahl ----------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("t, erwartet", [
    (100000, {"ucb1v": (0.93, 0.97), "qpmd": (0.98, 0.96), "ucb1a": (0.90, 0.91)}),
    (30000, {"ucb1v": (0.84, 0.85), "qpmd": (0.86, 0.84), "ucb1a": (0.85, 0.82)}),
    (10000, {"ucb1v": (0.51, 0.51), "qpmd": (0.55, 0.51), "ucb1a": (0.27, 0.28)}),
])
def test_armzahl_steigungen(t, erwartet):
    for v, werte in erwartet.items():
        assert [steigung(v, D, t) for D in C.TAB_D_K] == pytest.approx(list(werte), abs=0.006), (v, t)


def test_armzahl_bei_kurzem_horizont_nicht_zu_sehen():
    """Bis T = 3000 (die Grenze der Live-Rechnung) ist jede bestimmbare Steigung der UCB-Verfahren höchstens 0,18."""
    werte = [steigung(v, D, t) for v in UCB for D in C.TAB_D_K for t in (1000, 3000)]
    assert max(w for w in werte if w is not None) == pytest.approx(0.18, abs=0.006)
    assert C.T_MAX == 3000


def test_armzahl_zuschlaege_delayed_ucb1():
    assert [x["z"] for x in T.armzahl_reihe("ucb1v", 200, 100000)] == pytest.approx([12.3, 48.4, 106.7, 211.9], abs=0.06)
    assert [x["z"] for x in T.armzahl_reihe("ucb1v", 50, 100000)] == pytest.approx([5.1, 18.6, 40.3, 79.0], abs=0.06)
    assert [x["z"] for x in T.armzahl_reihe("ucb1v", 50, 3000)] == pytest.approx([2.6, 6.6, 6.4, 3.7], abs=0.06)


@pytest.mark.parametrize("t, ucb, uni", [(3000, 272, 285), (10000, 835, 950)])
def test_bei_vielen_stationen_und_kurzem_horizont_fast_wie_raten(t, ucb, uni):
    assert z("ucb1v", 20, t=t)["r"] == pytest.approx(ucb, abs=0.6)
    assert T.gleichverteilt_regret(20, t) == uni


# --- Thompson ---------------------------------------------------------------------------------------------------------------------------------

def zaehle(paare):
    """(Thompson kleiner, größer, nicht klar) über die Zellenpaare (ts, anderes) mit Schwelle SIGNIFIKANT_SE."""
    n = [0, 0, 0]
    for a, b in paare:
        d, se = b["z"] - a["z"], float(np.hypot(a["zse"], b["zse"]))
        n[0 if d > C.SIGNIFIKANT_SE * se else 1 if d < -C.SIGNIFIKANT_SE * se else 2] += 1
    return n


def raster(anderes, t):
    return zaehle((z("ts", K, t=t, wert=D), z(anderes, K, t=t, wert=D)) for K in C.TAB_K for D in C.TAB_D_K)


def test_thompson_zahlt_bei_langem_horizont_weniger_als_delayed_ucb1_und_qpmd():
    for t in (10000, 30000, 100000):
        for anderes in ("ucb1v", "qpmd"):
            assert raster(anderes, t) == [8, 0, 0], (anderes, t)


def test_thompson_gegen_die_eigene_variante_und_bei_kurzem_horizont_gemischt():
    assert raster("ucb1a", 10000) == [3, 5, 0]
    zeile = zaehle((z("ts", t=1000, wert=D), z("ucb1v", t=1000, wert=D)) for D in C.TAB_D_ALLE[1:])
    assert zeile == [4, 1, 4]


def test_thompson_zuschlag_schrumpft_zwischen_zehntausend_und_hunderttausend():
    for K in C.TAB_K:
        for D in C.TAB_D_K:
            assert z("ts", K, t=100000, wert=D)["z"] < z("ts", K, t=10000, wert=D)["z"], (K, D)
    assert [z("ts", wert=200, t=t)["z"] for t in C.TAB_CPS] == pytest.approx([12.3, 13.0, 8.6, 5.0, 2.5], abs=0.06)
    assert steigung("ts", 200, 100000) == pytest.approx(0.33, abs=0.006) and steigung("ts", 50, 100000) is None


def test_thompson_hat_in_jeder_zelle_weniger_gesamt_regret_als_delayed_ucb1():
    daten = T.lade()["zellen"]
    paare = [(c["r"], daten["ucb1v" + k[2:]][t]["r"]) for k, zelle in daten.items() if k.startswith("ts|") for t, c in zelle.items()]
    assert len(paare) > 100 and all(ts < ucb for ts, ucb in paare)


# --- Horizont ---------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("v, werte", [("ucb1v", (5.47, 3.92, 3.04)), ("qpmd", (3.93, 3.31, 2.75))])
def test_zuschlag_waechst_mit_dem_horizont(v, werte):
    assert [T.t_verhaeltnis(v, D, 1000, 100000) for D in (50, 100, 200)] == pytest.approx(list(werte), abs=0.006)


def test_voraus_nur_absolute_werte():
    """Bei T = 1000 liegt der Zuschlag der eigenen Variante unter 1: ein Faktor wäre nicht belastbar, die App bildet keinen."""
    assert max(z("ucb1a", wert=D, t=1000)["z"] for D in (50, 100, 200)) < C.VERHAELTNIS_MIN_NENNER == 1.0
    assert [z("ucb1a", wert=D, t=100000)["z"] for D in (50, 100, 200)] == pytest.approx([6.5, 8.2, 9.0], abs=0.06)
    assert all(T.t_verhaeltnis("ucb1a", D, 1000, 100000) is None for D in (50, 100, 200))


def test_zuschlag_waechst_auch_noch_von_zehntausend_auf_hunderttausend():
    assert [T.t_verhaeltnis("ucb1v", D, 10000, 100000) for D in (50, 100, 200)] == pytest.approx([1.49, 1.32, 1.26], abs=0.006)
    assert [T.t_verhaeltnis("qpmd", D, 10000, 100000) for D in (50, 100, 200)] == pytest.approx([1.23, 1.23, 1.23], abs=0.006)
    assert T.t_verhaeltnis("ts", 200, 1000, 100000) == pytest.approx(0.21, abs=0.006)


# --- D · Σ Δ ----------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("v, d50, d200", [("ucb1v", (83, 102), (56, 61)), ("qpmd", (54, 58), (50, 56)), ("ucb1a", (30, 41), (10, 13))])
def test_anteil_an_d_mal_summe_delta(v, d50, d200):
    for D, (lo, hi) in ((50, d50), (200, d200)):
        a = [100 * T.anteil(v, K, D, 100000) for K in C.TAB_K]
        assert round(min(a)) == lo and round(max(a)) == hi, (v, D, a)


def test_delayed_ucb1_uebertrifft_d_mal_summe_delta_bei_kleinem_d():
    verhaeltnis, D = T.groesstes_verhaeltnis_zur_groben_schranke("ucb1v", 30000)
    assert D == 1 and verhaeltnis == pytest.approx(2.74, abs=0.006)


@pytest.mark.parametrize("t, werte", [(100000, {"ucb1v": 0.69, "qpmd": 0.97, "ucb1a": 0.35}), (10000, {"ucb1v": 0.77, "qpmd": 0.95, "ucb1a": 0.31})])
def test_steigung_gegen_die_verzoegerung(t, werte):
    for v, s in werte.items():
        assert T.d_steigung(v, t) == pytest.approx(s, abs=0.006), (v, t)


def test_thompson_steigung_gegen_d_nicht_bestimmbar_bei_langem_horizont():
    assert [T.d_steigung("ts", t) for t in (10000, 30000, 100000)] == [None, None, None]


def test_qpmd_haelt_die_schranke_aus_satz_6_mit_g_hoechstens_d():
    anteile = [c["z"] / (int(k.split("|")[2][4:]) / 100 * (int(k.split("|")[1][2:]) - 1) * int(k.split("|")[3][6:]))
               for k, zelle in T.lade()["zellen"].items() if k.startswith("qpmd|") and "|const=" in k and "|const=0|" not in k for c in zelle.values()]
    assert len(anteile) > 100 and max(anteile) == pytest.approx(0.60, abs=0.006)


# --- Anlauf -----------------------------------------------------------------------------------------------------------------------------------

def anlauf(v, tie="min", wert=C.TAB_D_ANLAUF):
    return T.zelle(v, wert=wert, tie=tie, tmax=C.TAB_T_ANLAUF)


def test_anlauf():
    grobe = C.TAB_D_ANLAUF * V.summe_luecken(5, 0.1)
    gleich = T.gleichverteilt_regret(5, C.TAB_T_ANLAUF)
    assert grobe == pytest.approx(80) and gleich == pytest.approx(80) and C.TAB_T_ANLAUF == 5 * C.TAB_D_ANLAUF
    for v in ("ucb1v", "qpmd"):
        c = anlauf(v)
        assert (c["r"], c["min"], c["max"], c["z"]) == pytest.approx((80.0, 79.9, 80.4, 15.9), abs=0.06)
        zuege = neu(v, 5, C.TAB_T_ANLAUF, "const", C.TAB_D_ANLAUF)[C.TAB_T_ANLAUF]["pulls"]
        assert (int(zuege.min()), int(zuege.max())) == (196, 201)
    assert (anlauf("ts")["r"], anlauf("ucb1a")["r"], anlauf("ucb1a")["z"]) == pytest.approx((51.0, 64.8, 0.7), abs=0.06)
    assert (anlauf("ucb1v", tie="random")["r"], anlauf("ucb1v", tie="random")["rse"]) == pytest.approx((76.2, 0.3), abs=0.06)


@pytest.mark.parametrize("K, t, regret, d_summe", [(10, 1000, 89.9, 180), (5, 2000, 132.8, 80)])
def test_anlauf_gleichheit_gilt_nicht_allgemein(K, t, regret, d_summe):
    theta = V.welt(K, 0.1, C.TAB_LAEUFE, C.TAB_SEED)
    lauf = A.simuliere("ucb1v", theta, t, C.TAB_SEED, "const", C.TAB_D_ANLAUF)["cp"][t]
    assert float(lauf["regret"].mean()) == pytest.approx(regret, abs=0.3)
    assert C.TAB_D_ANLAUF * V.summe_luecken(K, 0.1) == pytest.approx(d_summe)


# --- Armzahl bei anderer Lücke: neu gerechnet (nicht in der Tabelle) -------------------------------------------------------------------------------

@pytest.mark.parametrize("luecke, steigungen", [(0.3, (0.88, 0.81)), (0.2, (0.63, 0.62))])
def test_bei_groesserer_luecke_ist_der_effekt_schon_bei_t_3000_sichtbar(luecke, steigungen):
    zuschlaege = {}
    for D in C.TAB_D_K:
        werte = []
        for K in C.TAB_K:
            theta = V.welt(K, luecke, C.TAB_LAEUFE, C.TAB_SEED)
            mit, ohne = (A.simuliere("ucb1v", theta, C.T_MAX, C.TAB_SEED, "const", d)["cp"][C.T_MAX]["regret"] for d in (D, 0))
            werte.append(float((mit - ohne).mean()))
        zuschlaege[D] = werte
    assert [T.steigung([K - 1 for K in C.TAB_K], zuschlaege[D]) for D in C.TAB_D_K] == pytest.approx(list(steigungen), abs=0.02)
    if luecke == 0.3:
        assert zuschlaege[50] == pytest.approx([7.5, 30.0, 62.2, 96.9], abs=0.3)


# --- Stapel, zufällige Verzögerung, Lücke -------------------------------------------------------------------------------------------------------

def rest(v, **kw):
    return T.zelle(v, tmax=C.TAB_T_REST, **kw)


@pytest.mark.parametrize("v, werte", [("ucb1v", (44.6, 46.5, 25.5)), ("qpmd", (40.1, 42.3, 23.2)), ("ts", (5.4, 11.1, 4.9)), ("ucb1a", (1.9, 5.3, 4.9))])
def test_stapel_250(v, werte):
    ist = (rest(v, modus="batch", wert=250)["z"], rest(v, wert=249)["z"], rest(v, wert=125)["z"])
    assert ist == pytest.approx(werte, abs=0.06)


def lage(v, B):
    return ev.lage_stapel(rest(v, modus="batch", wert=B))


def test_stapel_lage_je_verfahren():
    for B in (25, 50, 100, 250):
        assert lage("ucb1v", B) == lage("qpmd", B) == "näher am Wert für D = B − 1", B
        assert lage("ucb1a", B) == "unter beiden", B
    for B in (50, 100, 250):
        assert lage("ts", B) == "näher am Wert für D = B//2", B
    assert (lage("ts", 25), lage("ucb1v", 5), lage("qpmd", 10)) == ("nicht unterscheidbar",) * 3


@pytest.mark.parametrize("v, geom, fest", [("ucb1v", 17.3, 38.3), ("qpmd", 14.6, 35.7), ("ts", 8.0, 8.6), ("ucb1a", 4.8, 5.1)])
def test_zufaellige_verzoegerung_mittel_200(v, geom, fest):
    g, k = rest(v, modus="geom", wert=200), rest(v, wert=200)
    assert (g["z"], k["z"]) == pytest.approx((geom, fest), abs=0.06)


def test_zufaellige_verzoegerung_ueber_vier_seeds_gepaart():
    saetze = T.lade()["seedpruefung"]
    assert sorted(saetze, key=int) == ["1", "777", "2026", "12345"] and set(C.TAB_SEEDS_PRUEF) == {777, 1, 12345}
    for md in C.TAB_GEOM:
        n = T.seed_zaehlung(md)
        assert n["ucb1v"] == n["qpmd"] == (4, 4), md
    assert [T.seed_zaehlung(md)["ts"][0] for md in C.TAB_GEOM] == [0, 0, 2]
    assert [T.seed_zaehlung(md)["ucb1a"][0] for md in C.TAB_GEOM] == [3, 0, 0]
    groesster = max(abs(s[f"geom|{v}|{md}"][0]) for s in saetze.values() for v in ("ts", "ucb1a") for md in C.TAB_GEOM)
    assert groesster == pytest.approx(1.14, abs=0.02)


def test_thompson_zahlt_bei_sehr_grossem_d_und_kurzem_horizont_in_vier_seeds_klar_mehr():
    for seed, s in T.lade()["seedpruefung"].items():
        d, se = s["kurz|500"]
        assert d > C.SIGNIFIKANT_SE * se, seed


def test_thompson_gegen_die_eigene_variante_bei_hunderttausend():
    assert raster("ucb1a", 100000) == [7, 0, 1]


def test_stichprobe_seedpruefung():
    theta = V.welt(5, 0.1, C.TAB_LAEUFE, 777)
    g, f = (A.simuliere("ucb1v", theta, C.TAB_T_REST, 777, modus, 200)["cp"][C.TAB_T_REST]["regret"] for modus in ("geom", "const"))
    assert float((f - g).mean()) == pytest.approx(T.lade()["seedpruefung"]["777"]["geom|ucb1v|200"][0], abs=0.3)


def test_lemma_2():
    for md, g, schranke in ((10, 18.9, 48.6), (50, 67.1, 112.3), (200, 228.9, 305.3)):
        assert rest("ucb1v", modus="geom", wert=md)["g"] == pytest.approx(g, abs=0.06)
        assert V.lemma2_schranke(md, C.TAB_T_REST) == pytest.approx(schranke, abs=0.06)


def test_satz_6_in_keiner_zelle_verletzt():
    zellen = [c for k, zelle in T.lade()["zellen"].items() if k.startswith("qpmd|") for c in zelle.values()]
    assert len(zellen) > 100 and all(c["z"] <= c["dg"] + 2 * c["zse"] for c in zellen)


@pytest.mark.parametrize("v, werte", [("ucb1v", (11.9, 38.3, 79.2)), ("ts", (5.4, 8.6, 18.2)), ("ucb1a", (2.3, 5.1, 4.4))])
def test_luecke(v, werte):
    assert [rest(v, luecke_pp=g, wert=200)["z"] for g in C.TAB_LUECKEN] == pytest.approx(list(werte), abs=0.06)


def test_tabelle_gehoert_zu_den_konstanten():
    meta = T.lade()["meta"]
    assert meta == {"seed": C.TAB_SEED, "laeufe": C.TAB_LAEUFE} and (C.TAB_SEED, C.TAB_LAEUFE) == (2026, 300)


# --- Stichproben: Zellen neu rechnen ------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def neu(v, K, tmax, modus, wert, tie="min"):
    cps = tuple(c for c in C.TAB_CPS if c <= tmax)
    return A.simuliere(v, V.welt(K, 0.1, C.TAB_LAEUFE, C.TAB_SEED), tmax, C.TAB_SEED, modus, wert, checkpoints=cps, tie=tie)["cp"]


def pruefe(tabelle: dict, ist: np.ndarray):
    """Mittelwert des Regrets; die Toleranz fängt Abweichungen in der letzten Stelle von `betaincinv` auf anderen Plattformen ab."""
    assert float(ist.mean()) == pytest.approx(tabelle["r"], abs=0.3)


@pytest.mark.parametrize("v", C.VERFAHREN)
def test_stichprobe_anlauf(v):
    for D in (0, C.TAB_D_ANLAUF):
        pruefe(anlauf(v, wert=D), neu(v, 5, C.TAB_T_ANLAUF, "const", D)[C.TAB_T_ANLAUF]["regret"])


@pytest.mark.parametrize("v", C.VERFAHREN)
def test_stichprobe_anfang_des_grossen_rasters(v):
    """Die Zellen bis T = 100.000 beginnen mit denselben Zügen wie ein kürzerer Lauf (Thompson und QPM-D rechnen langsamer: nur bis T = 1000)."""
    ende = 1000 if v in ("ts", "qpmd") else 3000
    for D in (0, 50):
        lauf = neu(v, 5, ende, "const", D)
        for t in (c for c in C.TAB_CPS if c <= ende):
            pruefe(z(v, wert=D, t=t), lauf[t]["regret"])


@pytest.mark.parametrize("modus, wert", [("const", 200), ("geom", 200), ("batch", 250)])
def test_stichprobe_stapel_und_zufall(modus, wert):
    pruefe(rest("ucb1v", modus=modus, wert=wert), neu("ucb1v", 5, C.TAB_T_REST, modus, wert)[C.TAB_T_REST]["regret"])


def test_stichprobe_viele_stationen():
    pruefe(z("ucb1v", 20, t=3000), neu("ucb1v", 20, 3000, "const", 0)[3000]["regret"])
