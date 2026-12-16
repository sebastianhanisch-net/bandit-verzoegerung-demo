"""Orakel: eine einfache skalare Fassung (eine Runde, ein Lauf, Listen; Warteschlangen für QPM-D; Beta über scipy.stats) wählt Zug für Zug dieselben Stationen
wie der vektorisierte Kern, auf denselben Zufallsströmen. Dazu die Sätze der Quelle als Eigenschaften (über Mittel)."""

import math
from collections import deque

import numpy as np
import pytest
from scipy.stats import beta as beta_verteilung

import bvz_algorithms as A
import bvz_constants as C
import bvz_rng as R
import bvz_vehicle as V

SEED = 4711


def _u(strom, lauf, station, nummer):
    return float(R.uniform(SEED, R.schluessel(strom, lauf, station) + np.int64(nummer)))


def _skalar(verfahren, theta, T, modus, wert, lauf):
    """Ein Lauf, von Hand formuliert: (Folge, Regret, G*-Summe mit Δ)."""
    K = len(theta)
    gezogen = [0] * K
    antworten = []                      # (sichtbar ab Runde, Station, Belohnung)
    da = [[] for _ in range(K)]         # eingetroffene Belohnungen
    schlange = [deque() for _ in range(K)]
    basis = [[] for _ in range(K)]      # Belohnungen, die die QPM-D-Basis verbraucht hat
    gmax = [0] * K
    folge, regret = [], 0.0
    for t in range(T):
        faellig = sorted([a for a in antworten if a[0] == t], key=lambda a: a[3])
        for _, i, bel, _s in faellig:
            da[i].append(bel)
            schlange[i].append(bel)
        offen = [gezogen[i] - len(da[i]) for i in range(K)]
        gmax = [max(gmax[i], offen[i]) for i in range(K)]
        lt = math.log(max(t, 1))
        if verfahren == "ucb1v":
            ix = [math.inf if not da[i] else sum(da[i]) / len(da[i]) + math.sqrt(2 * lt / len(da[i])) for i in range(K)]
        elif verfahren == "ucb1a":
            ix = [math.inf if gezogen[i] == 0 else (sum(da[i]) / len(da[i]) if da[i] else 1.0) + math.sqrt(2 * lt / gezogen[i]) for i in range(K)]
        elif verfahren == "ts":
            ix = [float(beta_verteilung.ppf(_u(R.THOMPSON, lauf, i, t), 1 + sum(da[i]), 1 + len(da[i]) - sum(da[i]))) for i in range(K)]
        else:
            while True:
                n_basis = sum(len(b) for b in basis)
                lv = math.log(max(n_basis, 1))
                ix = [math.inf if not basis[i] else sum(basis[i]) / len(basis[i]) + math.sqrt(2 * lv / len(basis[i])) for i in range(K)]
                wahl = next(i for i in range(K) if ix[i] >= max(ix) - 1e-12)
                if not schlange[wahl]:
                    break
                basis[wahl].append(schlange[wahl].popleft())
        a = next(i for i in range(K) if ix[i] >= max(ix) - 1e-12)
        bel = 1 if _u(R.BELOHNUNG, lauf, a, gezogen[a]) < theta[a] else 0
        gezogen[a] += 1
        if modus == "const":
            ab = t + wert + 1
        elif modus == "batch":
            ab = (t // wert + 1) * wert
        else:
            u = _u(R.VERZOEGERUNG, lauf, 0, t)
            tau = int(math.floor(math.log1p(-u) / math.log1p(-1 / (1 + wert))))
            ab = t + 1 + tau
        antworten.append((ab, a, bel, t))
        folge.append(a)
        regret += max(theta) - theta[a]
    sumdg = sum((max(theta) - theta[i]) * gmax[i] for i in range(K))
    return folge, regret, sumdg


@pytest.mark.parametrize("verfahren", C.VERFAHREN)
@pytest.mark.parametrize("modus,wert", [("const", 0), ("const", 9), ("batch", 8), ("geom", 6)])
def test_skalare_fassung_stimmt_zug_fuer_zug(verfahren, modus, wert):
    theta = V.welt(3, 0.2, 3, SEED)
    T = 90
    kern = A.simuliere(verfahren, theta, T, SEED, modus, wert, verlauf=True)
    for lauf in range(3):
        folge, regret, sumdg = _skalar(verfahren, theta[lauf].tolist(), T, modus, wert, lauf)
        einzel = A.simuliere(verfahren, theta, T, SEED, modus, wert)
        assert einzel["cp"][T]["regret"][lauf] == pytest.approx(regret, abs=1e-9)
        assert einzel["cp"][T]["sumdg"][lauf] == pytest.approx(sumdg, abs=1e-9)
        if lauf == 0:
            assert kern["arme"].tolist() == folge


def test_satz_6_qpmd_zuschlag_hoechstens_sigma_delta_g_stern_im_mittel():
    theta = V.welt(5, 0.1, 80, SEED)
    ohne = A.simuliere("qpmd", theta, 2000, SEED, "const", 0)["cp"][2000]["regret"]
    for modus, wert in (("const", 20), ("const", 100), ("geom", 50), ("batch", 64)):
        c = A.simuliere("qpmd", theta, 2000, SEED, modus, wert)["cp"][2000]
        zuschlag = c["regret"] - ohne
        se = zuschlag.std(ddof=1) / math.sqrt(len(zuschlag))
        assert zuschlag.mean() <= c["sumdg"].mean() + 2 * se


def test_lemma_2_mittlere_groesste_zahl_offener_antworten():
    """Lemma 2 ist eine Aussage über den Erwartungswert: geprüft wird das Mittel über die Läufe, nicht jeder Lauf."""
    theta = V.welt(5, 0.1, 200, SEED)
    for mittel in (10, 50, 200):
        c = A.simuliere("ucb1v", theta, 3000, SEED, "geom", mittel)["cp"][3000]
        assert c["gtot"].mean() <= V.lemma2_schranke(mittel, 3000)


def test_delayed_ucb1_haelt_satz_7_im_mittel():
    """Satz 7 ist lose (8 ln n / Δ), sollte aber in jeder Messung dieser Größe klar gelten."""
    theta = V.welt(5, 0.1, 100, SEED)
    for D in (0, 50):
        c = A.simuliere("ucb1v", theta, 3000, SEED, "const", D)["cp"][3000]
        assert c["regret"].mean() <= V.satz7_logterm(5, 0.1, 3000) + c["sumdg"].mean()


def test_monte_carlo_belohnungen_haben_die_rate():
    theta = np.tile([0.4, 0.5], (2000, 1))
    c = A.simuliere("ucb1v", theta, 2, SEED, "const", 5)["cp"][2]
    assert np.all(c["pulls"].sum(1) == 2)
    u = R.uniform(SEED, R.schluessel(R.BELOHNUNG, np.arange(20000), 0))
    assert (u < 0.4).mean() == pytest.approx(0.4, abs=0.01)
