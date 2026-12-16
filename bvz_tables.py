"""Zugriff auf die vorgerechnete Tabelle `bvz_tabellen.json` (Erzeugung: tools/bvz_tabellen.py) und die daraus abgeleiteten Größen."""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

import bvz_constants as C

PFAD = Path(__file__).resolve().parent / C.TAB_DATEI
GROSS = C.TAB_CPS[-1]


def schluessel(verfahren, K, luecke_pp, modus, wert, tie, tmax) -> str:
    return f"{verfahren}|K={K}|gap={luecke_pp}|{modus}={wert}|tie={tie}|T={tmax}"


@lru_cache(maxsize=1)
def lade() -> dict:
    return json.loads(PFAD.read_text(encoding="utf-8"))


def zelle(verfahren, K=5, luecke_pp=10, modus="const", wert=0, tie="min", tmax=GROSS, t=None, satz="zellen") -> dict:
    """Werte einer Zelle am Horizont `t` (Standard: tmax): r/rse Regret, z/zse Zuschlag, dg/dgse Σ Δ G*, g/gse G*, min/max Regret je Lauf."""
    return lade()[satz][schluessel(verfahren, K, luecke_pp, modus, wert, tie, tmax)][str(t if t is not None else tmax)]


def klar(z: dict) -> bool:
    """Zuschlag liegt mindestens SIGNIFIKANT_SE Standardfehler über null."""
    return z["z"] > C.SIGNIFIKANT_SE * z["zse"] and z["z"] > 0


def steigung(xs, ys) -> float:
    """Steigung von log(y) gegen log(x) (kleinste Quadrate)."""
    return float(np.polyfit(np.log(np.asarray(xs, dtype=float)), np.log(np.asarray(ys, dtype=float)), 1)[0])


def armzahl_steigung(verfahren, D, T, satz="zellen") -> float | None:
    """Steigung von log(Zuschlag) gegen log(K − 1) über die vier Armzahlen; None, wenn nicht alle vier Zellen klar über null liegen."""
    zs = [zelle(verfahren, K, wert=D, t=T, satz=satz) for K in C.TAB_K]
    if not all(klar(z) for z in zs):
        return None
    return steigung([K - 1 for K in C.TAB_K], [z["z"] for z in zs])


def armzahl_reihe(verfahren, D, T, satz="zellen") -> list:
    return [zelle(verfahren, K, wert=D, t=T, satz=satz) for K in C.TAB_K]


def t_verhaeltnis(verfahren, D, t1, t2, satz="zellen") -> float | None:
    """Zuschlag(t2)/Zuschlag(t1) bei K = 5; None, wenn einer der beiden nicht klar über null liegt oder Zuschlag(t1) unter VERHAELTNIS_MIN_NENNER bleibt."""
    z1, z2 = zelle(verfahren, wert=D, t=t1, satz=satz), zelle(verfahren, wert=D, t=t2, satz=satz)
    if not (klar(z1) and klar(z2)) or z1["z"] < C.VERHAELTNIS_MIN_NENNER:
        return None
    return z2["z"] / z1["z"]


def anteil(verfahren, K, D, T, satz="zellen") -> float:
    """Zuschlag / (D · (K − 1) · 0,1)."""
    return zelle(verfahren, K, wert=D, t=T, satz=satz)["z"] / (D * (K - 1) * 0.1)


def groesstes_verhaeltnis_zur_groben_schranke(verfahren, T, satz="zellen") -> tuple:
    """Größtes Zuschlag/(D · Σ Δ) über die D-Werte bei K = 5: (Verhältnis, D)."""
    werte = [(zelle(verfahren, wert=D, t=T, satz=satz)["z"] / (0.4 * D), D) for D in C.TAB_D_ALLE if D > 0]
    return max(werte)


def d_steigung(verfahren, T, ds=(10, 20, 50, 100, 200), satz="zellen") -> float | None:
    """Steigung von log(Zuschlag) gegen log(D) bei K = 5 über alle `ds`; None, wenn nicht alle Zellen klar über null liegen."""
    zs = [zelle(verfahren, wert=D, t=T, satz=satz) for D in ds]
    if not all(klar(z) for z in zs):
        return None
    return steigung(list(ds), [z["z"] for z in zs])


def seed_zaehlung(mittel: int) -> dict:
    """{Verfahren: (Zahl der Zufalls-Seeds, in denen zufällige Verzögerung klar billiger ist als feste mit demselben Mittel, Zahl der Seeds)}."""
    saetze = lade()["seedpruefung"].values()
    aus = {}
    for v in C.VERFAHREN:
        paare = [s[f"geom|{v}|{mittel}"] for s in saetze]
        aus[v] = (sum(d > C.SIGNIFIKANT_SE * se for d, se in paare), len(paare))
    return aus


def gleichverteilt_regret(K, T, luecke=0.1) -> float:
    """Pseudo-Regret bei gleichverteiltem Ziehen: T · Lücke · (K − 1)/K."""
    return T * luecke * (K - 1) / K


def nan_ist_none(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x
