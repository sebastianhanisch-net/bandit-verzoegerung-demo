"""Auswertung: Live-Experimente (30 Läufe) und die Verdikttexte der App als reine Funktionen (Rückgabe: Art, Text).

Jeder Verdikttext nennt seine Grundlage (Läufe oder Tabelle, Standardfehler) und gilt nur für das, was gemessen ist."""

from dataclasses import dataclass

import numpy as np

import bvz_algorithms as A
import bvz_constants as C
import bvz_tables as T
import bvz_vehicle as V


@dataclass(frozen=True)
class Einstellungen:
    modus: str            # const | geom | batch
    K: int
    luecke_pp: int
    D: int
    B: int
    T: int
    seed: int

    @property
    def luecke(self) -> float:
        return self.luecke_pp / 100

    @property
    def wert(self) -> int:
        return self.B if self.modus == "batch" else self.D

    @property
    def ohne_verzoegerung(self) -> bool:
        return (self.modus == "batch" and self.B <= 1) or (self.modus != "batch" and self.D == 0)


# --- Zahlenformat ----------------------------------------------------------------------------------------------------------------------------

def zahl(x, stellen: int = 1) -> str:
    s = f"{x:,.{stellen}f}".replace(",", " ").replace(".", ",").replace(" ", ".")
    return "0" + ("," + "0" * stellen if stellen else "") if s.lstrip("-").replace("0", "").replace(",", "").replace(".", "") == "" else s


def prozent(x, stellen: int = 0) -> str:
    return f"{zahl(100 * x, stellen)} %"


def beschreibung(e: Einstellungen) -> str:
    if e.modus == "const":
        return f"feste Verzögerung D = {e.D}"
    if e.modus == "geom":
        return f"zufällige Verzögerung mit Mittel {e.D}"
    return f"Stapel der Größe B = {e.B}"


def bei_beschreibung(e: Einstellungen) -> str:
    """Dieselbe Angabe mit „bei“ (Dativ)."""
    if e.modus == "const":
        return f"bei fester Verzögerung D = {e.D}"
    if e.modus == "geom":
        return f"bei zufälliger Verzögerung mit Mittel {e.D}"
    return f"bei Stapeln der Größe B = {e.B}"


def mittel_se(x) -> tuple:
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


# --- Rechnen --------------------------------------------------------------------------------------------------------------------------------

def einzellauf(verfahren: str, e: Einstellungen) -> tuple:
    """Erster Lauf des Zufalls-Seeds: mit der gewählten Verzögerung und ohne (dieselben Belohnungsfolgen)."""
    theta = V.welt(e.K, e.luecke, 1, e.seed)
    mit = A.simuliere(verfahren, theta, e.T, e.seed, e.modus, e.wert, verlauf=True)
    ohne = A.simuliere(verfahren, theta, e.T, e.seed, "const", 0, verlauf=True)
    return theta[0], mit, ohne


def experiment(e: Einstellungen, verfahren=C.VERFAHREN) -> dict:
    """LAEUFE Läufe je Verfahren: {verfahren: {"r0", "rd", "z" (je Lauf), "sumdg", "gtot"}}."""
    theta = V.welt(e.K, e.luecke, C.LAEUFE, e.seed)
    aus = {}
    for v in verfahren:
        mit = A.simuliere(v, theta, e.T, e.seed, e.modus, e.wert)["cp"][e.T]
        ohne = mit if e.ohne_verzoegerung else A.simuliere(v, theta, e.T, e.seed, "const", 0)["cp"][e.T]
        aus[v] = {"r0": ohne["regret"], "rd": mit["regret"], "z": mit["regret"] - ohne["regret"], "sumdg": mit["sumdg"], "gtot": mit["gtot"]}
    return aus


# --- Verdikte: Live ------------------------------------------------------------------------------------------------------------------------

def verdikt_einzellauf(name: str, rd: float, r0: float, e: Einstellungen) -> tuple:
    if e.ohne_verzoegerung:
        return "info", f"Ohne Verzögerung sind beide Läufe derselbe: {name} hat in diesem Lauf einen Regret von {zahl(rd)}."
    diff = rd - r0
    if abs(diff) < 1e-9:
        return "info", f"In diesem einen Lauf verschenkt {name} mit und ohne Verzögerung gleich viel ({zahl(rd)}). Aus einem Lauf folgt nichts; das Experiment darunter nimmt {C.LAEUFE} Läufe."
    wie = "mehr" if diff > 0 else "weniger"
    return "info", (f"In diesem einen Lauf verschenkt {name} {bei_beschreibung(e)} {zahl(abs(diff))} {wie} als ohne Verzögerung ({zahl(rd)} gegen {zahl(r0)}). "
                    f"Ein einzelner Lauf schwankt stark; erst das Mittel über {C.LAEUFE} Läufe darunter sagt etwas.")


def _vergleich(erg: dict, a: str, b: str) -> tuple:
    """Gepaarte Differenz der Zuschläge a − b: (Mittel, Standardfehler)."""
    return mittel_se(erg[a]["z"] - erg[b]["z"])


def verdikt_experiment(erg: dict, e: Einstellungen) -> tuple:
    if e.ohne_verzoegerung:
        return "info", "Ohne Verzögerung ist der Zuschlag bei allen vier Verfahren per Definition null. Stellen Sie links eine Verzögerung ein."
    z, se = mittel_se(erg["ucb1v"]["z"])
    zt, set_ = mittel_se(erg["ts"]["z"])
    diff, sed = _vergleich(erg, "ucb1v", "ts")
    teile = []
    if z > C.SIGNIFIKANT_SE * se:
        teile.append(f"Delayed-UCB1 zahlt durch die Verzögerung {zahl(z)} ± {zahl(se)} zusätzlichen Regret")
    elif z < -C.SIGNIFIKANT_SE * se:
        teile.append(f"Delayed-UCB1 hat mit der Verzögerung sogar weniger Regret ({zahl(z)} ± {zahl(se)})")
    else:
        teile.append(f"Bei Delayed-UCB1 ist der Zuschlag ({zahl(z)} ± {zahl(se)}) nicht von null zu unterscheiden")
    teile.append(f"Thompson {zahl(zt)} ± {zahl(set_)}")
    text = ", ".join(teile) + f" (Mittel über {C.LAEUFE} Läufe, {beschreibung(e)}, T = {e.T}). "
    if abs(diff) <= C.SIGNIFIKANT_SE * sed:
        return "info", text + f"Zwischen den beiden ist der Unterschied nicht klar ({zahl(diff)} ± {zahl(sed)}, gepaart)."
    wie = "weniger" if diff > 0 else "mehr"
    return ("success" if diff > 0 else "warning"), text + f"Thompson zahlt hier {zahl(abs(diff))} {wie} als Delayed-UCB1 ({zahl(abs(diff) / sed)} Standardfehler der gepaarten Differenz)."


def hinweis_armzahl() -> str:
    return (f"Live rechnet die App höchstens T = {C.T_MAX}. Bei Lücke 0,1 lässt sich daraus nicht ablesen, wie der Zuschlag mit der Armzahl wächst: Das zeigt erst der längere Horizont "
            "(vorgerechnete Tabelle, Abschnitt 3). Bei großer Lücke (0,3) zeigt sich der Effekt auch schon bei T = 3000.")


# --- Verdikte: Tabelle ---------------------------------------------------------------------------------------------------------------------

def art_der_steigung(s: float | None) -> str:
    """'etwa proportional' | 'schwächer' | 'stärker' | 'unklar' (mindestens eine Armzahl nicht klar über null)."""
    if s is None:
        return "unklar"
    lo, hi = C.STEIGUNG_PROPORTIONAL
    if s < lo:
        return "schwächer"
    return "stärker" if s > hi else "etwa proportional"


def verdikt_armzahl(verfahren: str, D: int, horizont: int) -> tuple:
    name = C.KURZ[verfahren]
    s = T.armzahl_steigung(verfahren, D, horizont)
    reihe = T.armzahl_reihe(verfahren, D, horizont)
    werte = ", ".join(f"{zahl(z['z'])} (K = {K})" for K, z in zip(C.TAB_K, reihe))
    basis = f"{name}, D = {D}, T = {zahl(horizont, 0)} (Tabelle, {C.TAB_LAEUFE} Läufe): Zuschlag {werte}."
    art = art_der_steigung(s)
    if art == "unklar":
        return "info", basis + " Mindestens ein Wert liegt nicht mindestens zwei Standardfehler über null, eine Steigung gegen K − 1 ist damit nicht bestimmbar."
    satz = f" Die Steigung von log(Zuschlag) gegen log(K − 1) ist {zahl(s, 2)}"
    if art == "etwa proportional":
        return "success", basis + satz + ": etwa proportional zur Zahl der schlechteren Stationen."
    if art == "schwächer":
        return "info", basis + satz + ": deutlich schwächer als proportional. Auf diesem Horizont bezahlen mehr Stationen nicht entsprechend mehr."
    return "warning", basis + satz + ": stärker als proportional."


def verdikt_horizont(verfahren: str, D: int, t1: int = 1000, t2: int = 100000) -> tuple:
    name = C.KURZ[verfahren]
    r = T.t_verhaeltnis(verfahren, D, t1, t2)
    z1, z2 = T.zelle(verfahren, wert=D, t=t1), T.zelle(verfahren, wert=D, t=t2)
    basis = (f"{name}, D = {D}, K = 5 (Tabelle): Zuschlag {zahl(z1['z'])} ± {zahl(z1['zse'])} bei T = {zahl(t1, 0)}, "
             f"{zahl(z2['z'])} ± {zahl(z2['zse'])} bei T = {zahl(t2, 0)}.")
    if r is None:
        if T.klar(z1) and T.klar(z2):
            return "info", basis + f" Der erste Wert liegt unter {zahl(C.VERHAELTNIS_MIN_NENNER, 0)}; ein Faktor gegenüber einem so kleinen Wert wäre nicht belastbar, deshalb stehen hier nur die beiden Werte."
        return "info", basis + " Mindestens einer der beiden Werte liegt nicht mindestens zwei Standardfehler über null; ein Verhältnis ist nicht bestimmbar."
    if r >= C.T_WAECHST:
        return "success", basis + f" Das {zahl(r, 1)}-Fache: der Zuschlag hängt stark vom Horizont ab, er ist keine feste Zahl."
    if r <= 1 / C.T_WAECHST:
        return "warning", basis + f" Das {zahl(r, 2)}-Fache: der Zuschlag schrumpft mit dem Horizont."
    return "info", basis + f" Das {zahl(r, 2)}-Fache: über diese Horizonte etwa gleich."


def verdikt_anlauf(erg: dict, grobe: float, gleichverteilt: float) -> tuple:
    """`erg`: {verfahren: {"r", "z", "min", "max", ...}} der Anlauf-Zellen; `grobe` = D · Σ Δ; `gleichverteilt` = T · Lücke · (K − 1)/K."""
    u, q, ts = erg["ucb1v"], erg["qpmd"], erg["ts"]
    nah = [n for n in ("ucb1v", "qpmd") if abs(erg[n]["r"] - gleichverteilt) <= 0.01 * gleichverteilt]
    text = f"Delayed-UCB1: Gesamt-Regret {zahl(u['r'])} (je Lauf {zahl(u['min'])} bis {zahl(u['max'])}), QPM-D {zahl(q['r'])}; Zuschlag {zahl(u['z'])}. "
    if len(nah) == 2:
        text += f"Das ist so viel wie beim gleichverteilten Ziehen (T · Lücke · (K − 1)/K = {zahl(gleichverteilt, 0)}): Die Antworten kommen zu spät, um noch viel zu ändern. "
        if abs(grobe - gleichverteilt) <= 0.01 * grobe:
            text += f"Dass D · Σ Δ ebenfalls {zahl(grobe, 0)} ist, liegt an T = K · D (1.000 = 5 · 200) und gilt nicht allgemein. "
    return ("warning" if len(nah) == 2 else "info"), text + f"Thompson: Gesamt-Regret {zahl(ts['r'])}."


def verdikt_geom(werte: dict, D: int, seeds: dict) -> tuple:
    """`werte`: {verfahren: (z_geom, z_const, d, dse)} bei mittlerer Verzögerung D, d = fest − zufällig (gepaart); `seeds` wie T.seed_zaehlung(D)."""
    billiger, gleich, teurer = [], [], []
    for v, (zg, zc, d, se) in werte.items():
        ziel = billiger if d > C.SIGNIFIKANT_SE * se else teurer if d < -C.SIGNIFIKANT_SE * se else gleich
        ziel.append(f"{C.KURZ[v]} ({zahl(zg)} gegen {zahl(zc)})")
    teile = []
    if billiger:
        teile.append("klar kleiner als bei fester Verzögerung bei " + ", ".join(billiger))
    if gleich:
        teile.append("nicht klar verschieden bei " + ", ".join(gleich))
    if teurer:
        teile.append("klar größer bei " + ", ".join(teurer))
    zaehlung = ", ".join(f"{C.KURZ[v]} {k} von {n}" for v, (k, n) in seeds.items())
    return "info", (f"Zufällige Verzögerung mit Mittel {D} gegen feste Verzögerung {D} (Tabelle, K = 5, T = 10.000, Zufalls-Seed {C.TAB_SEED}, gepaart): Zuschlag {'; '.join(teile)}. "
                    f"Klar kleiner über die gerechneten Zufalls-Seeds: {zaehlung}.")


def lage_stapel(c: dict) -> str:
    """Wo der Stapel-Zuschlag zwischen D = B//2 und D = B − 1 liegt (gepaarte Differenzen der Zelle, Schwelle SIGNIFIKANT_SE)."""
    k = C.SIGNIFIKANT_SE
    if c["dh"] < -k * c["dhse"] and c["dv"] < -k * c["dvse"]:
        return "unter beiden"
    if c["s"] > k * c["sse"] and c["m"] > k * c["mse"]:
        return "näher am Wert für D = B − 1"
    if c["s"] > k * c["sse"] and c["m"] < -k * c["mse"]:
        return "näher am Wert für D = B//2"
    return "nicht unterscheidbar"


def verdikt_stapel(werte: dict, B: int) -> tuple:
    """`werte`: {verfahren: (z_D_halb, z_D_max, Stapelzelle)} bei Stapelgröße B (D_halb = B//2, D_max = B − 1)."""
    teile = [f"{C.KURZ[v]}: Stapel {zahl(c['z'])}, D = {B // 2} {zahl(zh)}, D = {B - 1} {zahl(zm)} ({lage_stapel(c)})" for v, (zh, zm, c) in werte.items()]
    return "info", f"Stapel der Größe {B} gegen feste Verzögerungen (Tabelle, K = 5, T = 10.000, gepaart): " + "; ".join(teile) + "."
