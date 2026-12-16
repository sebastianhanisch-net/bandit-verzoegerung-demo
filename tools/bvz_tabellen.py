"""Erzeugt die vorgerechnete Tabelle `bvz_tabellen.json` mit den Funktionen der Demo (Aufbau nach der Messreihe 10a des Bauplans).

Aufruf:  python tools/bvz_tabellen.py [--workers N] [--cache ORDNER]      (die Tabelle entsteht parallel; mit 12 Prozessen zuletzt rund 43 Minuten je Zufalls-Seed)

Die Zellen "zellen" mit Zufalls-Seed TAB_SEED verwenden App und README. "seedpruefung" rechnet die Vergleiche, deren Ergebnis am Seed hängen kann (zufällige gegen feste Verzögerung,
Thompson gegen Delayed-UCB1 bei kurzem Horizont), zusätzlich mit den Seeds aus TAB_SEEDS_PRUEF. Gepaarte Differenzen (gleiche Welten, gleiche Belohnungsfolgen) stehen in den Zellen.
Zuschlag = Regret(D) − Regret(0), je Lauf gepaart gegen die Zelle ohne Verzögerung mit sonst gleichen Angaben (beide sehen dieselbe Welt und dieselben Belohnungsfolgen).
Stapel der Größe 1 ist D = 0, zufällige Verzögerung mit Mittel 0 auch."""

import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

import bvz_algorithms as A  # noqa: E402
import bvz_constants as C  # noqa: E402
import bvz_tables as T  # noqa: E402
import bvz_vehicle as V  # noqa: E402


def rechne(auftrag):
    """Eine Zelle: (seed, verfahren, K, luecke_pp, modus, wert, tie, Tmax) -> Werte je Lauf an den Horizonten."""
    seed, verfahren, K, gap, modus, wert, tie, tmax = auftrag
    cps = tuple(c for c in C.TAB_CPS if c <= tmax) or (tmax,)
    erg = A.simuliere(verfahren, V.welt(K, gap / 100, C.TAB_LAEUFE, seed), tmax, seed, modus, wert, checkpoints=cps, tie=tie)
    return auftrag, {t: {k: v[k] for k in ("regret", "sumdg", "gtot")} for t, v in erg["cp"].items()}


def zellenliste():
    """Alle Zellen (ohne Seed): (verfahren, K, luecke_pp, modus, wert, tie, Tmax)."""
    zellen = []
    tmax = C.TAB_CPS[-1]
    for m in C.VERFAHREN:
        zellen += [(m, K, 10, "const", D, "min", tmax) for K in C.TAB_K for D in (0, *C.TAB_D_K)]
        zellen += [(m, 5, 10, "const", D, "min", tmax) for D in C.TAB_D_ALLE]
        tr = C.TAB_T_REST
        ds = {0, 10, 50, 200} | {b // 2 for b in C.TAB_B} | {b - 1 for b in C.TAB_B}
        zellen += [(m, 5, 10, "const", D, "min", tr) for D in sorted(ds)]
        zellen += [(m, 5, 10, "batch", B, "min", tr) for B in C.TAB_B]
        zellen += [(m, 5, 10, "geom", md, "min", tr) for md in C.TAB_GEOM]
        zellen += [(m, 5, g, "const", D, "min", tr) for g in C.TAB_LUECKEN for D in (0, 50, 200)]
        zellen += [(m, 5, 10, "const", D, "min", C.TAB_T_ANLAUF) for D in (0, C.TAB_D_ANLAUF)]
    zellen += [("ucb1v", 5, 10, "const", D, "random", C.TAB_T_ANLAUF) for D in (0, C.TAB_D_ANLAUF)]
    zellen += [("ucb1v", 5, 10, "const", D, "random", C.TAB_T_REST) for D in (0, 50, 200)]
    return list(dict.fromkeys(zellen))


def gewicht(auftrag):
    """Grobe Kostenschätzung, damit die teuersten Zellen zuerst starten."""
    _, m, K, _, _, _, _, tmax = auftrag
    return tmax * (K * 8 if m == "ts" else (5 if m == "qpmd" else 1))


def _ablage(cache, auftrag):
    return None if cache is None else Path(cache) / ("_".join(str(x) for x in auftrag) + ".pkl")


def rechne_alle(auftraege, workers, cache=None, name=""):
    """{Auftrag: Werte}. Mit `cache` (ein Ordner) wird jede fertige Zelle abgelegt und bei einem zweiten Aufruf wiederverwendet (nach Änderungen an den Verfahren den Ordner leeren)."""
    ergebnis, start, offen = {}, time.perf_counter(), []
    for auftrag in sorted(auftraege, key=lambda a: -gewicht(a)):
        datei = _ablage(cache, auftrag)
        if datei is not None and datei.exists():
            ergebnis[auftrag] = pickle.loads(datei.read_bytes())
        else:
            offen.append(auftrag)
    if offen:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, fertig in enumerate(as_completed([pool.submit(rechne, a) for a in offen]), 1):
                auftrag, werte = fertig.result()
                ergebnis[auftrag] = werte
                if cache is not None:
                    _ablage(cache, auftrag).write_bytes(pickle.dumps(werte))
                if i % 20 == 0 or i == len(offen):
                    print(f"  {name}: {i}/{len(offen)} Zellen, {time.perf_counter() - start:.0f} s", flush=True)
    return ergebnis


def _paar(x):
    """Mittel und Standardfehler einer je Lauf gepaarten Differenz."""
    return _r(x.mean()), _r(_se(x))


def rechne_satz(seed, workers, cache=None):
    """Alle Zellen eines Seeds mit den abgeleiteten Größen."""
    roh = rechne_alle([(seed, *z) for z in zellenliste()], workers, cache, f"Seed {seed}")
    ergebnis = {a[1:]: w for a, w in roh.items()}
    zellen = {}
    for z, werte in ergebnis.items():
        m, K, gap, modus, wert, tie, tmax = z
        bezug = ergebnis[(m, K, gap, "const", 0, tie, tmax)]
        eintrag = {}
        for t, v in werte.items():
            diff = v["regret"] - bezug[t]["regret"]
            e = {
                "r": _r(v["regret"].mean()), "rse": _r(_se(v["regret"])), "z": _r(diff.mean()), "zse": _r(_se(diff)),
                "dg": _r(v["sumdg"].mean()), "dgse": _r(_se(v["sumdg"])), "g": _r(v["gtot"].mean()), "gse": _r(_se(v["gtot"])),
                "min": _r(v["regret"].min()), "max": _r(v["regret"].max()),
            }
            fest = lambda D_: ergebnis[(m, K, gap, "const", D_, tie, tmax)][t]["regret"]
            if modus == "geom":                                      # feste Verzögerung mit demselben Mittel minus zufällige
                e["d"], e["dse"] = _paar(fest(wert) - v["regret"])
            if modus == "batch":                                     # Stapel minus D = B//2, minus D = B − 1, minus deren Mitte; D = B − 1 minus D = B//2
                halb, voll = fest(wert // 2), fest(wert - 1)
                e["dh"], e["dhse"] = _paar(v["regret"] - halb)
                e["dv"], e["dvse"] = _paar(v["regret"] - voll)
                e["m"], e["mse"] = _paar(v["regret"] - (halb + voll) / 2)
                e["s"], e["sse"] = _paar(voll - halb)
            eintrag[str(t)] = e
        zellen[T.schluessel(m, K, gap, modus, wert, tie, tmax)] = eintrag
    return zellen


def rechne_seedpruefung(workers, cache=None):
    """{Seed: {"geom|Verfahren|Mittel": [fest − zufällig, SE], "kurz|D": [Zuschlag Thompson − Zuschlag Delayed-UCB1 bei T = 1000, SE]}}."""
    seeds = (C.TAB_SEED, *C.TAB_SEEDS_PRUEF)
    tr, tk = C.TAB_T_REST, C.TAB_T_ANLAUF
    zellen = [(m, 5, 10, modus, md, "min", tr) for m in C.VERFAHREN for md in C.TAB_GEOM for modus in ("geom", "const")]
    zellen += [(m, 5, 10, "const", D_, "min", tk) for m in ("ts", "ucb1v") for D_ in (0, C.D_MAX)]
    roh = rechne_alle([(seed, *z) for seed in seeds for z in zellen], workers, cache, "Seedprüfung")
    aus = {}
    for seed in seeds:
        eintrag = {}
        for m in C.VERFAHREN:
            for md in C.TAB_GEOM:
                g, f = (roh[(seed, m, 5, 10, modus, md, "min", tr)][tr]["regret"] for modus in ("geom", "const"))
                eintrag[f"geom|{m}|{md}"] = list(_paar(f - g))
        zuschlag = {m: roh[(seed, m, 5, 10, "const", C.D_MAX, "min", tk)][tk]["regret"] - roh[(seed, m, 5, 10, "const", 0, "min", tk)][tk]["regret"] for m in ("ts", "ucb1v")}
        eintrag[f"kurz|{C.D_MAX}"] = list(_paar(zuschlag["ts"] - zuschlag["ucb1v"]))
        aus[str(seed)] = eintrag
    return aus


def _se(x):
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


def _r(x):
    return round(float(x), 4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / C.TAB_DATEI))
    p.add_argument("--cache", default=None, help="Ordner für fertige Zellen (Wiederaufnahme nach einem Abbruch)")
    a = p.parse_args()
    if a.cache:
        Path(a.cache).mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    daten = {"meta": {"seed": C.TAB_SEED, "laeufe": C.TAB_LAEUFE}}
    daten["zellen"] = rechne_satz(C.TAB_SEED, a.workers, a.cache)
    daten["seedpruefung"] = rechne_seedpruefung(a.workers, a.cache)
    Path(a.out).write_text(json.dumps(daten, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    print(f"geschrieben: {a.out} ({time.perf_counter() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
