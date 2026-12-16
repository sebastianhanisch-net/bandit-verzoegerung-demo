"""Konstanten: Regler-Grenzen, feste Annahmen, Verfahren, Presets und Farben."""

# --- Vehikel: Ladestationen (Bernoulli). Alle Stationen liefern mit Wahrscheinlichkeit 0,4, eine davon um die Lücke besser; ihre Lage wird je Lauf neu gezogen.
THETA_BASIS = 0.4

K_MIN, K_MAX, DEFAULT_K = 2, 20, 5
LUECKE_MIN, LUECKE_MAX, DEFAULT_LUECKE = 5, 30, 10                # in Prozentpunkten
D_MIN, D_MAX, DEFAULT_D = 0, 500, 50                              # feste bzw. mittlere (geometrische) Verzögerung in Runden
B_MIN, B_MAX, DEFAULT_B = 1, 250, 50                              # Stapelgröße
T_MIN, T_MAX, T_SCHRITT, DEFAULT_T = 100, 3000, 100, 3000         # live; längere Horizonte stehen als vorgerechnete Tabelle da
SEED_MAX, DEFAULT_SEED = 999999, 2026

LAEUFE = 30                                                        # feste Zahl der Läufe im Live-Experiment

MODI = ("const", "geom", "batch")
MODUS_NAMEN = {"const": "feste Verzögerung D", "geom": "zufällige Verzögerung (geometrisch, Mittel D)", "batch": "Stapel der Größe B"}
DEFAULT_MODUS = 0

VERFAHREN = ("ts", "ucb1v", "ucb1a", "qpmd")
VERFAHREN_NAMEN = {"ts": "Thompson", "ucb1v": "Delayed-UCB1", "ucb1a": "UCB1 mit Voraus-Zählung (eigen)", "qpmd": "QPM-D"}
KURZ = {"ts": "Thompson", "ucb1v": "Delayed-UCB1", "ucb1a": "Voraus (eigen)", "qpmd": "QPM-D"}
DEFAULT_VERFAHREN = 1                                              # Index in VERFAHREN: Delayed-UCB1

# --- vorgerechnete Tabelle (tools/bvz_tabellen.py) ------------------------------------------------------------------------------------------------
TAB_DATEI = "bvz_tabellen.json"
TAB_SEED = 2026
TAB_SEEDS_PRUEF = (777, 1, 12345)                                   # nur die Vergleiche, deren Ergebnis am Seed hängen kann
TAB_LAEUFE = 300
TAB_K = (2, 5, 10, 20)
TAB_CPS = (1000, 3000, 10000, 30000, 100000)                        # Horizonte des großen Rasters
TAB_D_K = (50, 200)                                                # Verzögerungen für das Armzahl-Raster (D = 0 ist die Bezugsgröße)
TAB_D_ALLE = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500)               # K = 5
TAB_B = (1, 2, 5, 10, 25, 50, 100, 250)                            # Stapelgrößen (K = 5, T = 10 000)
TAB_GEOM = (10, 50, 200)
TAB_LUECKEN = (5, 10, 20)
TAB_T_REST = 10000
TAB_T_ANLAUF = 1000
TAB_D_ANLAUF = 200

GLEICHSTAND_TOL = 1e-12                                            # Indexwerte, die sich höchstens so weit unterscheiden, gelten als gleich

# --- Verdikt-Schwellen (Setzungen dieser Demo) ----------------------------------------------------------------------------------------------------
STEIGUNG_PROPORTIONAL = (0.7, 1.3)                                 # Steigung von log Zuschlag gegen log(K-1): „etwa proportional“
T_WAECHST = 1.5                                                    # Zuschlag(T2)/Zuschlag(T1) ab hier „wächst“, unter 1/1,5 „schrumpft“
VERHAELTNIS_MIN_NENNER = 1.0                                       # ein Faktor Zuschlag(T2)/Zuschlag(T1) wird nur gebildet, wenn Zuschlag(T1) mindestens so groß ist
SIGNIFIKANT_SE = 2.0                                               # Abstände ab zwei Standardfehlern gelten als klar

# --- Farben --------------------------------------------------------------------------------------------------------------------------------------
FARBEN = {"ts": "#7048e8", "ucb1v": "#1c7ed6", "ucb1a": "#2b8a3e", "qpmd": "#e8590c"}
COLOR_BESTE = "#2b8a3e"
COLOR_ANDERE = "#adb5bd"
COLOR_OHNE = "#868e96"
COLOR_GRENZE = "#c92a2a"

PRESETS = {
    "Standard: D = 50": {"modus": 0, "k": 5, "luecke": 10, "d": 50, "b": DEFAULT_B, "t": 3000, "seed": DEFAULT_SEED, "verfahren": 1},
    "Große Verzögerung: D = 200": {"modus": 0, "k": 5, "luecke": 10, "d": 200, "b": DEFAULT_B, "t": 3000, "seed": DEFAULT_SEED, "verfahren": 1},
    "Zufällige Verzögerung": {"modus": 1, "k": 5, "luecke": 10, "d": 200, "b": DEFAULT_B, "t": 3000, "seed": DEFAULT_SEED, "verfahren": 1},
    "Stapel: B = 250": {"modus": 2, "k": 5, "luecke": 10, "d": DEFAULT_D, "b": 250, "t": 3000, "seed": DEFAULT_SEED, "verfahren": 1},
    "Anlauf: T = 1000, D = 200": {"modus": 0, "k": 5, "luecke": 10, "d": 200, "b": DEFAULT_B, "t": 1000, "seed": DEFAULT_SEED, "verfahren": 1},
    "Viele Stationen: K = 20": {"modus": 0, "k": 20, "luecke": 10, "d": 50, "b": DEFAULT_B, "t": 3000, "seed": DEFAULT_SEED, "verfahren": 1},
    "Ohne Verzögerung": {"modus": 0, "k": 5, "luecke": 10, "d": 0, "b": DEFAULT_B, "t": 3000, "seed": DEFAULT_SEED, "verfahren": 1},
}
PRESET_HELP = {
    "Standard: D = 50": "Fünf Stationen, die beste liegt 0,1 über den übrigen; die Antwort kommt 50 Runden später.",
    "Große Verzögerung: D = 200": "Dieselbe Welt, die Antwort kommt 200 Runden später.",
    "Zufällige Verzögerung": "Jede Antwort hat eine eigene, geometrisch verteilte Verzögerung mit Mittel 200.",
    "Stapel: B = 250": "Die Antworten kommen gesammelt: erst wenn ein Block von 250 Runden voll ist, sind sie sichtbar.",
    "Anlauf: T = 1000, D = 200": "Die Verzögerung ist ein Fünftel des ganzen Horizonts.",
    "Viele Stationen: K = 20": "Zwanzig Stationen. Bei T = 3000 liegt Delayed-UCB1 auch ohne Verzögerung noch nahe am Regret des gleichverteilten Ziehens.",
    "Ohne Verzögerung": "D = 0: die Antwort kommt sofort, der Zuschlag ist per Definition null.",
}
