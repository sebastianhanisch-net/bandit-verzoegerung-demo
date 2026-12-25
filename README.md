# Spät kommt die Antwort: Bandits mit Verzögerung – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-bandit-verzoegerung-demo.streamlit.app/)**

Siebtes Stück der Reihe „Bandits: Entscheiden, während man lernt“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Die Wurzel ist die Demo [Bandit](https://sebastianhanisch-bandit-demo.streamlit.app/); das Vehikel sind dieselben **Ladestationen** eines Lagerroboters, hier mit verspäteter Rückmeldung. Das Stück steht für sich.

## Warum dieses Problem

Ob eine Station schnell geladen hat, weiß man nicht sofort. Bis die Antwort da ist, muss weiter gewählt werden, ohne die offenen Antworten zu kennen. Die Demo misst, **was diese Verzögerung an zusätzlichem Regret kostet** und woran das hängt: an der Zahl der Stationen, am Verfahren, am Horizont und an der Art der Verzögerung.

Kurz, für Lücke 0,1 und feste Verzögerung *D* = 50 oder 200: **Bei langem Horizont kostet die Verzögerung die UCB-Verfahren einen Zuschlag etwa proportional zur Zahl der schlechteren Stationen; bei kurzem Horizont weit weniger. Thompson zahlt bei langem Horizont weniger als Delayed-UCB1 und QPM-D**, aber nicht in jedem Fall weniger als die eigene Variante, und bei kurzem Horizont nicht immer. Bei größerer Lücke wird der Effekt der Armzahl schon früher sichtbar.

## Modell

* **Welt:** *K* Stationen mit Bernoulli-Erträgen (2 bis 20, Standard 5). Alle haben die Rate 0,4, eine liegt um die **Lücke** (Standard 0,1) darüber; welche, wird je Lauf neu gezogen.
* **Verzögerung:** fest (*D* Runden), zufällig (geometrisch, Mittel *D*) oder in **Stapeln** der Größe *B* (die Antworten der letzten *B* Runden werden an jedem Vielfachen von *B* sichtbar; eigene Lesart).
* **Verfahren:** Thompson (Beta(1,1)), **Delayed-UCB1**, **QPM-D** mit UCB1 als Basis (beide nach Joulani, György und Szepesvári) und eine **eigene Variante** mit Voraus-Zählung: Die Breite der Konfidenzschranke zählt auch die noch offenen Ziehungen, das Mittel nur die eingetroffenen (1,0, solange nichts eingetroffen ist).
* **Maßstab:** der Pseudo-Regret und der **Zuschlag** = Regret mit Verzögerung minus Regret ohne Verzögerung, je Lauf auf denselben Welten und denselben Belohnungsfolgen.
* Die Formeln stehen im Expander **📐 Mathematische Formulierung** der App.

## Methodik

* **Zufall:** zählerbasierte, vektorisierte SplitMix64-Ströme (`bvz_rng.py`); Beta-Werte über die inverse Verteilungsfunktion (SciPy). Gleichstände entscheidet die kleinste Stationsnummer.
* **Zwei Rechenwege:** Abschnitt 1 und 2 der App rechnen live (bis *T* = 3000, 30 Läufe). Die Abschnitte 3 bis 7 benutzen die **vorgerechnete Tabelle** `bvz_tabellen.json` (300 Läufe, Zufalls-Seed 2026, Horizonte bis 100.000 Runden), erzeugt mit `python tools/bvz_tabellen.py`.
* **Vergleiche:** „klar“ heißt mehr als zwei Standardfehler; eine feste Regel dieser Demo, kein Test mit Korrektur für viele Vergleiche. Verdikte der App, Stapel, zufällige Verzögerung und Seed-Prüfung benutzen den Standardfehler der je Lauf gepaarten Differenz. Die Zählungen „Thompson klar weniger oder mehr“ über die Zellen des Armzahlrasters und über *D* = 1 bis 500 setzen ihn dagegen aus den Standardfehlern der beiden Zellen zusammen (ungepaart), weil die Tabelle je Zelle nur Kennzahlen speichert.
* **Weitere Zufalls-Seeds** (777, 1, 12345) nur für die Vergleiche, die am Seed hängen können: zufällige gegen feste Verzögerung und Thompson gegen Delayed-UCB1 bei *D* = 500 und *T* = 1000.
* **Literatur:** Joulani, György, Szepesvári, *Online Learning under Delayed Feedback*, ICML 2013; gelesen in der erweiterten Fassung ([arXiv 1306.0686v2](https://arxiv.org/abs/1306.0686)): Algorithmus 2, Gleichung 6, Satz 6, Satz 7 mit Beweis in Anhang B.1, Lemma 2. Die Sätze 6 und 7 setzen voraus, dass die Belohnungen verschiedener Stationen voneinander unabhängig sind; in der Welt der Demo ist das so. **Abweichung:** Die Quelle verwendet im UCB1-Index von Delayed-UCB1 ln *t*, die Demo ln(*t* − 1), den Logarithmus der Zahl der vorausgegangenen Ziehungen. Satz 7 ist für ln *t* formuliert. Thompson mit Verzögerung, gesammelte Rückmeldung und die eigene Variante sind durch diese Quelle nicht abgedeckt.

## Befunde (gemessen, keine Behauptungen)

Messbasis, wenn nichts anderes steht: die vorgerechnete Tabelle (300 Läufe, Zufalls-Seed 2026), *K* = 5, Lücke 0,1, feste Verzögerung. „Steigung“ ist die Steigung von log(Zuschlag) gegen log(*K* − 1) über *K* = 2, 5, 10, 20; 1 heißt proportional. Alle Zahlen stehen in `tests/test_claims.py`.

### Armzahl (Lücke 0,1)

| *T* | Delayed-UCB1, *D* = 50 / 200 | QPM-D, 50 / 200 | Voraus (eigen), 50 / 200 |
|---|---|---|---|
| 100.000 | 0,93 / 0,97 | 0,98 / 0,96 | 0,90 / 0,91 |
| 30.000 | 0,84 / 0,85 | 0,86 / 0,84 | 0,85 / 0,82 |
| 10.000 | 0,51 / 0,51 | 0,55 / 0,51 | 0,27 / 0,28 |

* Bis *T* = 3000 (der Grenze der Live-Rechnung) ist bei Lücke 0,1 jede bestimmbare Steigung der drei UCB-Verfahren höchstens 0,18: Der Effekt ist dort nicht zu sehen. (`test_armzahl_bei_kurzem_horizont_nicht_zu_sehen`)
* **Bei größerer Lücke ist er auch bei *T* = 3000 zu sehen:** Delayed-UCB1 (300 Läufe, Seed 2026) hat bei Lücke 0,3 die Steigungen 0,88 (*D* = 50) und 0,81 (*D* = 200), bei Lücke 0,2 sind es 0,63 und 0,62. Bei Lücke 0,3 und *D* = 50 ist der Zuschlag 7,5 / 30,0 / 62,2 / 96,9 bei *K* = 2 / 5 / 10 / 20. (`test_bei_groesserer_luecke_ist_der_effekt_schon_bei_t_3000_sichtbar`)
* Delayed-UCB1, *D* = 200, *T* = 100.000, Lücke 0,1: Zuschlag 12,3 / 48,4 / 106,7 / 211,9 bei *K* = 2 / 5 / 10 / 20.
* Bei vielen Stationen und kurzem Horizont liegt UCB1 auch ohne Verzögerung nahe am gleichverteilten Ziehen (Lücke 0,1): *K* = 20, Regret 272 von 285 (*T* = 3000) und 835 von 950 (*T* = 10.000).

### Thompson

| Frage | Befund | Test |
|---|---|---|
| Weniger als Delayed-UCB1 und QPM-D? | Im Armzahlraster (*K* = 2 bis 20, *D* = 50 und 200) bei *T* = 10.000, 30.000 und 100.000 in allen 8 Zellen klar weniger als beide. | `test_thompson_zahlt_bei_langem_horizont_weniger_als_delayed_ucb1_und_qpmd` |
| Auch bei kurzem Horizont? | Nicht immer: bei *T* = 1000, *K* = 5 und *D* = 500 zahlt Thompson in allen vier gerechneten Seeds klar **mehr** als Delayed-UCB1. Über *D* = 1 bis 500 (Seed 2026): 4-mal klar weniger, 1-mal klar mehr, 4-mal nicht klar; diese Zählung hängt am Seed. | `test_thompson_zahlt_bei_sehr_grossem_d_und_kurzem_horizont_in_vier_seeds_klar_mehr`, `test_thompson_gegen_die_eigene_variante_und_bei_kurzem_horizont_gemischt` |
| Auch gegen die eigene Variante? | Nicht durchgehend: im Armzahlraster bei *T* = 10.000 3-mal klar weniger und 5-mal klar mehr; bei *T* = 100.000 dreht es sich: 7-mal klar weniger, 0-mal mehr, 1-mal nicht klar. | `test_thompson_gegen_die_eigene_variante_und_bei_kurzem_horizont_gemischt`, `test_thompson_gegen_die_eigene_variante_bei_hunderttausend` |
| Wächst sein Zuschlag mit dem Horizont? | Bei *T* = 100.000 ist er in allen 8 Zellen kleiner als bei 10.000. *K* = 5, *D* = 200: 12,3, 13,0, 8,6, 5,0, 2,5 bei *T* = 1000 bis 100.000. Steigung in *K* bei *D* = 200 nur 0,33; bei *D* = 50 nicht bestimmbar. | `test_thompson_zuschlag_schrumpft_zwischen_zehntausend_und_hunderttausend` |
| Und der Gesamt-Regret? | In jeder Zelle der Tabelle kleiner als der von Delayed-UCB1. | `test_thompson_hat_in_jeder_zelle_weniger_gesamt_regret_als_delayed_ucb1` |

### Horizont, Verzögerung, Anlauf

| Frage | Befund | Test |
|---|---|---|
| Ist der Zuschlag eine feste Zahl? | Nein. Zuschlag(100.000) / Zuschlag(1000) bei *D* = 50 / 100 / 200: Delayed-UCB1 5,47 / 3,92 / 3,04; QPM-D 3,93 / 3,31 / 2,75. Die eigene Variante wächst von unter 1 bei *T* = 1000 auf 6,5 / 8,2 / 9,0 bei *T* = 100.000 (ein Faktor gegenüber so kleinen Werten wäre nicht belastbar). Auch von 10.000 auf 100.000 wächst der Zuschlag noch (Delayed-UCB1 1,49 / 1,32 / 1,26; QPM-D je 1,23). | `test_zuschlag_waechst_mit_dem_horizont`, `test_voraus_nur_absolute_werte`, `test_zuschlag_waechst_auch_noch_von_zehntausend_auf_hunderttausend` |
| Wie nah an *D* · ΣΔ? | *T* = 100.000, *K* = 2 bis 20, *D* = 50 / 200: Delayed-UCB1 83 bis 102 % / 56 bis 61 %; QPM-D 54 bis 58 % / 50 bis 56 %; Voraus 30 bis 41 % / 10 bis 13 %. | `test_anteil_an_d_mal_summe_delta` |
| Ist *D* · ΣΔ eine Grenze? | Für **QPM-D** ja: Bei fester Verzögerung sind höchstens *D* Antworten je Station offen (*G*\* ≤ *D*), also ist nach Satz 6 der **erwartete** Zuschlag höchstens *D* · ΣΔ (gemessen höchstens das 0,60-Fache). Für Delayed-UCB1 nein: Satz 7 vergleicht nicht mit dem Regret ohne Verzögerung, und bei *D* = 1, *T* = 30.000 liegt der Zuschlag beim gut Doppelten (Seed 2026: 2,74). Für Thompson und die eigene Variante gibt es hier keine Schranke. | `test_qpmd_haelt_die_schranke_aus_satz_6_mit_g_hoechstens_d`, `test_delayed_ucb1_uebertrifft_d_mal_summe_delta_bei_kleinem_d` |
| Wie wächst er mit *D*? | Steigung in *D* (10 bis 200), *T* = 100.000: Delayed-UCB1 0,69, QPM-D 0,97, Voraus 0,35. Für Thompson nicht bestimmbar (kleine Werte nicht klar über null). | `test_steigung_gegen_die_verzoegerung`, `test_thompson_steigung_gegen_d_nicht_bestimmbar_bei_langem_horizont` |
| Und wenn die Verzögerung ein Fünftel des Horizonts ist (*T* = 1000, *D* = 200, *K* = 5)? | Delayed-UCB1 und QPM-D kommen nicht über das gleichverteilte Ziehen hinaus: **Gesamt-Regret** 80,0 (je Lauf 79,9 bis 80,4), jede Station wird 196- bis 201-mal gezogen. Dass *D* · ΣΔ ebenfalls 80 ist, folgt aus *T* = *K* · *D* und gilt nicht allgemein: bei *K* = 10 sind es 89,9 gegen 180, bei *T* = 2000 (*K* = 5) 132,8 gegen 80. Der Zuschlag ist 15,9. Die kleinste Stationsnummer bei Gleichstand prägt das: mit zufälligem Bruch 76,2 ± 0,3 (Seed 2026). Thompson 51,0, Voraus 64,8 (Zuschlag 0,7). | `test_anlauf`, `test_anlauf_gleichheit_gilt_nicht_allgemein` |

### Stapel, zufällige Verzögerung, Lücke (*K* = 5, *T* = 10.000)

| Verfahren | Stapel *B* = 250 | fest *D* = 249 / 125 | zufällig, Mittel 200 | fest 200 |
|---|---|---|---|---|
| Delayed-UCB1 | 44,6 | 46,5 / 25,5 | 17,3 | 38,3 |
| QPM-D | 40,1 | 42,3 / 23,2 | 14,6 | 35,7 |
| Thompson | 5,4 | 11,1 / 4,9 | 8,0 | 8,6 |
| Voraus (eigen) | 1,9 | 5,3 / 4,9 | 4,8 | 5,1 |

* **Stapel** (gepaart, Schwelle zwei Standardfehler): Bei *B* = 25 bis 250 liegen Delayed-UCB1 und QPM-D näher am Wert für *D* = *B* − 1 als an dem für *D* = *B*//2, die eigene Variante unter beiden; Thompson liegt bei *B* = 50 bis 250 näher an der halben Größe. Bei kleinem *B* sind manche Fälle nicht unterscheidbar. (`test_stapel_250`, `test_stapel_lage_je_verfahren`)
* **Zufällige gegen feste Verzögerung** (gleiches Mittel 10, 50, 200; gepaart): Bei Delayed-UCB1 und QPM-D ist die zufällige klar billiger, in allen vier gerechneten Seeds. Bei Thompson und der eigenen Variante ist der Unterschied höchstens rund 1,1 und je nach Seed und Mittel mal klar, mal nicht (Zahl der klaren Seeds von 4 bei Mittel 10 / 50 / 200: Thompson 0 / 0 / 2, Voraus 3 / 0 / 0). (`test_zufaellige_verzoegerung_ueber_vier_seeds_gepaart`)
* Größte Zahl gleichzeitig offener Antworten, **im Mittel** über die 300 Läufe, bei Mittel 10 / 50 / 200: 18,9 / 67,1 / 228,9; Schranke aus Lemma 2 (für den Erwartungswert): 48,6 / 112,3 / 305,3. (`test_lemma_2`)
* Lücke 0,05 / 0,1 / 0,2 bei *D* = 200: Delayed-UCB1 11,9 / 38,3 / 79,2; Thompson 5,4 / 8,6 / 18,2; Voraus 2,3 / 5,1 / 4,4 (wächst bis Lücke 0,1 und fällt dann leicht). (`test_luecke`)
* Die Aussage von Satz 6 (Zuschlag von QPM-D höchstens Σ Δ · *G*\*) wird in keiner Zelle um mehr als zwei Standardfehler verfehlt. Gemessen ist der Regret ohne Verzögerung in denselben Welten, der Satz spricht über Erwartungswerte. (`test_satz_6_in_keiner_zelle_verletzt`)

## Ehrliche Grenzen

* **Eine Instanzfamilie:** eine Station um die Lücke besser, alle anderen gleich; *K* bis 20; *T* bis 100.000 im Raster; die Tabelle rechnet Stapel, zufällige Verzögerung und den Lückenvergleich nur bei *T* = 10.000 und *K* = 5. Bei *T* = 3000 ist zusätzlich Delayed-UCB1 für die Lücken 0,2 und 0,3 über alle vier Armzahlen gerechnet (Befunde oben, die Tests rechnen es neu).
* **Ein Zufalls-Seed** für die Tabelle (2026). Weitere Seeds nur für zufällige gegen feste Verzögerung und Thompson bei *D* = 500, *T* = 1000.
* **„Etwa proportional“** ist eine Steigung über vier Armzahlen bei festen Horizonten, keine Aussage für *T* gegen unendlich.
* **Die Verzögerung hängt nicht von der Wahl ab;** verlorene oder anonyme Antworten und eine Welt, die sich ändert, sind nicht untersucht.
* **Gleichstandsbruch:** Die kleinste Stationsnummer prägt den Anfang jedes Laufs (siehe Anlauf).
* **Eigene Entwürfe** (Voraus-Zählung, Stapel-Lesart) haben hier keinen Satz. Für Thompson wird keine Schranke behauptet.

## Verifikation

Die Suite hat 182 Tests (`pytest --collect-only -q tests`), alle bestanden auf Windows mit Python 3.14; die Suite läuft außerdem in der Linux-CI (Python 3.12).

* **Handrechnung** (`tests/test_algorithm.py`): zwei Stationen ohne Zufall, *D* = 2: Delayed-UCB1 und QPM-D Regret 3 gegen 2 ohne Verzögerung; die Ankunftsregel; SplitMix64.
* **Orakel** (`tests/test_oracle_verzoegerung.py`): eine einfache skalare Fassung aller Verfahren und Verzögerungsarten wählt Zug für Zug dieselben Stationen wie die vektorisierte; Satz 6, Satz 7 und Lemma 2 als Eigenschaften.
* **Zahlen der README und der App** (`tests/test_claims.py`): aus der Tabelle, dazu neu gerechnete Stichproben einzelner Zellen. Die langen Horizonte rechnet die Suite nicht neu.
* **Oberfläche:** AppTest (Buttons, Regler an Minimum und Maximum, Presets, Modi), Verdikte, Layout, Footer, Laufzeit-Importe.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.streamlit/config.toml` | Streamlit-Einstellungen |
| `app.py` | Streamlit-App |
| `bvz_constants.py` | Regler-Grenzen, feste Annahmen, Verfahren, Presets, Verdikt-Schwellen |
| `bvz_rng.py` | Zufallsquelle SplitMix64 (vektorisiert) |
| `bvz_vehicle.py` | Welten und grobe Vergleichszahlen |
| `bvz_algorithms.py` | Thompson, Delayed-UCB1, Voraus-Zählung, QPM-D und die drei Verzögerungsarten |
| `bvz_tables.py` | Zugriff auf die Tabelle und abgeleitete Größen |
| `bvz_evaluation.py` | Einstellungen, Experimente, Verdikttexte |
| `bvz_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `bvz_layout.py` | Fester Kopf (Stylesheet) |
| `bvz_presets.py` | Permalink, Presets, Zufalls-Seed-Button |
| `bvz_tabellen.json` | Vorgerechnete Tabelle |
| `tools/bvz_tabellen.py` | Erzeugt die Tabelle neu |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit, dazu pytest |
| `tests/` | Handrechnung, Orakel, Verdikte, Zahlen der README, Layout, AppTest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **Verzögerung, die von der gewählten Station abhängt,** und verlorene Antworten.
* **Thompson mit Verzögerung in der Theorie:** hier nur gemessen.
* **Live-Rechnung langer Horizonte:** dafür steht die Tabelle.
* **PDF-Export:** nicht vorhanden.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Die Tabelle neu erzeugen (parallel; mit 12 Prozessen zuletzt rund 43 Minuten): `python tools/bvz_tabellen.py`.

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und SciPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
