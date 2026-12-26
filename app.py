"""Spät kommt die Antwort: Bandits mit verzögerter Rückmeldung - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Siebtes Stück der Reihe „Bandits: Entscheiden, während man lernt“. K Ladestationen, deren Antwort (kurze oder lange Ladezeit) erst D Runden später eintrifft: wie viel zusätzlichen Regret
kostet das Thompson, Delayed-UCB1, QPM-D und eine eigene Variante mit Voraus-Zählung?

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import bvz_constants as C
import bvz_evaluation as ev
import bvz_tables as T
import bvz_vehicle as V
import bvz_visualization as Vis
from bvz_layout import dunkles_design, kopf_css
from bvz_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    merke,
    randomize_seed,
    seed_widget,
    sidebar_presets,
    sync_query_params,
    wert,
)

st.set_page_config(page_title="Spät kommt die Antwort (Bandits) – Sebastian Hanisch", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=24)
def _experiment(e):
    return ev.experiment(e)


@st.cache_resource(show_spinner=False, max_entries=24)
def _einzellauf(verfahren, e):
    return ev.einzellauf(verfahren, e)


z = ev.zahl

# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in bvz_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("⏳ Spät kommt die Antwort: Bandits mit Verzögerung")
st.markdown(
    """
Ein Lagerroboter wählt in jeder Runde eine **Ladestation**. Ob sie schnell geladen hat, erfährt er nicht sofort, sondern erst **D Runden später**: In der Zwischenzeit muss er weiter wählen,
ohne die offenen Antworten zu kennen. Die Kernfrage: **Was kostet diese Verzögerung an zusätzlichem Regret**, und hängt das an der Zahl der Stationen, am Verfahren und am Horizont?
Dies ist das siebte Stück einer Reihe zum **Bandit-Problem** (Entscheiden, während man lernt); die Wurzel ist die Demo „Bandit“.

Weiter unten: **ein Lauf** mit den offenen Antworten, der **Zuschlag im Experiment**, die **vorgerechneten Raster** zu Armzahl, Horizont und Verzögerung, der **Anlauf**, **Stapel und zufällige
Verzögerung**, ein **🧮 Beispiel von Hand**, **🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/spaete-antwort-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Lagerroboter wählt immer wieder eine **Ladestation** und erfährt erst viele Ladungen später, ob sie schnell geladen hat. Bis dahin wählt er mit altem Wissen weiter. Das kostet zusätzlich, denn eine schlechtere Station kann er mehrmals wählen, bevor er die Antworten von dort kennt.

Liegt die beste Station nur wenig vorn, wächst dieser **Zuschlag** bei Verfahren mit Bonus für wenig Erprobtes in den Rechnungen bei langen Läufen etwa mit der Zahl der schlechteren Stationen, bei kurzen weit weniger. Ein Verfahren, das nach Erfolgsaussicht würfelt, zahlt bei langen Läufen oft weniger, aber nicht in jedem Fall. Die Demo lässt die Verfahren auf denselben erfundenen Stationen antreten.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/spaete-antwort-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So ist die Demo aufgebaut", expanded=True):
    st.markdown(
        """
1. **Die Welt:** K Stationen liefern Belohnung 1 (kurze Ladezeit) oder 0. Alle haben die Rate 0,4, eine liegt um die **Lücke** darüber; welche, wird je Lauf neu gezogen.
2. **Die Verzögerung:** fest (D Runden), zufällig (geometrisch, Mittel D) oder in **Stapeln** der Größe B (Antworten erst, wenn ein Block voll ist).
3. **Die Verfahren:** **Thompson**, **Delayed-UCB1** (Konfidenzschranke aus den eingetroffenen Antworten), **QPM-D** (reicht die Antworten der Reihe nach an UCB1 weiter) und eine
   **eigene Variante**, deren Breite auch die noch offenen Ziehungen zählt.
4. **Der Maßstab:** der **Zuschlag** = Regret mit Verzögerung − Regret ohne Verzögerung, auf denselben Welten und denselben Belohnungsfolgen.

Abschnitt 1 und 2 rechnen live (bis T = 3000, 30 Läufe). Die Abschnitte 3 bis 7 benutzen eine **vorgerechnete Tabelle** (300 Läufe, Zufalls-Seed 2026, Horizonte bis 100.000 Runden).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⏳ Rückmeldung")
    modus_index = st.radio("Art der Verzögerung", options=list(range(len(C.MODI))), format_func=lambda i: C.MODUS_NAMEN[C.MODI[i]], key="modus_radio",
                           help="Fest: jede Antwort kommt D Runden später. Zufällig: jede Antwort hat eine eigene, geometrisch verteilte Verzögerung mit Mittel D. Stapel: Antworten erst, wenn ein Block von B Runden voll ist.")
    modus = C.MODI[modus_index]
    if modus == "batch":
        seed_widget("b_slider")
        B = st.slider("Stapelgröße B", *bounds("b_slider"), key="b_slider", help="Alle B Runden werden die Antworten der letzten B Runden sichtbar. B = 1 heißt: sofort.")
        merke("b_slider", B)
        D = wert("d_slider")
    else:
        seed_widget("d_slider")
        D = st.slider("Verzögerung D" if modus == "const" else "mittlere Verzögerung D", *bounds("d_slider"), key="d_slider",
                      help="In Runden. D = 0: die Antwort ist in der nächsten Runde da (keine Verzögerung).")
        merke("d_slider", D)
        B = wert("b_slider")
    st.header("🎰 Stationen")
    K = st.slider("Zahl der Stationen K", *bounds("k_slider"), key="k_slider", help="Bei Lücke 0,1 zeigt sich der Effekt der Armzahl bei T ≤ 3000 (live) nicht, dafür steht die Tabelle in Abschnitt 3; bei Lücke 0,3 ist er auch live zu sehen.")
    luecke_pp = st.slider("Lücke der besten Station (Prozentpunkte)", *bounds("luecke_slider"), key="luecke_slider", help="Die beste Station hat die Rate 0,4 + Lücke, alle anderen 0,4.")
    st.header("🔢 Rechnung")
    verfahren_index = st.selectbox("Verfahren für den Einzellauf", options=list(range(len(C.VERFAHREN))), format_func=lambda i: C.VERFAHREN_NAMEN[C.VERFAHREN[i]], key="verfahren_select",
                                   help="Nur Abschnitt 1 zeigt ein einzelnes Verfahren; das Experiment in Abschnitt 2 rechnet immer alle vier.")
    horizont = st.slider("Runden T (live)", *bounds("t_slider"), step=C.T_SCHRITT, key="t_slider", help="Länge der Läufe in Abschnitt 1 und 2. Längere Horizonte stehen in der vorgerechneten Tabelle.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neue Welten", width="stretch", on_click=randomize_seed)

sync_query_params({"modus_radio": int(modus_index), "d_slider": int(D), "b_slider": int(B), "k_slider": int(K), "luecke_slider": int(luecke_pp),
                   "verfahren_select": int(verfahren_index), "t_slider": int(horizont), "seed_input": int(seed)})

e = ev.Einstellungen(modus, int(K), int(luecke_pp), int(D), int(B), int(horizont), int(seed))
verfahren = C.VERFAHREN[verfahren_index]
name = C.KURZ[verfahren]

# --- 1. Ein Lauf ---------------------------------------------------------------------------------------------------------------------------------

st.markdown(f"## 1️⃣ Ein Lauf: {name} {ev.bei_beschreibung(e)}")
with st.spinner("Rechne den Lauf …"):
    theta, mit, ohne = _einzellauf(verfahren, e)
rd, r0 = float(mit["cp"][e.T]["regret"][0]), float(ohne["cp"][e.T]["regret"][0])
beste = int(np.argmax(theta))
m1, m2, m3, m4 = st.columns(4)
m1.metric("Regret mit Verzögerung", z(rd))
m2.metric("Regret ohne Verzögerung", z(r0), delta="dieselben Belohnungsfolgen", delta_color="off")
m3.metric("Zuschlag", z(rd - r0), delta="dieser eine Lauf", delta_color="off")
m4.metric("Meiste offene Antworten", f"{int(mit['cp'][e.T]['gtot'][0])}", delta="gleichzeitig", delta_color="off")
kind, text = ev.verdikt_einzellauf(name, rd, r0, e)
getattr(st, kind)(text)
st.markdown(f"**Offene Antworten** (beste Station dieses Laufs: Station {beste + 1})")
st.plotly_chart(Vis.build_fehlend(mit["fehlend"]), width="stretch", key="fehlend")
st.markdown("**Gewählte Stationen** (mit Verzögerung)")
st.plotly_chart(Vis.build_arme(mit["arme"], beste), width="stretch", key="arme")
st.markdown("**Regret bis zur Runde, mit und ohne Verzögerung**")
st.plotly_chart(Vis.build_regret(mit["regret_pfad"], ohne["regret_pfad"]), width="stretch", key="regret")
st.caption("Regret ist hier Pseudo-Regret: in jeder Runde die Lücke, falls nicht die beste Station gewählt wurde. Beide Läufe ziehen aus denselben Belohnungsfolgen (die n-te Ziehung einer Station liefert in beiden dasselbe).")

st.markdown("---")

# --- 2. Experiment -------------------------------------------------------------------------------------------------------------------------------

st.subheader(f"🔬 Experiment: Wie hoch ist der Zuschlag? ({C.LAEUFE} Läufe)")
st.caption(f"{C.LAEUFE} Welten mit den Einstellungen der Seitenleiste ({ev.beschreibung(e)}, K = {e.K}, Lücke {z(e.luecke, 2)}, T = {e.T}, Zufalls-Seed {e.seed}). "
           "Σ Δ · G* ist gemessen: je Station die größte Zahl gleichzeitig offener Antworten, mal ihre Lücke, summiert.")
with st.spinner("Rechne das Experiment …"):
    erg = _experiment(e)
grobe = V.grobe_schranke(e.modus, e.D, e.B, e.K, e.luecke)
zeilen = []
for v in C.VERFAHREN:
    werte = erg[v]
    mz, sz = ev.mittel_se(werte["z"])
    dg = float(werte["sumdg"].mean())
    zeilen.append({
        "Verfahren": C.KURZ[v],
        "Regret ohne": z(float(werte["r0"].mean())),
        "Regret mit": z(float(werte["rd"].mean())),
        "Zuschlag": f"{z(mz)} ± {z(sz)}",
        "Σ Δ · G* (gemessen)": z(dg),
        "Zuschlag / Σ Δ · G*": "–" if dg <= 0 else z(mz / dg, 2),
    })
st.dataframe(zeilen, hide_index=True, width="stretch")
grob_name = "(B − 1) · Σ Δ" if e.modus == "batch" else "D · Σ Δ"
st.plotly_chart(Vis.build_zuschlag_balken([C.KURZ[v] for v in C.VERFAHREN], [ev.mittel_se(erg[v]["z"])[0] for v in C.VERFAHREN], [ev.mittel_se(erg[v]["z"])[1] for v in C.VERFAHREN],
                                          [C.FARBEN[v] for v in C.VERFAHREN], grobe, grob_name), width="stretch", key="balken")
if e.ohne_verzoegerung:
    st.caption("Ohne Verzögerung (D = 0 bzw. B = 1) ist der Zuschlag bei allen Verfahren null.")
elif e.modus == "geom":
    st.caption("Bei zufälliger Verzögerung gibt es kein festes D, die grobe Zahl D · Σ Δ entfällt.")
elif e.modus == "const":
    st.caption(f"D · Σ Δ = {z(grobe)} (gestrichelt): jede der K − 1 schlechteren Stationen hätte dafür höchstens {e.D} offene Antworten. "
               "Für QPM-D ist das nach Satz 6 (mit G* ≤ D) eine grobe Schranke an den **erwarteten** Zuschlag; für Delayed-UCB1, Thompson und die eigene Variante nicht (siehe 📐).")
else:
    st.caption(f"(B − 1) · Σ Δ = {z(grobe)} (gestrichelt): höchstens B − 1 = {e.B - 1} Antworten fehlen je Station. Eine grobe Vergleichszahl; ein Satz der Quelle für Stapel steht hier nicht.")
kind, text = ev.verdikt_experiment(erg, e)
getattr(st, kind)(text)
st.info(ev.hinweis_armzahl())

st.markdown("---")

# --- 3. Armzahl (Tabelle) ------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Langer Horizont: Wächst der Zuschlag mit der Armzahl?")
st.caption(f"Vorgerechnete Tabelle: {C.TAB_LAEUFE} Läufe, Lücke 0,1, feste Verzögerung, Zufalls-Seed {C.TAB_SEED}. Unabhängig von der Seitenleiste.")
c1, c2 = st.columns(2)
with c1:
    tab_v = st.radio("Verfahren", options=list(C.VERFAHREN), format_func=lambda v: C.KURZ[v], index=1, key="tab_verfahren", horizontal=True)
with c2:
    tab_d = st.radio("Verzögerung D", options=list(C.TAB_D_K), key="tab_d", horizontal=True)
st.plotly_chart(Vis.build_armzahl(tab_v, tab_d), width="stretch", key="armzahl")

zeilen = []
for t in C.TAB_CPS:
    zeile = {"T": z(t, 0)}
    for v in C.VERFAHREN:
        s = T.armzahl_steigung(v, tab_d, t)
        zeile[C.KURZ[v]] = "–" if s is None else z(s, 2)
    zeilen.append(zeile)
st.markdown(f"**Steigung von log(Zuschlag) gegen log(K − 1) bei D = {tab_d}** (1 = proportional zur Zahl der schlechteren Stationen; „–“: mindestens eine Armzahl nicht klar über null)")
st.dataframe(zeilen, hide_index=True, width="stretch")
kind, text = ev.verdikt_armzahl(tab_v, tab_d, C.TAB_CPS[-1])
getattr(st, kind)(text)
kind, text = ev.verdikt_armzahl(tab_v, tab_d, C.TAB_T_REST)
getattr(st, kind)(text)

st.markdown("**Warum ist die Kurve bei kurzem Horizont flach?** Regret *ohne* Verzögerung gegen gleichverteiltes Ziehen (das Verfahren, das nichts lernt):")
zeilen = []
for t in C.TAB_CPS:
    zeile = {"T": z(t, 0)}
    for K_ in C.TAB_K:
        r = T.zelle("ucb1v", K_, wert=0, t=t)["r"]
        zeile[f"K = {K_}"] = f"{z(r, 0)} von {z(T.gleichverteilt_regret(K_, t), 0)}"
    zeilen.append(zeile)
st.dataframe(zeilen, hide_index=True, width="stretch")
st.caption("Je Zelle: Regret von Delayed-UCB1 ohne Verzögerung (= UCB1) „von“ Regret beim gleichverteilten Ziehen (Lücke 0,1). Bei großem K und kurzem T liegt UCB1 kaum darunter: Es trennt die Stationen noch nicht.")

st.markdown("---")

# --- 4. Horizont ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wächst der Zuschlag mit dem Horizont?")
st.caption(f"Vorgerechnete Tabelle, K = 5, Lücke 0,1, {C.TAB_LAEUFE} Läufe. Verfahren wie oben gewählt ({C.KURZ[tab_v]}).")
st.plotly_chart(Vis.build_horizont(tab_v), width="stretch", key="horizont")
zeilen = []
for v in C.VERFAHREN:
    for t1, t2 in ((1000, 30000), (1000, 100000)):
        zeile = {"Verfahren": C.KURZ[v], "Verhältnis": f"Zuschlag(T = {z(t2, 0)}) / Zuschlag(T = {z(t1, 0)})"}
        for D_ in (50, 100, 200):
            r = T.t_verhaeltnis(v, D_, t1, t2)
            zeile[f"D = {D_}"] = "–" if r is None else z(r, 2)
        zeilen.append(zeile)
st.dataframe(zeilen, hide_index=True, width="stretch")
kind, text = ev.verdikt_horizont(tab_v, tab_d)
getattr(st, kind)(text)

st.markdown("---")

# --- 5. Verzögerung und D · Σ Δ ----------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wie nah kommt der Zuschlag an D · Σ Δ?")
st.caption("D · Σ Δ ist eine grobe Zahl: so viel entstünde, wenn jede schlechtere Station während der Wartezeit D Ziehungen mehr bekäme. Für **QPM-D** ist sie nach Satz 6 (mit G* ≤ D) eine Schranke an den **erwarteten** Zuschlag. Für **Delayed-UCB1** nicht: Satz 7 vergleicht nicht mit dem Regret ohne Verzögerung. Für Thompson und die eigene Variante gibt es hier keine.")
tab_t = st.radio("Horizont der Tabelle", options=list(C.TAB_CPS), format_func=lambda t: z(t, 0), index=len(C.TAB_CPS) - 1, key="tab_t", horizontal=True)
st.plotly_chart(Vis.build_d_kurve(tab_t), width="stretch", key="dkurve")
zeilen = []
for v in C.VERFAHREN:
    zeile = {"Verfahren": C.KURZ[v]}
    for D_ in C.TAB_D_K:
        a = [T.anteil(v, K_, D_, tab_t) for K_ in C.TAB_K]
        zeile[f"D = {D_}, K = 2 bis 20"] = f"{ev.prozent(min(a))} bis {ev.prozent(max(a))}"
    v_max, d_max = T.groesstes_verhaeltnis_zur_groben_schranke(v, tab_t)
    zeile["größter Anteil bei K = 5"] = f"{z(v_max, 2)}-fach (bei D = {d_max})"
    s = T.d_steigung(v, tab_t)
    zeile["Steigung gegen D (10 bis 200)"] = "–" if s is None else z(s, 2)
    zeilen.append(zeile)
st.dataframe(zeilen, hide_index=True, width="stretch")
st.caption("„Anteil“ = Zuschlag / (D · Σ Δ). Ein Anteil über 1 kommt bei kleinem D vor (nicht bei QPM-D) und widerspricht Satz 7 nicht (seine Schranke besteht aus Termen mit 8 ln T / Δ und Σ Δ · G*, er vergleicht nicht mit dem Regret ohne Verzögerung). "
           "Die Steigung gegen D ist 1, wenn sich der Zuschlag bei doppelter Verzögerung verdoppelt; „–“: nicht alle fünf Werte (D = 10, 20, 50, 100, 200) liegen klar über null.")

st.markdown("---")

# --- 6. Anlauf -----------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Anlauf: die Antworten brauchen ein Fünftel des Horizonts")
st.caption(f"Vorgerechnete Tabelle: T = {z(C.TAB_T_ANLAUF, 0)}, D = {C.TAB_D_ANLAUF}, K = 5, Lücke 0,1, {C.TAB_LAEUFE} Läufe. Bis Runde {C.TAB_D_ANLAUF} liegt noch keine Antwort vor.")
anlauf = {v: T.zelle(v, wert=C.TAB_D_ANLAUF, tmax=C.TAB_T_ANLAUF) for v in C.VERFAHREN}
grobe_anlauf = C.TAB_D_ANLAUF * V.summe_luecken(5, 0.1)
zeilen = [{"Verfahren": C.KURZ[v], "Gesamt-Regret": f"{z(anlauf[v]['r'])} ± {z(anlauf[v]['rse'])}", "Zuschlag": f"{z(anlauf[v]['z'])} ± {z(anlauf[v]['zse'])}",
           "kleinster bis größter Regret je Lauf": f"{z(anlauf[v]['min'])} bis {z(anlauf[v]['max'])}", "Σ Δ · G*": z(anlauf[v]["dg"])} for v in C.VERFAHREN]
st.dataframe(zeilen, hide_index=True, width="stretch")
kind, text = ev.verdikt_anlauf(anlauf, grobe_anlauf, T.gleichverteilt_regret(5, C.TAB_T_ANLAUF))
getattr(st, kind)(text)
zufall = T.zelle("ucb1v", wert=C.TAB_D_ANLAUF, tie="random", tmax=C.TAB_T_ANLAUF)
st.caption(f"Das hängt am **Gleichstandsbruch**: Ohne eingetroffene Antwort sind alle Stationen +∞, und Delayed-UCB1 nimmt hier die kleinste Nummer. Mit zufälligem Bruch ist der Gesamt-Regret "
           f"{z(zufall['r'])} ± {z(zufall['rse'])} statt {z(anlauf['ucb1v']['r'])} ± {z(anlauf['ucb1v']['rse'])}.")

st.markdown("---")

# --- 7. Stapel, Zufallsverzögerung, Lücke --------------------------------------------------------------------------------------------------------

st.subheader("🔬 Stapel, zufällige Verzögerung und Lücke")
st.caption(f"Vorgerechnete Tabelle: K = 5, T = {z(C.TAB_T_REST, 0)}, {C.TAB_LAEUFE} Läufe.")
c1, c2 = st.columns(2)
with c1:
    tab_b = st.selectbox("Stapelgröße B", options=[b for b in C.TAB_B if b > 2], index=len(C.TAB_B) - 3, key="tab_b")
with c2:
    tab_md = st.selectbox("mittlere Verzögerung (zufällig)", options=list(C.TAB_GEOM), index=len(C.TAB_GEOM) - 1, key="tab_md")

stapel = {v: (T.zelle(v, wert=tab_b // 2, tmax=C.TAB_T_REST)["z"], T.zelle(v, wert=tab_b - 1, tmax=C.TAB_T_REST)["z"], T.zelle(v, modus="batch", wert=tab_b, tmax=C.TAB_T_REST))
          for v in C.VERFAHREN}
kind, text = ev.verdikt_stapel(stapel, tab_b)
getattr(st, kind)(text)
geom = {}
for v in C.VERFAHREN:
    g = T.zelle(v, modus="geom", wert=tab_md, tmax=C.TAB_T_REST)
    geom[v] = (g["z"], T.zelle(v, wert=tab_md, tmax=C.TAB_T_REST)["z"], g["d"], g["dse"])
kind, text = ev.verdikt_geom(geom, tab_md, T.seed_zaehlung(tab_md))
getattr(st, kind)(text)
zeilen = []
for v in C.VERFAHREN:
    g = T.zelle(v, modus="geom", wert=tab_md, tmax=C.TAB_T_REST)
    zeilen.append({"Verfahren": C.KURZ[v], f"Zuschlag zufällig (Mittel {tab_md})": f"{z(g['z'])} ± {z(g['zse'])}",
                   f"Zuschlag fest (D = {tab_md})": f"{z(T.zelle(v, wert=tab_md, tmax=C.TAB_T_REST)['z'])}",
                   "meiste offene Antworten (zufällig, im Mittel)": f"{z(g['g'])} (Lemma 2 höchstens {z(V.lemma2_schranke(tab_md, C.TAB_T_REST))})"})
st.dataframe(zeilen, hide_index=True, width="stretch")
zeilen = []
for D_ in C.TAB_D_K:
    for luecke in C.TAB_LUECKEN:
        zeile = {"D": D_, "Lücke": z(luecke / 100, 2)}
        for v in C.VERFAHREN:
            c = T.zelle(v, luecke_pp=luecke, wert=D_, tmax=C.TAB_T_REST)
            zeile[C.KURZ[v]] = f"{z(c['z'])} ± {z(c['zse'])}"
        zeilen.append(zeile)
st.markdown("**Zuschlag je Lücke**")
st.dataframe(zeilen, hide_index=True, width="stretch")

st.markdown("---")

# --- Von Hand ------------------------------------------------------------------------------------------------------------------------------------

with st.expander("🧮 Beispiel von Hand: zwei Stationen, keine Zufälle"):
    st.markdown(
        """
Zwei Stationen: **1** liefert immer 0, **2** immer 1. Delayed-UCB1, D = 2, T = 8 Runden. Der Index einer Station ist Mittel + √(2 ln t / S), t = Zahl der bisherigen Runden, S = Zahl der eingetroffenen Antworten; ohne Antwort +∞, Gleichstand: die kleinere Nummer.

| Runde | eingetroffen (Station 1 / 2) | Index 1 | Index 2 | Wahl |
|---|---|---|---|---|
| 1 bis 3 | 0 / 0 | +∞ | +∞ | 1 |
| 4 | 1 / 0 | 0 + √(2 ln 3) = 1,482 | +∞ | 2 |
| 5 | 2 / 0 | √(2 ln 4 / 2) = 1,177 | +∞ | 2 |
| 6 | 3 / 0 | √(2 ln 5 / 3) = 1,036 | +∞ | 2 |
| 7 | 3 / 1 | √(2 ln 6 / 3) = 1,093 | 1 + √(2 ln 6) = 2,893 | 2 |
| 8 | 3 / 2 | √(2 ln 7 / 3) = 1,139 | 1 + √(2 ln 7 / 2) = 2,395 | 2 |

Gewählt: 1 1 1 2 2 2 2 2, **Regret 3**; höchstens zwei Antworten sind gleichzeitig offen. Ohne Verzögerung wählt dasselbe Verfahren 1 2 2 2 2 2 1 2, **Regret 2**. Der Zuschlag ist 1.
QPM-D wählt hier dieselben Folgen. Die eigene Variante mit Voraus-Zählung wählt bei D = 2 die Folge 1 2 1 2 2 2 2 2 (Regret 2).
Der Test `tests/test_algorithm.py` rechnet die Tabelle nach.
        """
    )

# --- Nicht verwechseln / Grenzen ----------------------------------------------------------------------------------------------------------------------

st.markdown("**🧭 Nicht verwechseln mit:** der Demo [Bandit statt A/B-Test](https://sebastianhanisch-bandit-vs-ab-demo.streamlit.app/). Dort geht es um ein Normalmodell, Runden mit mehreren Fenstern und um die **Gültigkeit eines Tests**; "
            "hier um Bernoulli-Stationen und den **Regret gegen die Verzögerung**.")

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Die Verzögerung hängt nicht von der Wahl ab** | Hängt sie von der Station ab (langsame Stationen antworten später), ist hier nichts gemessen. |
| **Eine Instanzfamilie** | Eine Station um die Lücke besser, alle anderen gleich; K bis 20. Die vorgerechnete Tabelle variiert Armzahl und Horizont (bis T = 100.000) nur bei Lücke 0,1 und rechnet Stapel, zufällige Verzögerung und den Lückenvergleich nur bei T = 10.000 und K = 5. Live lässt sich die Lücke bis T = 3000 frei wählen. |
| **Jede Antwort kommt an** | Verlorene oder anonyme Antworten (man weiß nicht, zu welcher Wahl sie gehören) sind nicht untersucht. |
| **Stationäre Welt** | Ändern sich die Raten, addieren sich Verzögerung und Wandel; dazu ist hier nichts gemessen (siehe das Stück über den Wandel). |
| **„Etwa proportional“** | Eine Steigung über vier Armzahlen bei festen Horizonten, keine Aussage für T gegen unendlich. |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/spaete-antwort-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $K$ Stationen mit unbekannten Erfolgswahrscheinlichkeiten und eine Verzögerung, nach der die Antwort einer Runde sichtbar wird. In jeder Runde wird eine Station gewählt, ohne die offenen Antworten zu kennen. Gesucht ist eine Wahlregel mit kleinem Regret. Der Zuschlag vergleicht sie mit demselben Verfahren ohne Verzögerung.

| Symbol | Bedeutung |
|---|---|
| $K$, $n$ | Zahl der Stationen bzw. der Runden |
| $\theta_i$, $\Delta_i$ | Erfolgswahrscheinlichkeit der Station $i$ und ihr Abstand zur besten |
| $\tau_t$, $D$, $B$ | Verzögerung der Runde $t$, ihr fester Wert bzw. die Stapelgröße |
| $G_{i,t}$, $G^*_{i,n}$ | offene Antworten der Station $i$ in Runde $t$ und ihr Höchststand bis Runde $n$ |
| $S_i$, $T_i$ | eingetroffene Antworten und alle Ziehungen der Station $i$ |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/spaete-antwort-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben und gesucht.** $K$ Stationen mit Bernoulli-Belohnungen, unbekannte Raten $\theta_i$, $\Delta_i = \max_j \theta_j - \theta_i$. In Runde $t = 1, \dots, T$ wird eine Station $I_t$ gewählt; die Belohnung wird erst am Ende der Runde
$t + \tau_t$ sichtbar, $\tau_t$ unabhängig von den Wahlen. Gesucht ist der Pseudo-Regret $R_T = \sum_{t \le T} \Delta_{I_t}$ und sein **Zuschlag** $R_T(\tau) - R_T(0)$.

**Offene Antworten** (Joulani, György, Szepesvári 2013): vor der Wahl in Runde $t$ fehlen von Station $i$
$$G_{i,t} = \sum_{s < t} \mathbb 1\{s + \tau_s \ge t,\; I_s = i\}, \qquad G^*_{i,T} = \max_{t \le T} G_{i,t}.$$
Bei fester Verzögerung $D$ ist nach $D$ Runden $\sum_i G_{i,t} = D$.

**Delayed-UCB1**: $I_t = \arg\max_i \; \hat\mu_{i,S_i} + \sqrt{2 \ln(t-1) / S_i}$, $S_i$ = Zahl der eingetroffenen Antworten der Station $i$. **Abweichung:** Die Quelle verwendet in diesem Index $\ln t$, die Demo
$\ln(t-1)$ (so viele Ziehungen sind vorausgegangen); Satz 7 ist für den Index mit $\ln t$ formuliert. **Satz 7** (Belohnungen je Station i.i.d., die verschiedener Stationen voneinander unabhängig, Verzögerungen
unabhängig von den Belohnungen): $E[R_T] \le \sum_{i: \Delta_i > 0} \big( 8 \ln T / \Delta_i + 3{,}5\,\Delta_i \big) + \sum_i \Delta_i \, E[G^*_{i,T}]$.

**QPM-D** (Algorithmus 2): die eingetroffenen Belohnungen warten je Station in einer Schlange; ein Basisverfahren (hier UCB1) wird nur daraus gefüttert, und solange für seine Wahl nichts wartet, wird genau diese Station gezogen.
**Satz 6** (Belohnungen je Station i.i.d., die verschiedener Stationen voneinander unabhängig, Verzögerungen unabhängig von den Belohnungen): $E[R_T] \le E[R_T^{\text{Basis}}] + \sum_i \Delta_i \, E[G^*_{i,T}]$, mit dem Basis-Regret in derselben Welt ohne Verzögerung.

**Lemma 2** (i.i.d. Verzögerungen mit endlichem Mittel): $E[G^*_T] \le E[\tau] + 2 \ln T + \sqrt{4 E[\tau] \ln T} + 1$ für die Gesamtzahl aller Stationen.

**Eigene Variante (Voraus-Zählung, nicht aus einer Quelle):** $\hat\mu_{i,S_i} + \sqrt{2 \ln(t-1) / T_i}$ mit $T_i$ = Zahl **aller** Ziehungen (auch offener), $\hat\mu = 1$, solange nichts eingetroffen ist; $+\infty$ nur für nie gezogene Stationen.
Dafür gibt es hier keinen Satz.

**Thompson:** Beta(1, 1) je Station, Posterior aus den eingetroffenen Belohnungen. Auch dafür steht hier kein Satz.

**Gleichstände:** die kleinste Stationsnummer. Ein **Stapel** der Größe $B$ macht die Belohnungen der letzten $B$ Runden an jedem Vielfachen von $B$ sichtbar; höchstens $B - 1$ Antworten fehlen (eigene Lesart, kein Satz der Quelle).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
