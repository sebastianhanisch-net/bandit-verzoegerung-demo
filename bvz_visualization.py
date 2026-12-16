"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Scrollen nicht im Diagramm hängen bleibt."""

import numpy as np
import plotly.graph_objects as go

import bvz_constants as C
import bvz_tables as T

_MAX_PUNKTE = 1500        # längere Läufe werden für die Linien ausgedünnt


def _sperre(fig: go.Figure, hoehe: int, **layout) -> go.Figure:
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12, x=0), hovermode="x unified", **layout)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _raster(n: int) -> np.ndarray:
    return np.unique(np.linspace(0, n - 1, min(n, _MAX_PUNKTE)).astype(int))


def build_fehlend(fehlend: np.ndarray) -> go.Figure:
    i = _raster(len(fehlend))
    fig = go.Figure(go.Scatter(x=i + 1, y=fehlend[i], mode="lines", line=dict(color=C.FARBEN["ucb1v"]), name="fehlende Antworten"))
    fig.update_xaxes(title_text="Runde")
    fig.update_yaxes(title_text="Antworten unterwegs", rangemode="tozero")
    return _sperre(fig, 230)


def build_arme(arme: np.ndarray, beste: int) -> go.Figure:
    n = len(arme)
    i = np.arange(n) if n <= _MAX_PUNKTE else _raster(n)
    fig = go.Figure()
    for maske, farbe, name in ((arme[i] == beste, C.COLOR_BESTE, "beste Station"), (arme[i] != beste, C.COLOR_ANDERE, "andere Station")):
        fig.add_trace(go.Scatter(x=i[maske] + 1, y=arme[i][maske] + 1, mode="markers", marker=dict(size=4, color=farbe), name=name))
    fig.update_xaxes(title_text="Runde")
    fig.update_yaxes(title_text="gewählte Station", dtick=1 if arme.max() < 11 else 2)
    return _sperre(fig, 260)


def build_regret(mit: np.ndarray, ohne: np.ndarray) -> go.Figure:
    i = _raster(len(mit))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=i + 1, y=ohne[i], mode="lines", line=dict(color=C.COLOR_OHNE, dash="dot"), name="ohne Verzögerung"))
    fig.add_trace(go.Scatter(x=i + 1, y=mit[i], mode="lines", line=dict(color=C.FARBEN["ucb1v"]), name="mit Verzögerung"))
    fig.update_xaxes(title_text="Runde")
    fig.update_yaxes(title_text="Regret bis hierher", rangemode="tozero")
    return _sperre(fig, 260)


def build_zuschlag_balken(namen: list, werte: list, fehler: list, farben: list, grobe: float | None, grobe_name: str = "D · Σ Δ") -> go.Figure:
    fig = go.Figure(go.Bar(x=namen, y=werte, error_y=dict(type="data", array=fehler, visible=True), marker_color=farben, name="Zuschlag"))
    if grobe:
        fig.add_hline(y=grobe, line=dict(color=C.COLOR_GRENZE, dash="dash"), annotation_text=grobe_name, annotation_position="top left")
    fig.update_yaxes(title_text="Zuschlag (zusätzlicher Regret)")
    fig.update_layout(showlegend=False)
    return _sperre(fig, 320)


def build_armzahl(verfahren: str, D: int) -> go.Figure:
    """Zuschlag gegen den Horizont, eine Linie je Armzahl (Tabelle)."""
    fig = go.Figure()
    toene = ["#a5d8ff", "#4dabf7", "#1c7ed6", "#0b3d66"]
    for K, farbe in zip(C.TAB_K, toene):
        zs = [T.zelle(verfahren, K, wert=D, t=t) for t in C.TAB_CPS]
        fig.add_trace(go.Scatter(x=list(C.TAB_CPS), y=[z["z"] for z in zs], error_y=dict(type="data", array=[2 * z["zse"] for z in zs], visible=True),
                                 mode="lines+markers", line=dict(color=farbe), name=f"K = {K}"))
    fig.update_xaxes(type="log", title_text="Horizont T (logarithmisch)", tickvals=list(C.TAB_CPS), ticktext=["1.000", "3.000", "10.000", "30.000", "100.000"])
    fig.update_yaxes(title_text="Zuschlag (± 2 Standardfehler)")
    return _sperre(fig, 340)


def build_horizont(verfahren: str) -> go.Figure:
    """Zuschlag gegen den Horizont bei K = 5, eine Linie je Verzögerung."""
    fig = go.Figure()
    for D, farbe in zip((50, 100, 200), ("#74c0fc", "#1c7ed6", "#0b3d66")):
        zs = [T.zelle(verfahren, wert=D, t=t) for t in C.TAB_CPS]
        fig.add_trace(go.Scatter(x=list(C.TAB_CPS), y=[z["z"] for z in zs], error_y=dict(type="data", array=[2 * z["zse"] for z in zs], visible=True),
                                 mode="lines+markers", line=dict(color=farbe), name=f"D = {D}"))
    fig.update_xaxes(type="log", title_text="Horizont T (logarithmisch)", tickvals=list(C.TAB_CPS), ticktext=["1.000", "3.000", "10.000", "30.000", "100.000"])
    fig.update_yaxes(title_text="Zuschlag (± 2 Standardfehler)")
    return _sperre(fig, 320)


def build_d_kurve(horizont: int) -> go.Figure:
    """Zuschlag gegen die Verzögerung bei K = 5 (Tabelle), ein Verfahren je Linie, dazu D · Σ Δ = 0,4 D."""
    fig = go.Figure()
    ds = [D for D in C.TAB_D_ALLE if D > 0]
    for v in C.VERFAHREN:
        zs = [T.zelle(v, wert=D, t=horizont) for D in ds]
        fig.add_trace(go.Scatter(x=ds, y=[z["z"] for z in zs], mode="lines+markers", line=dict(color=C.FARBEN[v]), name=C.KURZ[v]))
    fig.add_trace(go.Scatter(x=ds, y=[0.4 * D for D in ds], mode="lines", line=dict(color=C.COLOR_GRENZE, dash="dash"), name="D · Σ Δ"))
    fig.update_xaxes(type="log", title_text="Verzögerung D (logarithmisch)", tickvals=ds)
    fig.update_yaxes(type="log", title_text="Zuschlag (logarithmisch)")
    return _sperre(fig, 340)
