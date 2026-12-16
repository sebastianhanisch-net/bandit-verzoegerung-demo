"""Das Vehikel: K Ladestationen. Jede liefert mit fester, unbekannter Wahrscheinlichkeit eine kurze Ladezeit (Belohnung 1) oder eine lange (0).

Alle Stationen haben die Rate 0,4, eine davon liegt um die Lücke darüber. Welche das ist, wird je Lauf neu gezogen (ein Verfahren darf die Nummer nicht ausnutzen können).
Die Anregung ist die Demo „Bandit“ (dort mit gestreuten Raten); hier sind die schlechteren Stationen absichtlich gleich, damit die Armzahl allein variiert."""

import numpy as np

import bvz_constants as C
import bvz_rng as R


def welt(K: int, luecke: float, laeufe: int, seed: int) -> np.ndarray:
    """(laeufe, K) wahre Raten; `luecke` als Zahl zwischen 0 und 1."""
    theta = np.full((laeufe, K), C.THETA_BASIS)
    u = R.uniform(seed, R.schluessel(R.LAGE, np.arange(laeufe), 0) + K)
    beste = np.minimum((u * K).astype(np.int64), K - 1)
    theta[np.arange(laeufe), beste] = C.THETA_BASIS + luecke
    return theta


def summe_luecken(K: int, luecke: float) -> float:
    """Σ Δ_i: die K − 1 schlechteren Stationen liegen je um die Lücke unter der besten."""
    return (K - 1) * luecke


def grobe_schranke(modus: str, D: int, B: int, K: int, luecke: float) -> float | None:
    """D · Σ Δ_i (feste Verzögerung) bzw. (B − 1) · Σ Δ_i (Stapel: höchstens B − 1 Antworten fehlen). Bei zufälliger, unbeschränkter Verzögerung gibt es keine solche Zahl."""
    if modus == "const":
        return D * summe_luecken(K, luecke)
    if modus == "batch":
        return (B - 1) * summe_luecken(K, luecke)
    return None


def lemma2_schranke(mittel: float, n: int) -> float:
    """Joulani, György, Szepesvári (2013), Lemma 2: bei i.i.d. Verzögerungen ist E[G*_n] <= E[τ] + 2 ln n + sqrt(4 E[τ] ln n) + 1 (größte Zahl gleichzeitig fehlender Antworten)."""
    return mittel + 2.0 * np.log(n) + np.sqrt(4.0 * mittel * np.log(n)) + 1.0


def satz7_logterm(K: int, luecke: float, n: int) -> float:
    """Der Teil von Satz 7, der nicht von der Verzögerung abhängt: Σ_i (8 ln n / Δ_i + 3,5 Δ_i) über die K − 1 schlechteren Stationen."""
    return (K - 1) * (8.0 * np.log(n) / luecke + 3.5 * luecke)
