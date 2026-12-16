"""Gemeinsame Fixtures: die Mini-Instanz von Hand (zwei Stationen ohne Zufall)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def hand():
    """Station 1 liefert immer 0, Station 2 immer 1 (Raten 0 und 1): jede Belohnung ist sicher, kein Zufall."""
    return np.array([[0.0, 1.0]])
