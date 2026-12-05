"""Auswertung der zusätzlichen Bilder für den dokumentierten Modellvergleich."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from auswertung_verallgemeinerung import run_evaluation  # noqa: E402


def main():
    """Berechne die Vorhersagen der in diesem Lauf untersuchten Modelle."""
    run_evaluation(Path(__file__).resolve().parent, ['standard_mit', 'klein_mit', 'standard_ohne', 'klein_ohne'], extended=False)


if __name__ == "__main__":
    main()
