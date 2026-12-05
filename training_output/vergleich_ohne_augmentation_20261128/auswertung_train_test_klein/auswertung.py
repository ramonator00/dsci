"""Trainings- und Testauswertung: Kleines Modell ohne Augmentation."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from auswertung_train_test import run_evaluation  # noqa: E402


def main():
    """Erstelle die Matrizen und Einzelvorhersagen für diesen Lauf."""
    output = Path(__file__).resolve().parent
    run_evaluation(output.parent, output, "model_Fitness_klein.keras",
                   "Kleines Modell ohne Augmentation – Trainings- und Testdaten")


if __name__ == "__main__":
    main()
