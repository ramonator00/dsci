"""Trainiere beide CNN-Varianten ohne Augmentation auf dem vorhandenen Split."""

import csv
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
BASE_RUN = ROOT / "training_output" / "20261101_095436_461462"
sys.path.insert(0, str(ROOT))

import fitness_training as training  # noqa: E402


def make_model_without_augmentation(tf, image_size, num_classes, architecture):
    """Erzeuge die Standard- oder kleine Architektur ohne zufällige Bildschichten."""
    layers = tf.keras.layers
    inputs = tf.keras.Input(shape=(*image_size, 3), name="Eingabe")
    features = layers.Rescaling(1.0 / 255)(inputs)
    filters = (16, 32, 64) if architecture == "standard" else (8, 16, 32)
    for channels in filters:
        features = layers.Conv2D(channels, 3, padding="same", activation="relu")(features)
        features = layers.MaxPooling2D()(features)
    features = layers.Flatten()(features)
    features = layers.Dense(128 if architecture == "standard" else 64, activation="relu")(features)
    outputs = layers.Dense(num_classes, name="Ausgabe", activation="softmax")(features)
    return tf.keras.Model(inputs, outputs, name=f"Fitness-CNN-{architecture}")


def prepare_run(run):
    """Übernehme Split und Einstellungen, ohne Testbilder oder alte Ergebnisse zu ändern."""
    for name in ("plots", "model"):
        (run / name).mkdir(parents=True, exist_ok=False)
    shutil.copytree(BASE_RUN / "daten", run / "daten", ignore=shutil.ignore_patterns("test"))
    shutil.copy2(BASE_RUN / "train_test_split.csv", run / "train_test_split.csv")
    config = json.loads((BASE_RUN / "konfiguration.json").read_text(encoding="utf-8"))
    config.update(augmentation=False, evaluate_test=False, vergleich_mit=str(BASE_RUN),
                  datenaufteilung="unveränderte Kopie des Vergleichslaufs")
    (run / "konfiguration.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (run / "train_test_split.csv").open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    return SimpleNamespace(**config), records


def main():
    """Starte einen neuen Vergleichslauf ohne Augmentation."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run = ROOT / "training_output" / f"vergleich_ohne_augmentation_{timestamp}"
    args, records = prepare_run(run)
    training.train(args, run, records, model_factory=make_model_without_augmentation)
    print(f"Ergebnisse: {run}")


if __name__ == "__main__":
    main()
