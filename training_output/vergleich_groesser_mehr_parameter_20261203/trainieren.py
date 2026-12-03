"""Trainiere die grössere Vergleichsarchitektur auf dem dokumentierten Split.

Ein neuer Lauf wird neben den gespeicherten Ergebnissen angelegt. Die Testbilder
werden nicht kopiert oder ausgewertet. Die historische Konfiguration und die
bestehenden Modellgewichte bleiben unverändert.
"""

import csv
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
BASE_RUN = ROOT / "training_output" / "20261101_095436_461462"

# Das gemeinsame Trainingsmodul liegt im Projektverzeichnis.
sys.path.insert(0, str(ROOT))
import fitness_training as training  # noqa: E402


def make_larger_model(tf, image_size, num_classes, architecture):
    """Erzeuge das CNN mit vier Conv2D-Schichten und drei Pooling-Schritten.

    architecture wird von der gemeinsamen Trainingsfunktion übergeben. Dieses
    Skript trainiert nur eine Architektur; der Wert ist deshalb nicht relevant.
    """
    layers = tf.keras.layers
    inputs = tf.keras.Input(shape=(*image_size, 3), name="Eingabe")
    features = layers.Rescaling(1.0 / 255)(inputs)
    features = layers.RandomFlip("horizontal")(features)
    features = layers.RandomRotation(0.5)(features)

    # Nur nach den ersten drei Convolutions verkleinern, wie im Vergleichslauf.
    for index, channels in enumerate((16, 32, 64, 128)):
        features = layers.Conv2D(channels, 3, padding="same", activation="relu")(features)
        if index < 3:
            features = layers.MaxPooling2D()(features)

    features = layers.Flatten()(features)
    features = layers.Dense(128, activation="relu")(features)
    outputs = layers.Dense(num_classes, name="Ausgabe", activation="softmax")(features)
    return tf.keras.Model(inputs, outputs, name="Fitness-CNN-groesser-vier-conv")


def prepare_run(base_run, run):
    """Kopiere den bestehenden Train/Validierungssplit in einen neuen Lauf."""
    for name in ("plots", "model"):
        (run / name).mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        base_run / "daten", run / "daten", ignore=shutil.ignore_patterns("test")
    )
    shutil.copy2(base_run / "train_test_split.csv", run / "train_test_split.csv")

    config = json.loads((base_run / "konfiguration.json").read_text(encoding="utf-8"))
    config.update(
        architectures=["standard"],
        evaluate_test=False,
        modellvariante="groesser_vier_conv_mehr_parameter",
        augmentation=True,
        vergleichslauf=str(base_run),
        hinweis="standard ist der interne Schlüssel für das grössere Modell",
    )
    (run / "konfiguration.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (run / "train_test_split.csv").open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    return SimpleNamespace(**config), records


def main():
    """Starte einen neuen Vergleichslauf ohne Zugriff auf die Testdaten."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run = ROOT / "training_output" / f"vergleich_groesser_{timestamp}"
    args, records = prepare_run(BASE_RUN, run)
    training.train(args, run, records, model_factory=make_larger_model)
    print(f"Ergebnisse: {run}")


if __name__ == "__main__":
    main()
