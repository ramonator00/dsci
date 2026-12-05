"""Klassifiziere zusätzliche vollständige Bilder mit gespeicherten Modellen."""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
CLASS_NAMES = ["dumbbells", "kettlebell", "wallball"]
BASIC_LABELS = {
    "db-1.png": "dumbbells", "db.png": "dumbbells", "dumbbell.png": "dumbbells",
    "kettlebells-1.jpeg": "kettlebell", "kettlebells.jpg": "kettlebell",
    "wallballs.png": "wallball",
}
EXTRA_LABELS = {
    # Diese beiden Dateien zeigen trotz des Präfixes eine Kurzhantel.
    "kb.jpeg": "dumbbells", "kb-1.jpeg": "dumbbells",
    "kb-2.jpeg": "kettlebell", "kb-3.jpeg": "kettlebell", "kb-4.jpeg": "kettlebell",
    "wallball.jpeg": "wallball", "wallball-1.jpeg": "wallball",
}
SPECIAL_LABELS = {"both.png": "mehrere Klassen", "langhantel.png": "unbekannte Klasse"}
MODEL_PATHS = {
    "standard_mit": "training_output/20261101_095436_461462/model/model_Fitness_standard.keras",
    "klein_mit": "training_output/20261101_095436_461462/model/model_Fitness_klein.keras",
    "standard_ohne": "training_output/vergleich_ohne_augmentation_20261128/model/model_Fitness_standard.keras",
    "klein_ohne": "training_output/vergleich_ohne_augmentation_20261128/model/model_Fitness_klein.keras",
    "groesser_mit": "training_output/vergleich_groesser_mehr_parameter_20261203/model/model_Fitness_standard.keras",
}


def predict_image(model, filename, label, model_name):
    """Lade ein vollständiges Bild und gib die Klassenvorhersage zurück."""
    image = tf.keras.utils.load_img(
        ROOT / "verallgemeinerung" / filename, color_mode="rgb",
        target_size=(64, 64), interpolation="bilinear",
    )
    pixels = tf.keras.utils.img_to_array(image)
    probabilities = np.asarray(model(pixels[None, ...], training=False))[0]
    predicted = CLASS_NAMES[int(np.argmax(probabilities))]
    return {
        "modell": model_name, "datei": filename, "soll": label,
        "vorhersage": predicted,
        "korrekt": int(label == predicted) if label in CLASS_NAMES else "",
        **{f"p_{name}": float(score) for name, score in zip(CLASS_NAMES, probabilities)},
    }


def run_evaluation(output, model_names, extended=True):
    """Werte die gewählten Modelle aus und speichere Vorhersagen und Einstellungen."""
    labels = {**BASIC_LABELS, **(EXTRA_LABELS if extended else {}), **SPECIAL_LABELS}
    rows = []
    for name in model_names:
        model = tf.keras.models.load_model(ROOT / MODEL_PATHS[name])
        rows.extend(predict_image(model, filename, label, name) for filename, label in labels.items())

    output.mkdir(parents=True, exist_ok=True)
    with (output / "vorhersagen.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    total = len(BASIC_LABELS) + (len(EXTRA_LABELS) if extended else 0)
    config = {
        "tensorflow": tf.__version__,
        "eingabe": "vollständige Originalbilder ohne Freistellung",
        "bildformat": "RGB 64x64, bilineare Skalierung",
        "evaluation": f"{total} eindeutig zuordenbare Bilder; 2 zusätzliche mehrdeutige oder unbekannte Bilder",
        "klassenreihenfolge": CLASS_NAMES,
        "modelle": {name: MODEL_PATHS[name] for name in model_names},
    }
    (output / "konfiguration.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for name in model_names:
        predictions = [row for row in rows if row["modell"] == name]
        print(name, "korrekt", sum(row["korrekt"] == 1 for row in predictions), "/", total)

