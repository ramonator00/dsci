"""Trainings- und Testdaten eines gespeicherten Modells auswerten."""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

CLASS_NAMES = ["dumbbells", "kettlebell", "wallball"]
CLASS_LABELS = ["Kurzhantel", "Kettlebell", "Wallball"]


def evaluate_subset(model, run, subset):
    """Lade Bilder in fester Reihenfolge und berechne Vorhersagen und Metriken."""
    dataset = tf.keras.utils.image_dataset_from_directory(
        run / "daten" / subset,
        class_names=CLASS_NAMES,
        image_size=(64, 64),
        batch_size=32,
        shuffle=False,
    )
    actual, predicted, probabilities = [], [], []
    for images, targets in dataset:
        scores = np.asarray(model(images, training=False))
        actual.extend(targets.numpy().tolist())
        predicted.extend(scores.argmax(axis=1).tolist())
        probabilities.extend(scores.tolist())

    matrix = confusion_matrix(actual, predicted, labels=range(len(CLASS_NAMES)))
    report = classification_report(
        actual, predicted, labels=range(len(CLASS_NAMES)),
        target_names=CLASS_NAMES, output_dict=True, zero_division=0,
    )
    return dataset.file_paths, actual, predicted, probabilities, matrix, report


def save_subset(output, subset, files, actual, predicted, probabilities, matrix):
    """Schreibe Einzelvorhersagen und die absolute Konfusionsmatrix als CSV."""
    with (output / f"vorhersagen_{subset}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Datei", "Tatsaechlich", "Vorhersage"] + [f"p_{name}" for name in CLASS_NAMES])
        writer.writerows(
            [Path(path).name, CLASS_NAMES[a], CLASS_NAMES[b], *scores]
            for path, a, b, scores in zip(files, actual, predicted, probabilities)
        )
    with (output / f"konfusionsmatrix_{subset}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Tatsaechlich / Vorhersage", *CLASS_LABELS])
        writer.writerows([label, *row] for label, row in zip(CLASS_LABELS, matrix.tolist()))


def plot_matrix(ax, matrix, title):
    """Zeichne eine absolute Konfusionsmatrix auf eine bestehende Achse."""
    maximum = int(matrix.max())
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
    for (row, column), value in np.ndenumerate(matrix):
        ax.text(column, row, str(value), ha="center", va="center", fontsize=15,
                color="white" if value > maximum / 2 else "black")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASS_LABELS,
           yticklabels=CLASS_LABELS, xlabel="Vorhergesagte Klasse",
           ylabel="Tatsächliche Klasse", title=title)
    ax.tick_params(axis="x", rotation=20)


def run_evaluation(run, output, model_filename, title):
    """Werte ein gespeichertes Modell aus und erstelle die Ergebnisdateien."""
    output.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(run / "model" / model_filename)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    results = {}
    for ax, subset, label in zip(axes, ("train", "test"), ("Training", "Test")):
        files, actual, predicted, probabilities, matrix, report = evaluate_subset(model, run, subset)
        save_subset(output, subset, files, actual, predicted, probabilities, matrix)
        plot_matrix(ax, matrix, f"{label} (n={len(actual)})")
        results[subset] = report
        print(subset, "matrix", matrix.tolist(), "accuracy", report["accuracy"])
    fig.suptitle(title)
    fig.savefig(output / "konfusionsmatrix_train_test.png", dpi=200)
    plt.close(fig)
    (output / "metriken.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
