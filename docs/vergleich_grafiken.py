"""Erstelle Vergleichsgrafiken aus den gespeicherten CSV-Ergebnissen."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "docs"
RUNS = [
    ("Klein, mit Augmentation", "20261101_095436_461462", "klein", "#2b8cbe"),
    ("Standard, mit Augmentation", "20261101_095436_461462", "standard", "#08519c"),
    ("Grösser, mit Augmentation", "vergleich_groesser_mehr_parameter_20261203", "standard", "#54278f"),
    ("Klein, ohne Augmentation", "vergleich_ohne_augmentation_20261128", "klein", "#fc8d59"),
    ("Standard, ohne Augmentation", "vergleich_ohne_augmentation_20261128", "standard", "#b30000"),
]
MODELS = [
    ("klein_mit", "Klein\nmit Aug."), ("standard_mit", "Standard\nmit Aug."),
    ("groesser_mit", "Grösser\nmit Aug."), ("klein_ohne", "Klein\nohne Aug."),
    ("standard_ohne", "Standard\nohne Aug."),
]
CLASSES = [("dumbbells", "Kurzhantel"), ("kettlebell", "Kettlebell"), ("wallball", "Wallball")]


def read_csv(path):
    """Lies eine Ergebnisdatei als Liste von Zeilen."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_training_histories():
    """Vergleiche Accuracy und Loss der fünf gespeicherten Trainingsläufe."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained", sharex=True)
    for label, run, model, color in RUNS:
        rows = read_csv(ROOT / "training_output" / run / f"history_{model}.csv")
        epochs = [int(row["epoch"]) + 1 for row in rows]
        for ax, key in zip(axes.flat, ("accuracy", "val_accuracy", "loss", "val_loss")):
            ax.plot(epochs, [float(row[key]) for row in rows], label=label, color=color, linewidth=1.5)
    titles = ("Training: Accuracy", "Validierung: Accuracy", "Training: Loss", "Validierung: Loss")
    for ax, title in zip(axes.flat, titles):
        ax.set(title=title, xlabel="Epoche", xlim=(1, 40))
        ax.grid(alpha=0.25)
    for ax in axes[0]:
        ax.set_ylim(0, 1.05)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Trainingsverläufe der fünf Modellvarianten", fontsize=15)
    fig.savefig(OUTPUT / "trainingsverlaeufe.png", dpi=180)
    plt.close(fig)


def plot_generalisation():
    """Vergleiche korrekte Vorhersagen je Klasse auf den zusätzlichen Bildern."""
    files = [
        ROOT / "verallgemeinerung_auswertung/20261129_erweitert/vorhersagen.csv",
        ROOT / "verallgemeinerung_auswertung/20261203_groesser/vorhersagen.csv",
    ]
    rows = [row for path in files for row in read_csv(path)]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    positions = np.arange(len(MODELS))
    width = 0.24
    for index, (code, label) in enumerate(CLASSES):
        counts = [
            sum(row["korrekt"] == "1" for row in rows if row["modell"] == model and row["soll"] == code)
            for model, _ in MODELS
        ]
        bars = ax.bar(positions + (index - 1) * width, counts, width, label=label)
        ax.bar_label(bars, padding=3)
    ax.set(xticks=positions, xticklabels=[label for _, label in MODELS],
           ylabel="Korrekt klassifizierte Bilder", ylim=(0, 6),
           title="Zusätzliche, nicht freigestellte Bilder (13 Bilder)")
    ax.legend(title="Klasse: 5 / 5 / 3 Bilder", ncol=3, loc="upper center")
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(OUTPUT / "generalisierung_vergleich.png", dpi=180)
    plt.close(fig)


def main():
    """Erstelle die in der README verwendeten Grafiken."""
    plot_training_histories()
    plot_generalisation()


if __name__ == "__main__":
    main()
