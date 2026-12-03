# Training der Fitnessgeräte

`fitness_training.py` überträgt das Notebook `giraffenpuzzle-training.ipynb`
in ein ausführbares Skript. `main.py` bleibt ausschliesslich für die Extraktion.
Es wird weder beim Import noch bei `--help` trainiert.

## Start

In einer Python-3.11- oder Python-3.12-Umgebung installieren:

```sh
python -m pip install -r requirements-training.txt
python fitness_training.py --prepare-only
python fitness_training.py --epochs 40
```

Die Pfade sind relativ zur Skriptdatei voreingestellt, nicht zum aktuellen
Arbeitsverzeichnis. Eingabe: `Ausschnitte/`, mit Präfixen `dumbbells_`,
`kettlebell_`, `wallball_`. Jede Ausführung erzeugt einen neuen Laufordner unter
`training_output/`; vorhandene Dateien werden nicht gelöscht oder überschrieben.
`--prepare-only` benötigt nur die Python-Standardbibliothek.

## Ablauf und Bezug zum Notebook

1. Klassen aus Dateipräfixen ermitteln (entspricht dem Giraffen-Labeling).
2. Klassenweise in `daten/train/<klasse>/`, `daten/validation/<klasse>/` und
   `daten/test/<klasse>/` kopieren. Split und SHA256-Prüfsummen in CSV protokollieren.
3. Mit `image_dataset_from_directory` laden, 64 × 64 Pixel, Batchgrösse 32.
4. Trainingsbeispiele speichern, `cache`, `shuffle`, `prefetch` einsetzen.
5. Functional API, Rescaling, horizontale Spiegelung, RandomRotation(0.5), drei
   Conv2D-/MaxPooling-Blöcke, Flatten, Dense und Softmax wie im Notebook.
6. Standardmodell: Filter 16/32/64, Dense 128. Vergleichsmodell: 8/16/32,
   Dense 64. Adam, Lernrate 0.001, SparseCategoricalCrossentropy, 40 Epochen.
   Beide Modelle beginnen frisch. Klassengewichte berücksichtigen das ungleiche
   Trainingsangebot. Die Epochenzahl 40 ist ein Ausgangswert, kein ermitteltes Optimum.
7. Architekturvergleich anhand Validierungs-Macro-F1, bei Gleichstand val_loss.
8. Modell speichern, erneut laden, Vorhersagen auf Übereinstimmung prüfen.
9. Testauswertung nur bei explizitem `--evaluate-test` und nur für das gewählte Modell.

Die Validierung liegt im Unterschied zum Notebook in einem eigenen Baum, damit
Gruppen nicht über Keras' zufälligen `validation_split` wieder auseinanderfallen.
Labels und Vorhersagen werden bei der Evaluation in fester Reihenfolge verarbeitet.
Die Diagramme verwenden scikit-learn statt ScikitPlot; die normalisierte und die
absolute Confusion Matrix entsprechen inhaltlich den Notebook-Ausgaben.
Die unbegrenzt lange erste Trainingsrunde des Notebooks entfällt. Optional:

```sh
python fitness_training.py --epochs 100 --early-stopping --patience 10
```

EarlyStopping überwacht dann `val_loss` und stellt die besten Gewichte wieder her.
Ohne diese Option wird die konfigurierte Epochenzahl vollständig durchlaufen.

## Datenaufteilung und Aussagekraft

Standardmässig bleiben Bilder derselben Klasse mit demselben Zeitstempel
(YYYYMMDD_HHMMSS), einschliesslich Varianten wie `(0)`, zusammen. Testanteil:
20 % der Gruppen; Validierung: 20 % der übrigen Gruppen. Die Bildanteile können
abweichen. `--seed 42` macht die Aufteilung bei unveränderten Eingaben reproduzierbar.

Das garantiert KEINE Unabhängigkeit nach physischem Gerät oder Fotoserie. Ähnliche
Fotos aus benachbarten Sekunden können in verschiedenen Teilmengen landen.
Für die wissenschaftliche Auswertung alle Fotos desselben Gegenstands bzw.
zusammengehörender Serien manuell gruppieren. CSV mit genau einem Eintrag pro Bild:

```csv
Datei,Gruppe
dumbbells_20260926_134415_object.jpg,hantel_gruen_1
```

Die Beispieltabelle ist unvollständig; für `--groups-csv` müssen alle Dateien
zugeordnet sein. Mindestens drei unabhängige Gruppen je Klasse werden benötigt.

```sh
python fitness_training.py --groups-csv gruppen.csv --epochs 40
```

Alternativ fasst `--group-by minute` ganze Aufnahmeminuten zusammen. Bei dem kleinen
Bestand führt dies zu sehr ungleichen Teilmengen; die ausgegebene Tabelle beachten.
Augmentation findet erst im Modell und ausschliesslich beim Training statt.

Die Ausschnitte wurden teilweise mit klassenspezifischer Vorverarbeitung erzeugt.
Die Messung auf diesen Bildern belegt deshalb nicht die Qualität einer vollständigen
App-Pipeline auf unbearbeiteten Handyfotos. Auch unbekannte Gegenstände werden vom
Dreiklassenmodell zunächst einer bekannten Klasse zugeordnet.

## Ausgaben pro Lauf

- `konfiguration.json`, `train_test_split.csv`: Einstellungen und Bildzuordnung.
- `daten/`: Trainings-, Validierungs- und Testbäume.
- `plots/`: Trainingsbeispiele und Lernkurven je Architektur.
- `history_*.csv`, `modellvergleich.csv`: Verlauf und Modellvergleich.
- `validation/<architektur>/`: Classification Report, Vorhersagen inklusive
  Klassenwahrscheinlichkeiten, Metriken, beide Confusion Matrices und PR-Kurven.
- `model/`: beide `.keras`-Modelle, gewähltes `model_Fitness.keras`, Architekturtexte,
  `class_names_Fitness.json` und Auswahlbegründung.
- `test_evaluation/`: nur bei aktivierter finaler Testauswertung.

Nach Festlegung der Architektur und Hyperparameter kann ein finaler Lauf erfolgen:

```sh
python fitness_training.py --architectures standard --epochs 40 --evaluate-test
```

`standard` und `40` dabei durch die anhand der Validierung getroffene Auswahl
ersetzen. Testwerte nicht zum weiteren Optimieren verwenden. Bei geänderten
Eingabedateien oder Gruppenzuordnungen entsteht eine andere Aufteilung.
Das Skript gibt keine automatische Freigabe für die App: akzeptable Precision,
Recall und Fehlerfolgen müssen aus dem Business Case begründet werden.

## Referenzen

- https://www.tensorflow.org/api_docs/python/tf/keras/utils/image_dataset_from_directory
- https://keras.io/api/callbacks/early_stopping/
- https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html
