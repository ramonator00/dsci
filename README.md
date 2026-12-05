# Bildklassifikation von Trainingsgeräten

Semesterprojekt zur Klassifikation von **Kurzhanteln, Kettlebells und Wallballs** als Grundlage einer digitalen Trainingsassistenz.

> **Ergebnis:** Alle untersuchten Modelle erreichten auf den 23 ursprünglichen Validierungsbildern eine Accuracy und einen Macro-F1 von 1,00. Auf 13 zusätzlichen, nicht freigestellten Bildern erkannten sie hingegen nur 3 bis 7 Bilder korrekt. Die Ergebnisse belegen noch keine zuverlässige Anwendung im Trainingsalltag.

## Daten und Vorgehen

- 157 eigene Originalaufnahmen in [`assets/`](assets/); 156 freigestellte Bilder in [`Ausschnitte/`](Ausschnitte/) wurden für die Modellierung verwendet. Für eine Wallball-Aufnahme liegt kein entsprechend benannter Ausschnitt vor; der konkrete Grund ist nicht dokumentiert.
- Gespeicherte Aufteilung: **103 Training, 23 Validierung und 30 Testbilder**. Die Zuordnung und SHA-256-Prüfsummen stehen in [`train_test_split.csv`](training_output/20261101_095436_461462/train_test_split.csv).
- Die Aufteilung gruppiert Aufnahmen nach Klasse und Zeitstempel auf die Sekunde. Sie garantiert **keine Trennung nach physischem Gerät**: ähnliche Aufnahmen desselben Geräts können sich in verschiedenen Teilmengen befinden.
- Die Modelleingabe beträgt 64 × 64 Pixel. Bei den Augmentationsvarianten sind horizontale Spiegelung und zufällige Rotation während des Trainings aktiv.

## Vergleich der Modelle

| Architektur | Augmentation | Trainierbare Parameter | Accuracy Validierung | Macro-F1 Validierung | Zusätzliche Bilder korrekt |
|---|---|---:|---:|---:|---:|
| Klein, 3 Conv2D | Ja | 137’363 | 100 % | 1,00 | 3/13 |
| Standard, 3 Conv2D | Ja | 548’387 | 100 % | 1,00 | 4/13 |
| Grösser, 4 Conv2D | Ja | 1’146’531 | 100 % | 1,00 | 3/13 |
| Klein, 3 Conv2D | Nein | 137’363 | 100 % | 1,00 | 5/13 |
| Standard, 3 Conv2D | Nein | 548’387 | 100 % | 1,00 | 7/13 |

Die zusätzlichen Bilder wurden **nicht freigestellt** und zeigen teilweise vermutlich dasselbe Gerät. Ein Bild mit mehreren Klassen und eine unbekannte Langhantel sind nicht in den 13 Bildern enthalten.

![Vergleich der Ergebnisse auf den zusätzlichen Bildern](docs/generalisierung_vergleich.png)

Je Klasse liegen fünf Kurzhantel-, fünf Kettlebell- und drei Wallball-Bilder vor. `kb.jpeg` und `kb-1.jpeg` wurden anhand ihres Inhalts als Kurzhanteln zugeordnet. [Einzelvorhersagen der vier ursprünglichen Varianten](verallgemeinerung_auswertung/20261129_erweitert/vorhersagen.csv) · [Einzelvorhersagen des grösseren Modells](verallgemeinerung_auswertung/20261203_groesser/vorhersagen.csv).

## Trainingsverläufe

![Training und Validierung der fünf Modellvarianten](docs/trainingsverlaeufe.png)

Trainings-Loss und Validierungs-Loss sind wegen Klassengewichtung und Augmentation nicht direkt gleichzusetzen. Die Grafik lässt sich mit [`docs/vergleich_grafiken.py`](docs/vergleich_grafiken.py) neu erstellen.

## Confusion Matrices und Evaluation

Für das im ursprünglichen Lauf automatisch ausgewählte Standardmodell mit Augmentation wurden Trainings- und Testdaten nachträglich ausgewertet:

![Confusion Matrices für das Standardmodell mit Augmentation](training_output/20261101_095436_461462/auswertung_train_test/konfusionsmatrix_train_test.png)

- Training: 103/103 korrekt; Test: 30/30 korrekt. Die Trainingsbilder wurden für diese Auswertung ohne aktive zufällige Augmentation verarbeitet.
- Weitere Matrizen: [klein mit Augmentation](training_output/20261101_095436_461462/auswertung_train_test_klein/konfusionsmatrix_train_test.png), [Standard ohne Augmentation](training_output/vergleich_ohne_augmentation_20261128/auswertung_train_test/konfusionsmatrix_train_test.png), [klein ohne Augmentation](training_output/vergleich_ohne_augmentation_20261128/auswertung_train_test_klein/konfusionsmatrix_train_test.png).
- Das grössere Modell wurde bislang **nicht auf den Testdaten** ausgewertet.
- Die Testdaten wurden nachträglich für mehrere Modelle betrachtet und sind für eine weitere Modellauswahl nicht mehr unabhängig. Für eine abschliessende Evaluation sind neue, nach physischen Geräten getrennte Testbilder erforderlich.

Beispiel einer Precision-Recall-Auswertung auf den **Validierungsdaten** des Standardmodells:

![Precision-Recall-Kurven des Standardmodells auf den Validierungsdaten](training_output/20261101_095436_461462/validation/standard/precision_recall.png)

Die ursprüngliche automatisierte Auswahl erfolgte pro Lauf nach Macro-F1 und bei Gleichstand nach Validation Loss; die Parameterzahl war kein Auswahlkriterium. Im ursprünglichen Lauf wurde das Standardmodell mit Augmentation ausgewählt. Eine verbindliche automatische Auswahl über alle fünf Varianten ist nicht dokumentiert.

## Projektstruktur

| Pfad | Inhalt |
|---|---|
| [`assets/`](assets/) | Originalaufnahmen nach Geräteklassen |
| [`Ausschnitte/`](Ausschnitte/) | Freigestellte Eingabebilder |
| [`main.py`](main.py), [`object_extraction.py`](object_extraction.py) | Objektfreistellung |
| [`fitness_training.py`](fitness_training.py) | Datensplit und Training der Standard- und kleinen Architektur |
| [`auswertung_train_test.py`](auswertung_train_test.py), [`auswertung_verallgemeinerung.py`](auswertung_verallgemeinerung.py) | Gemeinsame Auswertungsfunktionen für die gespeicherten Läufe |
| Unterrichtsnotebook `giraffenpuzzle-training.ipynb` | Grundlage der Implementierung; die Notebook-Datei liegt derzeit nicht im Projektordner |
| [`training_output/`](training_output/) | Konfigurationen, Modellgewichte, Verläufe und Auswertungen |
| [`verallgemeinerung/`](verallgemeinerung/) | Zusätzliche Bilder für die Untersuchung anderer Eingabebedingungen |
| [`verallgemeinerung_auswertung/`](verallgemeinerung_auswertung/) | Vorhersagen und Auswertungsskripte für die zusätzlichen Bilder |
| [`TRAINING.md`](TRAINING.md) | Weitere Hinweise zum Trainingsskript |

Das grössere Modell wurde mit einem [separaten Skript](training_output/vergleich_groesser_mehr_parameter_20261203/trainieren.py) trainiert. Historische Konfigurationen und CSV-Dateien enthalten teilweise lokale Pfade. Beim erneuten Ausführen der Auswertungsskripte werden die Ergebnisdateien im jeweiligen Auswertungsordner überschrieben.

## Training erneut ausführen

Python 3.11 oder 3.12 wird empfohlen. Die folgenden Befehle erzeugen eine neue virtuelle Umgebung und einen **neuen** Laufordner; sie reproduzieren nicht die gespeicherten Modellgewichte bitgenau. Für die Gruppierung physischer Geräte und weitere Optionen siehe [TRAINING.md](TRAINING.md).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fitness_training.py --prepare-only
python fitness_training.py --epochs 40
```

Die ursprünglichen Softwareversionen sind nicht vollständig dokumentiert; identische Ergebnisse sind daher nicht garantiert.
