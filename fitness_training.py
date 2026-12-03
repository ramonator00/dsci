#!/usr/bin/env python3
"""Geräteklassifikation, übertragen aus giraffenpuzzle-training.ipynb.

Start (aus beliebigem Arbeitsverzeichnis):
  python fitness_training.py --prepare-only
  python fitness_training.py --epochs 40
  python fitness_training.py --epochs 40 --evaluate-test

Ohne --evaluate-test wird nur auf Validierungsdaten ausgewertet. Den Test erst
nach Abschluss der Optimierung verwenden! Jeder Lauf erhält einen neuen Ordner.
Optional --groups-csv gruppen.csv: Spalten Datei,Gruppe; für JEDE Eingabedatei
z.B. dumbbells_20260926_134415_object.jpg,hantel_gruen_1.
Am besten alle Fotos desselben physischen Geräts derselben Gruppe zuordnen.
Die automatische Gruppierung nach Aufnahmezeitpunkt ist lediglich eine Näherung.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil

ROOT = Path(__file__).resolve().parent
CLASSES = ['dumbbells', 'kettlebell', 'wallball']
SUFFIXES = {'.jpg', '.jpeg', '.png'}
vorgegebene_Anzahl_Epochen = 40  # Startwert aus dem Notebook, noch kein Optimum.


def arguments():
    """Lies und prüfe die Kommandozeilenoptionen für einen Trainingslauf."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', type=Path, default=ROOT / 'Ausschnitte')
    parser.add_argument('--output', type=Path, default=ROOT / 'training_output')
    parser.add_argument('--groups-csv', type=Path)
    parser.add_argument('--group-by', choices=['aufnahme', 'minute'], default='aufnahme',
                        help='Automatische Gruppierung: gleiche Sekunde oder ganze Aufnahmeminute.')
    parser.add_argument('--epochs', type=int, default=vorgegebene_Anzahl_Epochen)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--image-size', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--test-share', type=float, default=0.2)
    parser.add_argument('--validation-share', type=float, default=0.2,
                        help='Anteil der verbleibenden Gruppen nach dem Testsplit.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--architectures', nargs='+', choices=['standard', 'klein'],
                        default=['standard', 'klein'])
    parser.add_argument('--early-stopping', action='store_true',
                        help='Optional; standardmässig feste Epochenzahl wie im zweiten Notebook-Training.')
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--evaluate-test', action='store_true')
    parser.add_argument('--prepare-only', action='store_true', help='Nur Ordnerbäume und Split-Protokoll erstellen.')
    args = parser.parse_args()
    for name in ('epochs', 'batch_size', 'image_size', 'patience'):
        if getattr(args, name) <= 0:
            parser.error(f'{name} muss positiv sein.')
    if args.image_size < 8 or args.learning_rate <= 0:
        parser.error('image-size muss mindestens 8 und learning-rate positiv sein.')
    if not 0 < args.test_share < 1 or not 0 < args.validation_share < 1:
        parser.error('Split-Anteile müssen zwischen 0 und 1 liegen.')
    return args


def save_json(path, data):
    """Speichere eine Konfiguration oder Metrik als lesbares JSON."""
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def save_csv(path, rows):
    """Speichere eine nicht leere Liste gleichartiger Datensätze als CSV."""
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_images(source, groups_csv=None, group_by='aufnahme'):
    """Klassen stehen bei unseren Ausschnitten bereits im Dateipräfix."""
    custom_groups = None
    if groups_csv:
        with groups_csv.open(newline='', encoding='utf-8-sig') as handle:
            custom_groups = {}
            for row in csv.DictReader(handle):
                if not row.get('Datei') or not row.get('Gruppe'):
                    raise ValueError('Gruppen-CSV braucht ausgefüllte Spalten Datei,Gruppe.')
                if row['Datei'] in custom_groups:
                    raise ValueError(f'Doppelter Eintrag in Gruppen-CSV: {row["Datei"]}')
                custom_groups[row['Datei']] = row['Gruppe']
    records, hashes = [], {}
    for path in sorted(source.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUFFIXES:
            continue
        kind = path.name.split('_', 1)[0]
        if kind not in CLASSES:
            raise ValueError(f'Unbekanntes Klassenpräfix: {path.name}')
        if custom_groups is not None:
            if path.name not in custom_groups:
                raise ValueError(f'Gruppenzuordnung fehlt: {path.name}')
            group = custom_groups[path.name]
        else:
            match = re.search(r'(\d{8})_(\d{6})', path.stem)
            if not match:
                raise ValueError(f'Kein Aufnahmezeitpunkt in {path.name}; --groups-csv verwenden.')
            time_group = match[2][:4] if group_by == 'minute' else match[2]
            group = f'{kind}_{match[1]}_{time_group}'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in hashes and hashes[digest] != (kind, group):
            raise ValueError(f'Identisches Bild in verschiedenen Klassen/Gruppen: {path.name}. Gruppen prüfen.')
        hashes[digest] = kind, group
        records.append({'Datei': path.name, 'Klasse': kind, 'Gruppe': group,
                        'SHA256': digest, 'Quelle': str(path.resolve())})
    if set(r['Klasse'] for r in records) != set(CLASSES):
        raise ValueError(f'Es werden Bilder aller Klassen benötigt: {CLASSES}')
    # Eine Gruppe darf nicht klassenübergreifend sein (verhindert unklare Splitregeln).
    group_classes = defaultdict(set)
    for row in records:
        group_classes[row['Gruppe']].add(row['Klasse'])
    if any(len(kinds) > 1 for kinds in group_classes.values()):
        raise ValueError('Gruppennamen müssen je Geräteklasse eindeutig sein.')
    return records


def prepare_data(records, run, args):
    """Gruppenweise je Klasse splitten; Bildanteile können dadurch abweichen."""
    rng = random.Random(args.seed)
    mapping = {}
    for kind in CLASSES:
        groups = sorted({r['Gruppe'] for r in records if r['Klasse'] == kind})
        if len(groups) < 3:
            raise ValueError(f'{kind}: mindestens 3 unabhängige Gruppen für train/validation/test nötig.')
        rng.shuffle(groups)
        n_test = min(len(groups) - 2, max(1, round(len(groups) * args.test_share)))
        n_val = min(len(groups) - n_test - 1,
                    max(1, round((len(groups) - n_test) * args.validation_share)))
        for index, group in enumerate(groups):
            mapping[group] = ('test' if index < n_test else
                              'validation' if index < n_test + n_val else 'train')
    for subset in ('train', 'validation', 'test'):
        for kind in CLASSES:
            (run / 'daten' / subset / kind).mkdir(parents=True)
    for row in records:
        row['Teilmenge'] = mapping[row['Gruppe']]
        shutil.copy2(row['Quelle'], run / 'daten' / row['Teilmenge'] / row['Klasse'] / row['Datei'])
    save_csv(run / 'train_test_split.csv', records)
    print('\nBilder je Klasse (gruppenweise aufgeteilt):')
    for kind in CLASSES:
        counts = Counter(r['Teilmenge'] for r in records if r['Klasse'] == kind)
        print(f'{kind:12} train={counts["train"]:3} validation={counts["validation"]:3} test={counts["test"]:3}')
    print('Gruppen überschneiden sich nicht zwischen den Teilmengen.')
    print('Automatische Zeitgruppen garantieren keine Trennung nach physischem Gerät oder Fotoserie.')
    print('Für belastbare Generalisierung eigene Gerätegruppen über --groups-csv verwenden.')


def make_model(tf, image_size, num_classes, architecture):
    """Functional API und Standardarchitektur aus Notebook-Zelle 31."""
    layers = tf.keras.layers
    inputs = tf.keras.Input(shape=(*image_size, 3), name='Eingabe')
    x = layers.Rescaling(1. / 255)(inputs)
    x = layers.RandomFlip('horizontal')(x)
    x = layers.RandomRotation(0.5)(x)
    filters = (16, 32, 64) if architecture == 'standard' else (8, 16, 32)
    for channels in filters:
        x = layers.Conv2D(channels, 3, padding='same', activation='relu')(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128 if architecture == 'standard' else 64, activation='relu')(x)
    outputs = layers.Dense(num_classes, name='Ausgabe', activation='softmax')(x)
    return tf.keras.Model(inputs, outputs, name=f'Fitness-CNN-{architecture}')


def plot_history(history, target, plt):
    # Dieselben vier Kurven wie im Notebook, zur Lesbarkeit auf zwei Achsen.
    """Zeige Accuracy und Loss für Training und Validierung."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, label in zip(axes, ('accuracy', 'loss'), ('Genauigkeit', 'Verlust')):
        for prefix, name in (('', 'Training'), ('val_', 'Validierung')):
            values = history.history[prefix + metric]
            ax.plot(range(1, len(values) + 1), values, label=name)
        ax.set(xlabel='Epoche', ylabel=label)
        ax.legend()
    fig.tight_layout()
    fig.savefig(target, dpi=160)
    plt.close(fig)


def evaluate(model, dataset, classes, directory, plt, np, pd):
    """Unvermischte Reihenfolge für Labels UND Vorhersagen ist entscheidend."""
    from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                                 precision_recall_curve, average_precision_score,
                                 accuracy_score, f1_score)
    directory.mkdir(parents=True, exist_ok=True)
    y = np.concatenate([labels.numpy() for _, labels in dataset])
    probabilities = model.predict(dataset, verbose=0)
    predicted = probabilities.argmax(axis=1)
    indices = list(range(len(classes)))
    report = classification_report(y, predicted, labels=indices, target_names=classes,
                                   output_dict=True, zero_division=0)
    print(classification_report(y, predicted, labels=indices, target_names=classes, zero_division=0))
    pd.DataFrame(report).T.to_csv(directory / 'classification_report.csv')
    rows = {'Datei': dataset.file_paths, 'Wahr': np.array(classes)[y],
            'Vorhersage': np.array(classes)[predicted]}
    rows.update({f'Wahrscheinlichkeit_{name}': probabilities[:, i] for i, name in enumerate(classes)})
    pd.DataFrame(rows).to_csv(directory / 'vorhersagen.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, normalize in zip(axes, (None, 'true')):
        ConfusionMatrixDisplay.from_predictions(
            y, predicted, labels=indices, display_labels=classes, normalize=normalize,
            ax=ax, colorbar=False, xticks_rotation=30, values_format='d' if normalize is None else '.2f')
        ax.set_title('Absolute Anzahlen' if normalize is None else 'Nach wahrer Klasse normalisiert')
    fig.tight_layout()
    fig.savefig(directory / 'confusion_matrix.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, name in enumerate(classes):
        binary = (y == i).astype(int)
        precision, recall, _ = precision_recall_curve(binary, probabilities[:, i])
        ap = average_precision_score(binary, probabilities[:, i])
        ax.plot(recall, precision, label=f'{name}: AP={ap:.3f}')
    ax.set(xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1.05),
           title='Precision-Recall: jede Klasse gegen den Rest')
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / 'precision_recall.png', dpi=160)
    plt.close(fig)
    metrics = {'accuracy': float(accuracy_score(y, predicted)),
               'macro_f1': float(f1_score(y, predicted, labels=indices, average='macro', zero_division=0)),
               'bilder': int(len(y))}
    save_json(directory / 'metriken.json', metrics)
    return metrics


def train(args, run, records, model_factory=None):
    """Trainiere die konfigurierten Modelle und speichere deren Ergebnisse.

    model_factory erlaubt Vergleichsarchitekturen, ohne das Modul zu verändern.
    """
    if model_factory is None:
        model_factory = make_model
    # Erst hier importieren: --help und --prepare-only benötigen kein TensorFlow.
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    os.environ.setdefault('MPLCONFIGDIR', str(run / 'matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import tensorflow as tf

    print('\nVerfügbare GPUs:', tf.config.list_physical_devices('GPU'))
    print('TensorFlow:', tf.__version__)
    image_size = (args.image_size, args.image_size)

    def load(subset):
        # shuffle=False sichert die Zuordnung für sämtliche Evaluationsausgaben.
        return tf.keras.utils.image_dataset_from_directory(
            run / 'daten' / subset, class_names=CLASSES, image_size=image_size,
            batch_size=args.batch_size, shuffle=False)

    train_raw, val_raw = load('train'), load('validation')
    classes = train_raw.class_names
    print('Klassen-Reihenfolge:', classes)
    save_json(run / 'model' / 'class_names_Fitness.json', classes)
    # Notebook-Zelle 27: Beispielbilder, hier gespeichert statt interaktiv angezeigt.
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for ax in axes.flat:
        ax.axis('off')
    samples = list(train_raw.unbatch().take(9))
    for ax, (image, label) in zip(axes.flat, samples):
        ax.imshow(image.numpy().astype('uint8'))
        ax.set_title(classes[int(label.numpy())])
    fig.tight_layout()
    fig.savefig(run / 'plots' / 'trainingsbeispiele.png', dpi=160)
    plt.close(fig)
    val_ds = val_raw.cache().prefetch(tf.data.AUTOTUNE)
    # Gegen die ungleichen Klassengrössen: Gewichte nur aus Training berechnen.
    counts = Counter(r['Klasse'] for r in records if r['Teilmenge'] == 'train')
    total = sum(counts.values())
    class_weight = {i: total / (len(classes) * counts[name]) for i, name in enumerate(classes)}
    print('Klassengewichte:', class_weight)
    results = []
    model_paths = {}
    for architecture in dict.fromkeys(args.architectures):
        print(f'\nTraining: {architecture}; maximal {args.epochs} Epochen')
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(args.seed)
        # Vor dem Batchen mischen: sonst würden nur klassenweise Batches rotieren.
        train_ds = (train_raw.unbatch().cache().shuffle(total, seed=args.seed)
                    .batch(args.batch_size).prefetch(tf.data.AUTOTUNE))
        model = model_factory(tf, image_size, len(classes), architecture)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
                      loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
                      metrics=['accuracy'])
        target = run / 'model' / f'model_Fitness_{architecture}.keras'
        with (run / 'model' / f'architektur_{architecture}.txt').open('w') as handle:
            model.summary(print_fn=lambda line, **kwargs: handle.write(line + '\n'))
        model.summary()
        callbacks = [tf.keras.callbacks.CSVLogger(str(run / f'history_{architecture}.csv'))]
        if args.early_stopping:
            callbacks.append(tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=args.patience, restore_best_weights=True))
        history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                            class_weight=class_weight, callbacks=callbacks)
        print('History-Schlüssel:', list(history.history))
        loss, accuracy = model.evaluate(val_ds, verbose=0)
        print(f'Validierungsverlust: {loss:.4f}; Genauigkeit: {accuracy:.4f}')
        model.save(target)
        model_paths[architecture] = target
        plot_history(history, run / 'plots' / f'trainingskurven_{architecture}.png', plt)
        metrics = evaluate(model, val_raw, classes, run / 'validation' / architecture, plt, np, pd)
        results.append({'Architektur': architecture, 'Parameter': model.count_params(),
                        'Epochen': len(history.history['loss']), 'val_loss': float(loss), **metrics})
    comparison = pd.DataFrame(results).sort_values(['macro_f1', 'val_loss'], ascending=[False, True])
    comparison.to_csv(run / 'modellvergleich.csv', index=False)
    print('\nModellvergleich (ausschliesslich Validierung):\n', comparison.to_string(index=False))
    best = str(comparison.iloc[0]['Architektur'])
    shutil.copy2(model_paths[best], run / 'model' / 'model_Fitness.keras')
    save_json(run / 'model' / 'auswahl.json', {'Architektur': best, 'Kriterium': 'val_macro_f1, dann val_loss'})
    # Laden wie in Zelle 56; gleichzeitig kontrollieren, dass Speichern funktioniert.
    loaded = tf.keras.models.load_model(run / 'model' / 'model_Fitness.keras')
    probe = next(iter(val_raw))[0]
    original = tf.keras.models.load_model(model_paths[best])
    np.testing.assert_allclose(loaded.predict(probe, verbose=0), original.predict(probe, verbose=0), atol=1e-6)
    print('Gespeichertes Modell erfolgreich geladen und Vorhersagen geprüft.')
    if args.evaluate_test:
        print('\nFinale Testauswertung des anhand der Validierung gewählten Modells:')
        evaluate(loaded, load('test'), classes, run / 'test_evaluation', plt, np, pd)
        print('Testwerte beschreiben diesen Datensatz; App-Eignung erfordert weitere Praxistests.')
    else:
        print('Testbilder bleiben unangetastet. Finale Auswertung optional mit --evaluate-test.')


def main():
    """Bereite einen neuen Lauf vor und starte gegebenenfalls das Training."""
    args = arguments()
    records = collect_images(args.input, args.groups_csv, args.group_by)
    run = args.output / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run.mkdir(parents=True, exist_ok=False)
    for name in ('plots', 'model'):
        (run / name).mkdir()
    save_json(run / 'konfiguration.json', {key: str(value) if isinstance(value, Path) else value
                                          for key, value in vars(args).items()})
    print('Ausgabeordner:', run)
    prepare_data(records, run, args)
    if not args.prepare_only:
        try:
            train(args, run, records)
        except ModuleNotFoundError as error:
            raise SystemExit(f'Abhängigkeit fehlt: {error.name}. Installation: '
                             'python -m pip install -r requirements-training.txt') from error
    print('Fertig. Ergebnisse:', run)


if __name__ == '__main__':
    main()
