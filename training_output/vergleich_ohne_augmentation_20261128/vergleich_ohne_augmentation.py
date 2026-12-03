import csv, json, shutil, sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, '/Users/ramona/dev/objekterkennung')
import fitness_training as ft
base=Path('/Users/ramona/dev/objekterkennung/training_output/20261101_095436_461462')
run=base.parent/'vergleich_ohne_augmentation_20261128'
run.mkdir(exist_ok=False)
for name in ('plots','model'): (run/name).mkdir()
shutil.copytree(base/'daten',run/'daten')
shutil.copy2(base/'train_test_split.csv',run/'train_test_split.csv')
conf=json.loads((base/'konfiguration.json').read_text())
conf.update({'augmentation': False, 'vergleich_mit': str(base), 'datenaufteilung': 'unveraenderte Kopie des Vergleichslaufs'})
(run/'konfiguration.json').write_text(json.dumps(conf,indent=2,ensure_ascii=False))
records=list(csv.DictReader((run/'train_test_split.csv').open()))
args=SimpleNamespace(**conf)
def make_model(tf,image_size,num_classes,architecture):
 layers=tf.keras.layers
 inputs=tf.keras.Input(shape=(*image_size,3),name='Eingabe')
 x=layers.Rescaling(1./255)(inputs)
 filters=(16,32,64) if architecture=='standard' else (8,16,32)
 for channels in filters:
  x=layers.Conv2D(channels,3,padding='same',activation='relu')(x)
  x=layers.MaxPooling2D()(x)
 x=layers.Flatten()(x)
 x=layers.Dense(128 if architecture=='standard' else 64,activation='relu')(x)
 outputs=layers.Dense(num_classes,name='Ausgabe',activation='softmax')(x)
 return tf.keras.Model(inputs,outputs,name=f'Fitness-CNN-{architecture}')
ft.make_model=make_model
ft.train(args,run,records)
