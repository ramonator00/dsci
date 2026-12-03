from pathlib import Path
from types import SimpleNamespace
import csv,json,shutil,sys
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
import fitness_training as ft
base=root/'training_output/20261101_095436_461462'
run=Path(__file__).resolve().parent
for name in ('plots','model'): (run/name).mkdir(exist_ok=False)
shutil.copytree(base/'daten',run/'daten',ignore=shutil.ignore_patterns('test'))
shutil.copy2(base/'train_test_split.csv',run/'train_test_split.csv')
config=json.loads((base/'konfiguration.json').read_text())
config.update({'architectures':['standard'],'evaluate_test':False,'modellvariante':'groesser_vier_conv_mehr_parameter','augmentation':True,'vergleichslauf':str(base),'hinweis':'standard als interner Schleifenschluessel; Modell ist groesser_vier_conv_mehr_parameter'})
(run/'konfiguration.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8')
with (run/'train_test_split.csv').open(newline='',encoding='utf-8') as f: records=list(csv.DictReader(f))
def make_model(tf,image_size,num_classes,architecture):
 layers=tf.keras.layers
 inputs=tf.keras.Input(shape=(*image_size,3),name='Eingabe')
 x=layers.Rescaling(1./255)(inputs)
 x=layers.RandomFlip('horizontal')(x)
 x=layers.RandomRotation(0.5)(x)
 for i,channels in enumerate((16,32,64,128)):
  x=layers.Conv2D(channels,3,padding='same',activation='relu')(x)
  if i < 3: x=layers.MaxPooling2D()(x)
 x=layers.Flatten()(x)
 x=layers.Dense(128,activation='relu')(x)
 outputs=layers.Dense(num_classes,name='Ausgabe',activation='softmax')(x)
 return tf.keras.Model(inputs,outputs,name='Fitness-CNN-groesser-vier-conv')
ft.make_model=make_model
ft.train(SimpleNamespace(**config),run,records)
