from pathlib import Path
import csv, json, os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import numpy as np
import tensorflow as tf
root=Path(__file__).resolve().parents[2]
out=Path(__file__).resolve().parent
names=['dumbbells','kettlebell','wallball']
labels={'db-1.png':'dumbbells','db.png':'dumbbells','dumbbell.png':'dumbbells','kettlebells-1.jpeg':'kettlebell','kettlebells.jpg':'kettlebell','wallballs.png':'wallball','kb.jpeg':'dumbbells','kb-1.jpeg':'dumbbells','kb-2.jpeg':'kettlebell','kb-3.jpeg':'kettlebell','kb-4.jpeg':'kettlebell','wallball.jpeg':'wallball','wallball-1.jpeg':'wallball','both.png':'mehrere Klassen','langhantel.png':'unbekannte Klasse'}
models=[('standard_mit',root/'training_output/20261101_095436_461462/model/model_Fitness_standard.keras'),('klein_mit',root/'training_output/20261101_095436_461462/model/model_Fitness_klein.keras'),('standard_ohne',root/'training_output/vergleich_ohne_augmentation_20261128/model/model_Fitness_standard.keras'),('klein_ohne',root/'training_output/vergleich_ohne_augmentation_20261128/model/model_Fitness_klein.keras')]
rows=[]
for model_name,path in models:
 model=tf.keras.models.load_model(path)
 for filename,label in labels.items():
  img=tf.keras.utils.load_img(root/'verallgemeinerung'/filename,color_mode='rgb',target_size=(64,64),interpolation='bilinear')
  arr=tf.keras.utils.img_to_array(img)
  probs=np.asarray(model(arr[None,...],training=False))[0]
  predicted=names[int(np.argmax(probs))]
  row={'modell':model_name,'datei':filename,'soll':label,'vorhersage':predicted,'korrekt':int(label==predicted) if label in names else '', **{f'p_{name}':float(p) for name,p in zip(names,probs)}}
  rows.append(row)
with (out/'vorhersagen.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
(out/'konfiguration.json').write_text(json.dumps({'tensorflow':tf.__version__,'eingabe':'vollständige Originalbilder ohne Freistellung','bildformat':'RGB 64x64, bilineare Skalierung','evaluation':'13 eindeutig zuordenbare Bilder; 2 zusätzliche nicht eindeutige oder unbekannte Bilder; kb.jpeg und kb-1.jpeg anhand Bildinhalt als Kurzhanteln eingeordnet','klassenreihenfolge':names,'modelle':{name:str(p.relative_to(root)) for name,p in models}},ensure_ascii=False,indent=2),encoding='utf-8')
for name,_ in models:
 rr=[r for r in rows if r['modell']==name]; print('\n',name,'korrekt',sum(r['korrekt']==1 for r in rr),'/ 13')
 for r in rr: print(r['datei'],r['soll'],r['vorhersage'],round(max(r['p_'+n] for n in names),4))
