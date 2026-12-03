from pathlib import Path
import csv,json,os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,classification_report
run=Path(__file__).resolve().parent.parent
out=Path(__file__).resolve().parent
names=['dumbbells','kettlebell','wallball']; labels=['Kurzhantel','Kettlebell','Wallball']
model=tf.keras.models.load_model(run/'model/model_Fitness_klein.keras')
fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
results={}
for ax,subset in zip(axes,['train','test']):
 ds=tf.keras.utils.image_dataset_from_directory(run/'daten'/subset,class_names=names,image_size=(64,64),batch_size=32,shuffle=False)
 y=[]; pred=[]; probs=[]
 for images,targets in ds:
  p=np.asarray(model(images,training=False));y.extend(targets.numpy().tolist());pred.extend(p.argmax(axis=1).tolist());probs.extend(p.tolist())
 m=confusion_matrix(y,pred,labels=range(3));r=classification_report(y,pred,labels=range(3),target_names=names,output_dict=True,zero_division=0);results[subset]=r
 with (out/f'vorhersagen_{subset}.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f);w.writerow(['Datei','Tatsaechlich','Vorhersage']+['p_'+n for n in names]);w.writerows([[str(Path(path).name),names[a],names[b],*p] for path,a,b,p in zip(ds.file_paths,y,pred,probs)])
 with (out/f'konfusionsmatrix_{subset}.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f);w.writerow(['Tatsaechlich / Vorhersage']+labels);w.writerows([[name,*row] for name,row in zip(labels,m.tolist())])
 ax.imshow(m,cmap='Blues',vmin=0,vmax=int(m.max()))
 for i in range(3):
  for j in range(3):ax.text(j,i,str(m[i,j]),ha='center',va='center',fontsize=15,color='white' if m[i,j]>m.max()/2 else 'black')
 ax.set(xticks=range(3),yticks=range(3),xticklabels=labels,yticklabels=labels,xlabel='Vorhergesagte Klasse',ylabel='Tatsächliche Klasse',title=f'{"Training" if subset=="train" else "Test"} (n={len(y)})');ax.tick_params(axis='x',rotation=20)
 print(subset,'matrix',m.tolist(),'accuracy',r['accuracy'])
fig.suptitle('Kleines Modell ohne Augmentation – Trainings- und Testdaten');fig.savefig(out/'konfusionsmatrix_train_test.png',dpi=200)
(out/'metriken.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
