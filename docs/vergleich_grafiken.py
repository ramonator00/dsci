from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'docs'
runs=[('Klein, mit Augmentation','20261101_095436_461462','klein','#2b8cbe'),('Standard, mit Augmentation','20261101_095436_461462','standard','#08519c'),('Grösser, mit Augmentation','vergleich_groesser_mehr_parameter_20261203','standard','#54278f'),('Klein, ohne Augmentation','vergleich_ohne_augmentation_20261128','klein','#fc8d59'),('Standard, ohne Augmentation','vergleich_ohne_augmentation_20261128','standard','#b30000')]
fig,axs=plt.subplots(2,2,figsize=(13,8),layout='constrained',sharex=True)
for label,run,model,color in runs:
 with (ROOT/'training_output'/run/f'history_{model}.csv').open(newline='') as f: rows=list(csv.DictReader(f))
 for ax,key in zip(axs.flat,['accuracy','val_accuracy','loss','val_loss']):ax.plot([int(r['epoch'])+1 for r in rows],[float(r[key]) for r in rows],label=label,color=color,linewidth=1.5)
for ax,title in zip(axs.flat,['Training: Accuracy','Validierung: Accuracy','Training: Loss','Validierung: Loss']):ax.set(title=title,xlabel='Epoche',xlim=(1,40));ax.grid(alpha=.25)
for ax in axs[0]:ax.set_ylim(0,1.05)
h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=3,frameon=False);fig.suptitle('Trainingsverläufe der fünf Modellvarianten',fontsize=15)
fig.savefig(OUT/'trainingsverlaeufe.png',dpi=180);plt.close(fig)
files=[ROOT/'verallgemeinerung_auswertung/20261129_erweitert/vorhersagen.csv',ROOT/'verallgemeinerung_auswertung/20261203_groesser/vorhersagen.csv']
rows=[]
for f in files:
 with f.open(newline='',encoding='utf-8') as h:rows.extend(csv.DictReader(h))
models=[('klein_mit','Klein\nmit Aug.'),('standard_mit','Standard\nmit Aug.'),('groesser_mit','Grösser\nmit Aug.'),('klein_ohne','Klein\nohne Aug.'),('standard_ohne','Standard\nohne Aug.')]
classes=[('dumbbells','Kurzhantel'),('kettlebell','Kettlebell'),('wallball','Wallball')]
fig,ax=plt.subplots(figsize=(10,5),layout='constrained');x=np.arange(len(models)); width=.24
for i,(code,label) in enumerate(classes):
 vals=[]
 for m,_ in models:
  rs=[r for r in rows if r['modell']==m and r['soll']==code];vals.append(sum(r['korrekt']=='1' for r in rs))
 bars=ax.bar(x+(i-1)*width,vals,width,label=label);ax.bar_label(bars,padding=3)
ax.set(xticks=x,xticklabels=[l for _,l in models],ylabel='Korrekt klassifizierte Bilder',ylim=(0,6),title='Zusätzliche, nicht freigestellte Bilder (13 Bilder)');ax.legend(title='Klasse: 5 / 5 / 3 Bilder',ncol=3,loc='upper center');ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True));ax.grid(axis='y',alpha=.2);fig.savefig(OUT/'generalisierung_vergleich.png',dpi=180)
