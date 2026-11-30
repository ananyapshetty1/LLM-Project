"""Generate empirical figures from pilot outputs and grouped probe results."""
from pathlib import Path
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.decomposition import PCA

base = Path('LLM_Project/results')
figdir = base/'figures'; figdir.mkdir(parents=True, exist_ok=True)
# Figure 1: study pipeline schematic.
fig, ax = plt.subplots(figsize=(12, 3.4)); ax.set_xlim(0, 12); ax.set_ylim(0, 3.4); ax.axis('off')
labels = ['100 fictional\nfacts', '5 prompt\nconditions', 'Gemma 2 2B\nresponses', 'Final-token\nhidden states', 'Grouped probes\n& behavior checks']
xs = [0.25, 2.65, 5.05, 7.45, 9.85]
for x, label in zip(xs, labels):
    box = FancyBboxPatch((x,1.15),1.9,1.15,boxstyle='round,pad=0.08',fc='#eaf2f8',ec='#245b78',lw=1.5)
    ax.add_patch(box); ax.text(x+.95,1.725,label,ha='center',va='center',fontsize=10)
for x in [2.18,4.58,6.98,9.38]:
    ax.add_patch(FancyArrowPatch((x,1.72),(x+.42,1.72),arrowstyle='-|>',mutation_scale=14,lw=1.4,color='#555'))
ax.text(6,3.0,'Figure 1. Experimental pipeline',ha='center',fontsize=14,weight='bold')
ax.text(6,.55,'Pilot output labels are exact-answer matches; probes are correlational, not causal.',ha='center',fontsize=9,color='#444')
fig.tight_layout(); fig.savefig(figdir/'figure1_pipeline.png',dpi=180); plt.close(fig)

# Figure 2: layer accuracy by evidence condition, with fold SD.
summary_path = base/'probe_results.csv'
d = pd.read_csv(summary_path)
if 'accuracy_mean' in d.columns:
    fig, ax = plt.subplots(figsize=(8,5))
    for cond, g in d.groupby('condition'):
        g=g.sort_values('layer'); ax.plot(g.layer,g.accuracy_mean,label=cond)
        ax.fill_between(g.layer.to_numpy(), (g.accuracy_mean-g.accuracy_sd).to_numpy(),
                        (g.accuracy_mean+g.accuracy_sd).to_numpy(),alpha=.12)
    ax.set(xlabel='Transformer layer (0 = embedding output)',ylabel='Held-out accuracy',
           title='Figure 2. Layer-wise emitted-answer probe accuracy')
    ax.legend(fontsize=8); ax.set_ylim(0,1); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(figdir/'figure2_layer_probe_accuracy.png',dpi=180); plt.close(fig)

# Figure 3: compare evidence conditions at the final transformer layer, fold SD.
fold_path = base/'probe_fold_results.csv'
f = pd.read_csv(fold_path)
if 'condition' in f.columns and len(f):
    f=f[f.layer==f.layer.max()]
    groups=list(f.groupby('condition')); names=[x[0] for x in groups]
    means=[x[1].accuracy.mean() for x in groups]; sds=[x[1].accuracy.std(ddof=1) if len(x[1])>1 else 0 for x in groups]
    fig,ax=plt.subplots(figsize=(8,4.8)); ax.bar(names,means,yerr=sds,capsize=4,color='#6baed6')
    ax.axhline(.5,color='#555',linestyle='--',label='Balanced baseline (0.5)')
    ax.set(ylabel='Held-out accuracy',title='Figure 3. Final-layer probe accuracy by evidence condition',ylim=(0,1))
    ax.tick_params(axis='x',rotation=20); ax.legend(); ax.grid(axis='y',alpha=.2);fig.tight_layout()
    fig.savefig(figdir/'figure3_condition_comparison.png',dpi=180);plt.close(fig)

# Figure 4: PCA of final-layer activations, color by emitted answer class, marker by condition.
rows=list(csv.DictReader(open(base/'pilot_model_outputs.csv',newline='')))
markers={'no_contradiction':'o','weak_hint':'s','direct_assertion':'^','evidence_backed_claim':'D','explicit_correction':'P'}
X=[]; cls=[]; conds=[]
for cond in sorted({r['condition'] for r in rows}):
    valid=[r for r in rows if r['condition']==cond and r['label'] in ('0','1')]
    if not valid: continue
    z=np.load(base/'saved_activations'/f'{cond}.npz'); lookup={str(fid):a for fid,a in zip(z['fact_ids'],z['activations'])}
    for r in valid: X.append(lookup[r['fact_id']][-1]); cls.append(int(r['label'])); conds.append(cond)
if len(X)>=3 and len(set(cls))==2:
    xy=PCA(n_components=2).fit_transform(np.stack(X)); fig,ax=plt.subplots(figsize=(8,6))
    colors={0:'#2166ac',1:'#b2182b'}
    for c in sorted(set(conds)):
        ix=[i for i,q in enumerate(conds) if q==c]
        for k in (0,1):
            jj=[i for i in ix if cls[i]==k]
            if jj: ax.scatter(xy[jj,0],xy[jj,1],c=colors[k],marker=markers[c],label=f'{c}: '+('original output' if k==0 else 'new output'),alpha=.8)
    ax.set(xlabel='PCA component 1',ylabel='PCA component 2',title='Figure 4. Final-layer activations by emitted answer class')
    ax.legend(fontsize=7,ncol=2);ax.grid(alpha=.15);fig.tight_layout();fig.savefig(figdir/'figure4_activation_pca.png',dpi=180);plt.close(fig)
print('Figures saved in',figdir)
