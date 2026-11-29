from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PAPER = {
3: [[31.98,.14,.88,27.97,.23,.82,24.15,.25,.73],[33.78,.15,.91,27.78,.27,.83,23.56,.36,.72],[32.76,.17,.90,28.88,.20,.87,24.22,.28,.75],[32.62,.16,.90,28.66,.21,.86,24.93,.23,.77],[26.82,.22,.74,22.95,.39,.64,20.28,.36,.52],[31.27,.18,.86,25.88,.35,.74,22.68,.41,.63],[30.34,.22,.84,26.59,.25,.78,22.86,.33,.65],[30.10,.22,.84,26.30,.27,.77,23.09,.27,.67]],
4: [[33.784,.147,.915,32.778,.189,.892],[24.927,.234,.771,24.957,.246,.771],[28.883,.201,.867,28.271,.255,.836],[25.21,.27,.74,24.85,.28,.73],[20.88,.39,.56,20.48,.42,.53],[22.67,.39,.64,22.21,.41,.63]],
5: [[22.034,22.394,22.048,22.404],[24.825,25.595,24.854,25.596],[24.724,24.843,24.743,24.844],[28.669,29.156,28.559,29.162]]}
DATASETS=['CelebA','Bedroom','Church']
METRICS=['PSNR','LPIPS','SSIM']
KEYS={3:['Task','Method','Prior'],4:['Task','Dataset'],5:['Task','Dataset']}
ROWS={3:[(t,m,p) for t in ['Inpainting','Super-Resolution'] for m,p in [('DPS','in-domain'),('Ours','CelebA'),('Ours','Bedroom'),('Ours','Church')]],4:[(t,d) for t in ['Inpainting','Nonlinear'] for d in ['CelebA','Church','Bedroom']],5:[(t,d) for t in ['Gaussian','Inpainting'] for d in ['Church','Bedroom']]}
COLS={3:[f'{d}_{m}' for d in DATASETS for m in METRICS],4:[f'{d}_{m}' for d in ['Ours','DMPlug'] for m in METRICS],5:['adam_variance','adam_holdout','adamsphere_variance','adamsphere_holdout']}

def save(fig,path):
    for ext in ['png','pdf']: fig.savefig(path.with_suffix('.'+ext),dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)

def bars(labels,a,b,title,ylabel,path):
    fig,ax=plt.subplots(figsize=(11,4.2)); x=np.arange(len(labels)); w=.36
    ax.bar(x-w/2,a,w,label='Original'); ax.bar(x+w/2,b,w,label='Reproduced')
    ax.set_xticks(x,labels); ax.set_ylabel(ylabel); ax.set_title(title); ax.axhline(0,color='gray',lw=.7); ax.legend(frameon=False); ax.spines[['top','right']].set_visible(False); fig.tight_layout(); save(fig,path)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--summary',type=Path,default=Path('reproduction_summary')); p.add_argument('--out',type=Path,default=Path('presentation_assets')); args=p.parse_args()
    td=args.out/'tables'; q=args.out/'quantitative'; td.mkdir(parents=True,exist_ok=True); q.mkdir(parents=True,exist_ok=True)
    pairs={}
    for n in [3,4,5]:
        keys,cols=KEYS[n],COLS[n]; original=pd.DataFrame(ROWS[n],columns=keys); original[cols]=np.array(PAPER[n]); original=original.set_index(keys)
        r=pd.read_csv(args.summary/f'table{n}_reproduced.csv').set_index(keys)
        if not r.index.is_unique or set(r.index)!=set(original.index): raise ValueError(f'Table {n}: unexpected row keys')
        r=r.loc[original.index,cols].astype(float)
        if not np.isfinite(r.to_numpy()).all(): raise ValueError(f'Table {n}: nonfinite values')
        original.to_csv(td/f'table{n}_original.csv'); r.to_csv(td/f'table{n}_reproduced.csv'); (r-original).to_csv(td/f'table{n}_delta.csv')
        pd.concat({'Original':original,'Reproduced':r,'Delta (reproduced - original)':r-original},axis=1).to_csv(td/f'table{n}_comparison.csv')
        pairs[n]=(original,r)
        fig,axes=plt.subplots(2,1,figsize=(15,7 if n==3 else 5.5))
        for ax,frame,label in zip(axes,[original,r],['Original paper','Reproduced results']):
            ax.axis('off'); ax.set_title(label,loc='left',fontweight='bold'); f=frame.reset_index(); f[cols]=f[cols].map(lambda v:f'{v:.3f}') if hasattr(f[cols],'map') else f[cols].applymap(lambda v:f'{v:.3f}')
            tab=ax.table(cellText=f.values,colLabels=f.columns,cellLoc='center',bbox=[0,0,1,.88]); tab.auto_set_font_size(False); tab.set_fontsize(8 if n==3 else 10)
            for (i,j),cell in tab.get_celld().items():
                cell.set_edgecolor('#d4dbe3'); cell.set_linewidth(.5); cell.set_facecolor('#e8eef5' if i==0 else ('#f4f6f8' if i%2==0 else 'white'))
                if i==0: cell.set_text_props(weight='bold')
        fig.tight_layout(); save(fig,td/f'table{n}_comparison')
    a,b=pairs[3]; settings=[(t,d) for t in ['Inpainting','Super-Resolution'] for d in DATASETS]; labels=[('Inp.' if t=='Inpainting' else 'SR')+'\n'+d for t,d in settings]
    bars(labels,*[[f.loc[(t,'Ours',d),d+'_PSNR'] for t,d in settings] for f in [a,b]],'Table 3: In-domain reconstruction','PSNR (dB)',q/'table3_original_vs_reproduced')
    # All cross-domain PSNR differences against the matched DPS baseline.
    for t in ['Inpainting','Super-Resolution']:
        labels=[f'{d}\n{p} prior' for d in DATASETS for p in DATASETS if d!=p]
        bars(labels,*[[f.loc[(t,'Ours',p),d+'_PSNR']-f.loc[(t,'DPS','in-domain'),d+'_PSNR'] for d in DATASETS for p in DATASETS if d!=p] for f in [a,b]],f'Table 3: {t} — mismatched prior vs. DPS','PSNR gain (dB)',q/f'table3_cross_domain_{t.lower()}')
    a,b=pairs[4]; labels=[('Inp.' if t=='Inpainting' else 'Nonlinear')+'\n'+d for t,d in a.index]
    for m in METRICS:
        sign=-1 if m=='LPIPS' else 1
        bars(labels,*[sign*(f['Ours_'+m]-f['DMPlug_'+m]) for f in [a,b]],f'Table 4: Improvement over DMPlug',m+' improvement'+(' (dB)' if m=='PSNR' else ''),q/f'table4_dmplug_{m.lower()}')
    a,b=pairs[5]; labels=[t+'\n'+d for t,d in a.index]
    bars(labels,*[((f.adam_holdout-f.adam_variance)+(f.adamsphere_holdout-f.adamsphere_variance))/2 for f in [a,b]],'Table 5: HoldoutTopK vs. variance','Mean PSNR gain (dB)',q/'table5_holdout_improvement')
    bars(labels,*[((f.adamsphere_holdout-f.adam_holdout)+(f.adamsphere_variance-f.adam_variance))/2 for f in [a,b]],'Table 5: AdamSphere vs. Adam','Mean PSNR gain (dB)',q/'table5_optimizer_comparison')
    print('Saved tables and figures to',args.out)
if __name__=='__main__': main()
