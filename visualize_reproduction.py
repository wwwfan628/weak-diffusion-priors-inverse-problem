"""Render saved reconstructions; no model loading or GPU computation."""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DOMAINS=['celeba','bedroom','church']
NAMES={'celeba':'CelebA','bedroom':'Bedroom','church':'Church'}

def array(path,measurement=False,recon_range='zero_one'):
    x=np.load(path,allow_pickle=False).squeeze()
    if x.ndim==3 and x.shape[0] in (1,3): x=x.transpose(1,2,0)
    if x.ndim not in (2,3) or not np.isfinite(x).all(): raise ValueError(f'Invalid image: {path}, {x.shape}')
    if measurement or recon_range=='minus_one_one': x=(x+1)/2
    return np.clip(x,0,1)

def locate(folder,stem,suffixes):
    for suffix in suffixes:
        p=folder/(stem+suffix)
        if p.is_file(): return p
    raise FileNotFoundError(f'{folder}: expected {stem} with one of {suffixes}')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('reproduction_results')); p.add_argument('--data',type=Path,default=Path('/home/x_yiflu/dataset/Datasets/data_paper')); p.add_argument('--out',type=Path,default=Path('presentation_assets/qualitative')); p.add_argument('--ids',nargs='+',default=['00000']); p.add_argument('--dps-range',choices=['zero_one','minus_one_one'],default='zero_one'); p.add_argument('--strict-measurements',action='store_true'); args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    def base(method,prior,dataset,task): return args.root/method/prior/dataset/task
    def measurement(b,stem): return locate(b/'measure',stem,['_measure.npy','_measurement.npy'])
    def recon(b,stem,method):
        folder=b/'recon'; path=locate(folder,stem,['_recon.npy'] if method=='dps' else ['_es_recon.npy']); prefix='final_' if method=='dps' else 'es_final_'
        with np.load(folder/(stem+'_metrics.npz')) as z: label=f"{float(z[prefix+'psnr']):.2f} dB | LPIPS {float(z[prefix+'lpips']):.3f}"
        return array(path,recon_range=args.dps_range if method=='dps' else 'zero_one'),label
    def render(task,kind,stem):
        cols=['Ground truth','Measurement','DPS','CelebA prior','Bedroom prior','Church prior'] if kind=='cross_domain' else ['Ground truth','Measurement','DMPlug','Ours']
        fig,axes=plt.subplots(3,len(cols),figsize=(2.65*len(cols),8.2),squeeze=False)
        mismatches=[]
        for i,d in enumerate(DOMAINS):
            gt=np.asarray(Image.open(args.data/d/(stem+'.png')).convert('RGB'))/255.; ref=base('ours',d,d,task); mp=measurement(ref,stem); raw=np.load(mp)
            methods=[('dps',d)]+[('ours',prior) for prior in DOMAINS] if kind=='cross_domain' else [('dmplug',d),('ours',d)]
            images=[(gt,''),(array(mp,measurement=True),'')]
            for method,prior in methods:
                b=base(method,prior,d,task); other=np.load(measurement(b,stem)); same=raw.shape==other.shape and np.allclose(raw,other,rtol=0,atol=1e-6)
                if not same: mismatches.append(f'{d}/{method}/{prior}');
                im,label=recon(b,stem,method); images.append((im,label+(' *' if not same else '')))
            for j,(im,label) in enumerate(images):
                ax=axes[i,j]; ax.imshow(im,cmap='gray' if im.ndim==2 else None,interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values(): s.set_visible(False)
                if i==0: ax.set_title(cols[j],fontsize=12,fontweight='bold')
                if j==0: ax.set_ylabel(NAMES[d],fontsize=12,fontweight='bold')
                if label: ax.set_xlabel(label,fontsize=9)
        if mismatches:
            msg=f'{task}/{stem}: measurement mismatch: '+', '.join(mismatches)
            if args.strict_measurements: plt.close(fig); raise ValueError(msg)
            print('WARNING:',msg); fig.text(.5,.015,'* Measurement differs from the displayed matched-prior measurement.',ha='center',fontsize=10)
        fig.tight_layout(rect=[0,.04,1,1]); name=args.out/f'{kind}_{task}_{stem}'
        for ext in ['png','pdf']: fig.savefig(name.with_suffix('.'+ext),dpi=300,bbox_inches='tight',facecolor='white')
        plt.close(fig); print('Saved',name)
    for stem in args.ids:
        for task,kind in [('inpainting','cross_domain'),('super','cross_domain'),('inpainting','dmplug'),('nonlinear','dmplug')]: render(task,kind,stem)
if __name__=='__main__': main()
