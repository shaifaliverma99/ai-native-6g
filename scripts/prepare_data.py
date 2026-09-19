import os,pathlib as _pl; os.chdir(_pl.Path(__file__).resolve().parents[1])  # all relative paths are project-root relative
import argparse, pathlib, sys, joblib, numpy as np
from sklearn.preprocessing import StandardScaler
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from src.data import load_primary,features
from src.config import get as cfg

# Why this is not a plain chronological cut
# ------------------------------------------
# The trace is a single day of blocky regimes: per-decile target means swing from 223
# to 11046 Mbps. A chronological 70/15/15 cut therefore handed each split a different
# distribution -- val target variance was 0.12x train's -- and the forecaster scored
# R2 = -1.21 while naive persistence scored +0.37 on the same rows.
#
# We instead assign contiguous blocks to splits on a rotating cycle. A FIXED cycle
# aliases against the ~1576-row regimes (a 20x160 cycle gave val var ratio 0.13), so
# the val/test slots advance by SHIFT blocks each cycle, which sweeps them across all
# phases. Time order is preserved inside every block, and train_forecaster.py builds
# windows strictly within a block, so no sample spans a split boundary.
#
# Honest scope: required_bandwidth autocorrelation is 0.95 at lag 1 and still 0.89 at
# lag 120, so no purge width decorrelates neighbouring blocks. PURGE is a guard band
# against boundary adjacency, not a decorrelation device. These splits therefore
# measure one-step-ahead nowcasting skill (the last 12 samples are genuinely available
# at inference time), NOT extrapolation into an unseen future regime. For a
# cross-regime generalization claim you need a multi-day trace and a chronological cut.
CYCLE=10; SHIFT=7; N_TRAIN=7; N_VAL=2   # per 10 blocks: 7 train / 2 val / 1 test

def assign(n_blocks):
    lab=np.empty(n_blocks,dtype=object)
    for i in range(n_blocks):
        g,idx=divmod(i,CYCLE)
        o=(idx+g*SHIFT)%CYCLE      # rotate the slot layout each cycle to kill aliasing
        lab[i]='train' if o<N_TRAIN else ('val' if o<N_TRAIN+N_VAL else 'test')
    return lab

def main():
    W=cfg('forecast').get('window',12)      # keep the guard tied to the forecast window
    p=argparse.ArgumentParser()
    p.add_argument('--block',type=int,default=60,help='rows per contiguous block')
    p.add_argument('--purge',type=int,default=W,help='guard rows dropped at each block start (default: forecast window)')
    a=p.parse_args()
    # A block must survive the purge and still hold a full window plus one target,
    # otherwise the split silently yields zero training samples.
    if a.block-a.purge<=W:
        raise SystemExit(f'--block {a.block} too small: after --purge {a.purge} it leaves '
                         f'{a.block-a.purge} rows, which cannot form a {W}-step window + target. '
                         f'Need block > purge + {W}.')
    out=pathlib.Path('data/processed'); out.mkdir(parents=True,exist_ok=True)
    df=load_primary(); x,cols=features(df); x=x.reset_index(drop=True)
    x['block']=np.arange(len(x))//a.block
    x=x[x.groupby('block').cumcount()>=a.purge].copy()
    x['split']=assign(int(x.block.max())+1)[x.block.values]

    parts={k:x[x.split==k].copy() for k in ['train','val','test']}
    sc=StandardScaler(); sc.fit(parts['train'][cols])
    for z in parts.values(): z[cols]=sc.transform(z[cols])
    ti=cols.index('required'); m,s=float(sc.mean_[ti]),float(sc.scale_[ti])
    joblib.dump({'scaler':sc,'cols':cols,'target':'required','target_mean':m,'target_scale':s,
                 'block':a.block,'purge':a.purge,'cycle':CYCLE,'shift':SHIFT},out/'preprocess.joblib')
    for name,z in parts.items(): z.to_csv(out/f'{name}.csv',index=False)

    print('rows',len(df),'kept',len(x),f'(purged {len(df)-len(x)} guard rows at {int(x.block.max())+1} block starts)')
    print('split rows',{k:len(v) for k,v in parts.items()})
    # The whole point of the fix: the three splits must be comparable.
    for name,z in parts.items():
        r=z['required']*s+m
        print(f'  {name:5s} required Mbps mean {r.mean():8.1f} std {r.std():8.1f} blocks {z.block.nunique():4d}')
    tv=parts['train']['required'].var()
    print('  variance ratio vs train: '
          f"val {parts['val']['required'].var()/tv:.3f} test {parts['test']['required'].var()/tv:.3f}"
          '  (chronological cut was val 0.123)')

if __name__=='__main__': main()
