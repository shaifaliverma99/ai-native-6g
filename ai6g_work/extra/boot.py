import glob,numpy as np,pandas as pd
rng=np.random.default_rng(0)
def twoway(M,Mo=None,B=20000):
    n,m=M.shape; out=np.empty(B); g=np.empty(B)
    for b in range(B):
        r=rng.integers(0,n,n); c=rng.integers(0,m,m); out[b]=M[np.ix_(r,c)].mean()
        if Mo is not None: g[b]=out[b]/Mo[c].mean()
    return (np.percentile(out,[2.5,97.5]), np.percentile(g,[2.5,97.5])) if Mo is not None else np.percentile(out,[2.5,97.5])
def block(dq,fl,orc):
    """dq: long df (seed_train, seed, episode, reward); fl/orc: Series indexed (seed,episode). returns matrices train_seed x eval_seed of mean paired diff"""
    ts=sorted(dq.seed_train.unique()); es=sorted(dq.seed.unique()); Md=np.empty((len(ts),len(es))); Mg=np.empty(len(es))
    for i,t in enumerate(ts):
        g=dq[dq.seed_train==t].set_index(['seed','episode']).reward
        for j,e in enumerate(es):
            a=g.xs(e,level='seed'); f=fl.xs(e,level='seed'); o=orc.xs(e,level='seed')
            Md[i,j]=(a-f).mean(); Mg[j]=(o-f).mean()
    return Md,Mg
rows=[]
R=pd.concat([pd.read_csv(f) for f in glob.glob('out3/ref_*.csv')]); D=pd.concat([pd.read_csv(f) for f in glob.glob('out3/dqn_*.csv')])
for cell in ['real_0.0','1_0.0','inf_0.0','1_0.9','regime95']:
    for split in ['eval','heldout']:
        r=R[(R.cell==cell)&(R.split==split)]; d=D[(D.cell==cell)&(D.split==split)]
        fl=r[r.policy=='floor'].set_index(['seed','episode']).reward; orc=r[r.policy=='oracle'].set_index(['seed','episode']).reward
        Md,Mo=block(d,fl,orc); (lo,hi),(glo,ghi)=twoway(Md,Mo); gp=Md.mean()/Mo.mean()
        rows.append(dict(cell=cell,split=split,diff=Md.mean(),lo=lo,hi=hi,gap=gp,gap_lo=glo,gap_hi=ghi,n_train=Md.shape[0],n_blocks=Md.shape[1]))
R4=pd.concat([pd.read_csv(f) for f in glob.glob('out4/ref_*.csv')]); D4=pd.concat([pd.read_csv(f) for f in glob.glob('out4/dqn_*.csv')])
for cell in ['1_0.0','inf_0.0','1_0.9']:
    r=R4[R4.cell==cell]; d=D4[D4.cell==cell]
    fl=r[r.who=='floor'].set_index(['seed','episode']).reward; orc=r[r.who=='oracle'].set_index(['seed','episode']).reward
    Md,Mo=block(d,fl,orc); (lo,hi),(glo,ghi)=twoway(Md,Mo); gp=Md.mean()/Mo.mean()
    rows.append(dict(cell=cell,split='rowsplit',diff=Md.mean(),lo=lo,hi=hi,gap=gp,gap_lo=glo,gap_hi=ghi,n_train=Md.shape[0],n_blocks=Md.shape[1]))
x=pd.DataFrame(rows); x.to_csv('boot_summary.csv',index=False); print(x.round(4).to_string(index=False))
