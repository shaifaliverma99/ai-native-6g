"""Reproduce the ORIGINAL forecasting protocol (chronological 70/15/15 split) so the
before/after comparison is reproducible from the repository rather than quoted.

Writes results/table7b_original_forecast.csv. The current protocol lives in
scripts/prepare_data.py + scripts/train_forecaster.py (rotating blocked split).
"""
import sys, pathlib, numpy as np, pandas as pd, torch
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import os; os.chdir(ROOT)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import Dataset, DataLoader
from src.data import load_primary, features
from src.models import TemporalTransformer

W=12
class Win(Dataset):
    """The original windowing: a flat scan of the split, unaware of block boundaries."""
    def __init__(self,df,cols,w=W):
        a=df[cols].values.astype('float32'); y=df['required'].values.astype('float32')
        xs=[];ys=[]
        for i in range(w,len(a)): xs.append(a[i-w:i]); ys.append(y[i])
        self.x=torch.tensor(np.asarray(xs)); self.y=torch.tensor(np.asarray(ys))
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return self.x[i],self.y[i]

def main(epochs=15,bs=256):
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df=load_primary(); x,cols=features(df)
    n=len(x); a=int(.7*n); b=int(.85*n)                     # original chronological cut
    tr,va,te=x.iloc[:a].copy(),x.iloc[a:b].copy(),x.iloc[b:].copy()
    sc=StandardScaler(); tr[cols]=sc.fit_transform(tr[cols])
    va[cols]=sc.transform(va[cols]); te[cols]=sc.transform(te[cols])
    ti=cols.index('required'); scale=float(sc.scale_[ti])
    print('variance ratio vs train: val %.3f test %.3f'%(va.required.var()/tr.required.var(),
                                                         te.required.var()/tr.required.var()))
    ds=[Win(z,cols) for z in (tr,va,te)]
    dl=[DataLoader(z,bs,shuffle=(i==0),num_workers=4) for i,z in enumerate(ds)]
    m=TemporalTransformer(len(cols)).to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=5e-4,weight_decay=1e-4); loss=torch.nn.HuberLoss()
    best=float('inf'); bstate=None
    for ep in range(epochs):
        m.train()
        for xb,yb in dl[0]:
            xb,yb=xb.to(dev),yb.to(dev); opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=dev.type=='cuda'):
                l=loss(m(xb),yb)
            l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1); opt.step()
        m.eval(); p=[];yy=[]
        with torch.no_grad():
            for xb,yb in dl[1]: p.extend(m(xb.to(dev)).float().cpu().numpy()); yy.extend(yb.numpy())
        mae=mean_absolute_error(yy,p); r2=r2_score(yy,p)
        print(f'  epoch {ep+1:2d} val mae {mae:.4f} r2 {r2:+.4f}')
        if mae<best: best=mae; bstate={k:v.clone() for k,v in m.state_dict().items()}
    m.load_state_dict(bstate)
    rows=[]
    for name,d,loader in [('val',ds[1],dl[1]),('test',ds[2],dl[2])]:
        p=[];yy=[]
        with torch.no_grad():
            for xb,yb in loader: p.extend(m(xb.to(dev)).float().cpu().numpy()); yy.extend(yb.numpy())
        yy=np.asarray(yy); p=np.asarray(p)
        base=d.x[:,-1,ti].numpy()
        for mdl,pred in [('transformer',p),('persistence',base)]:
            mae=mean_absolute_error(yy,pred); rmse=float(np.sqrt(mean_squared_error(yy,pred)))
            rows.append({'protocol':'original_chronological','split':name,'model':mdl,
                         'mae':mae,'rmse':rmse,'r2':r2_score(yy,pred),
                         'mae_mbps':mae*scale,'rmse_mbps':rmse*scale})
    out=pd.DataFrame(rows); out.to_csv('results/table7b_original_forecast.csv',index=False)
    print(); print(out.round(4).to_string(index=False))

if __name__=='__main__': main()
