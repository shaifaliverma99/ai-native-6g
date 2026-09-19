"""Demand forecaster: loads the project's trained TemporalTransformer if present."""
import pathlib, joblib, numpy as np, pandas as pd, torch
from src.models import TemporalTransformer

ROOT=pathlib.Path(__file__).resolve().parents[2]

def available():
    return (ROOT/'models'/'forecaster.pt').exists() and (ROOT/'data'/'processed'/'preprocess.joblib').exists()

def load(device='cpu'):
    if not available(): return None
    meta=joblib.load(ROOT/'data'/'processed'/'preprocess.joblib')
    ck=torch.load(ROOT/'models'/'forecaster.pt',map_location=device)
    m=TemporalTransformer(len(meta['cols'])).to(device)
    m.load_state_dict(ck['state']); m.eval()
    return {'model':m,'cols':meta['cols'],'scale':meta['target_scale'],
            'mean':meta['target_mean'],'epoch':ck.get('epoch'),'device':device}

def predict_split(bundle,split='val',limit=400):
    """Predicted vs actual next-slot demand on a held-out split, in Mbps."""
    p=ROOT/'data'/'processed'/f'{split}.csv'
    if not p.exists(): return None
    d=pd.read_csv(p); cols=bundle['cols']; w=12
    xs,ys=[],[]
    for _,g in d.groupby('block',sort=True):
        a=g[cols].values.astype('float32'); y=g['required'].values.astype('float32')
        for i in range(w,len(a)):
            xs.append(a[i-w:i]); ys.append(y[i])
        if len(ys)>=limit: break
    if not xs: return None
    x=torch.tensor(np.asarray(xs[:limit]),device=bundle['device'])
    with torch.no_grad(): pr=bundle['model'](x).float().cpu().numpy()
    s,mu=bundle['scale'],bundle['mean']
    return pd.DataFrame({'actual_mbps':np.asarray(ys[:limit])*s+mu,'predicted_mbps':pr*s+mu})

def metrics():
    p=ROOT/'results'/'forecast_metrics.csv'
    return pd.read_csv(p) if p.exists() else None
