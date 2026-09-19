import os, warnings
from pathlib import Path
import pandas as pd, numpy as np

ROOT=Path(__file__).resolve().parents[1]   # project root, so scripts work from any CWD

CANON={'timestamp':'Timestamp','user':'User_ID','app':'Application_Type','signal':'Signal_Strength','latency':'Latency','required':'Required_Bandwidth','allocated':'Allocated_Bandwidth','resource':'Resource_Allocation'}

def load_primary():
    files=sorted((ROOT/'data/raw').glob('*.csv'))
    if not files: raise FileNotFoundError(
        f'no CSV in {ROOT/"data/raw"} -- run: python scripts/download_datasets.py --dataset zenodo')
    preferred=[x for x in files if 'augmented_dataset_ready' in x.name]
    if preferred:
        f=preferred[0]
    else:
        # Never silently fall back to the synthetic extension: every headline result is
        # reported as coming from the real Zenodo trace, so substituting synthetic data
        # would invalidate it. Require an explicit opt-in instead.
        real=[x for x in files if 'synthetic' not in x.name]
        if not real:
            if os.environ.get('SIXG_ALLOW_SYNTHETIC')!='1':
                raise FileNotFoundError(
                    f'only synthetic CSVs found in {ROOT/"data/raw"} ({[x.name for x in files]}). '
                    'Run `python scripts/download_datasets.py --dataset zenodo` for the real trace, '
                    'or set SIXG_ALLOW_SYNTHETIC=1 to proceed on synthetic data on purpose.')
            warnings.warn('load_primary(): using SYNTHETIC data -- results are not real-trace results.')
            f=files[0]
        else:
            f=real[0]
    df=pd.read_csv(f)
    lower={c.lower().replace(' ','_'):c for c in df.columns}
    def col(key):
        for k,c in lower.items():
            if CANON[key].lower().replace(' ','_')==k or key in k: return c
        raise KeyError(key)
    out=pd.DataFrame({k:df[col(k)] for k in CANON})
    out['timestamp']=pd.to_datetime(out['timestamp'],errors='coerce')
    for c in ['signal','latency','required','allocated','resource']:
        out[c]=pd.to_numeric(out[c],errors='coerce')
    out=out.dropna().sort_values('timestamp').reset_index(drop=True)
    return out

def features(df):
    x=df.copy(); x['hour']=x.timestamp.dt.hour; x['dow']=x.timestamp.dt.dayofweek
    x['sin_hour']=np.sin(2*np.pi*x.hour/24); x['cos_hour']=np.cos(2*np.pi*x.hour/24)
    x=pd.get_dummies(x,columns=['app'],dtype=float)
    cols=['signal','latency','required','allocated','resource','hour','dow','sin_hour','cos_hour']+[c for c in x.columns if c.startswith('app_')]
    return x,cols
