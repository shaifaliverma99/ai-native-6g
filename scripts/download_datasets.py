import os,pathlib as _pl; os.chdir(_pl.Path(__file__).resolve().parents[1])  # all relative paths are project-root relative
import argparse, json, pathlib, requests, subprocess

ZENODO_API='https://zenodo.org/api/records/21625252'
TRACTOR='https://github.com/genesys-neu/TRACTOR.git'

def zenodo(out):
    r=requests.get(ZENODO_API,timeout=60); r.raise_for_status(); meta=r.json()
    files=meta['files']; f=next(x for x in files if x['key'].endswith('.csv'))
    dest=out/f['key']; out.mkdir(parents=True,exist_ok=True)
    if not dest.exists() or dest.stat().st_size != f['size']:
        print('Downloading', f['key'], '...', flush=True)
        with requests.get(f['links']['self'],stream=True,timeout=120) as rr:
            rr.raise_for_status()
            with open(dest,'wb') as h:
                for chunk in rr.iter_content(1024*1024):
                    if chunk: h.write(chunk)
    (out/'zenodo_metadata.json').write_text(json.dumps(meta,indent=2))
    print(dest)

def tractor(out):
    out=out/'TRACTOR'
    if out.exists(): print('TRACTOR already exists'); return
    subprocess.run(['git','clone','--depth','1',TRACTOR,str(out)],check=True)

def synthetic(out,rows):
    import numpy as np, pandas as pd
    rng=np.random.default_rng(42); n=rows
    t=pd.date_range('2026-01-01',periods=n,freq='min')
    apps=rng.choice(['eMBB','URLLC','mMTC'],n,p=[.45,.30,.25])
    sig=np.clip(rng.normal(-75,12,n),-110,-45)
    req=np.clip(rng.gamma(3,8,n),1,100)
    latency=np.clip(25 + 0.7*req + rng.normal(0,8,n) - 0.12*(sig+80),2,250)
    alloc=np.clip(req*(0.75+0.15*rng.random(n)) - .05*latency + rng.normal(0,2,n),0.5,110)
    eff=np.clip(1-np.abs(req-alloc)/(req+1e-6),0,1)
    df=pd.DataFrame({'Timestamp':t,'User_ID':rng.integers(1,500,n),'Application_Type':apps,'Signal_Strength':sig,'Latency':latency,'Required_Bandwidth':req,'Allocated_Bandwidth':alloc,'Resource_Allocation':eff})
    out.mkdir(parents=True,exist_ok=True); df.to_csv(out/'synthetic_6g_extension.csv',index=False)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['zenodo','tractor','all'],default='zenodo'); p.add_argument('--synthetic-only',action='store_true'); p.add_argument('--rows',type=int,default=20000); a=p.parse_args()
    out=pathlib.Path('data/raw')
    if a.synthetic_only: synthetic(out,a.rows); return
    if a.dataset in ('zenodo','all'): zenodo(out)
    if a.dataset in ('tractor','all'): tractor(out)
    synthetic(out,a.rows)
if __name__=='__main__': main()
