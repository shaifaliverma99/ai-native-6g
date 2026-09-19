import os,pathlib as _pl; os.chdir(_pl.Path(__file__).resolve().parents[1])  # all relative paths are project-root relative
import pandas as pd, pathlib, json
root=pathlib.Path('data/raw'); reports=[]
for f in root.glob('*.csv'):
    try:
        df=pd.read_csv(f)
        info={'file':str(f),'rows':len(df),'columns':list(df.columns),'missing':df.isna().sum().to_dict()}
        reports.append(info); print(json.dumps(info,indent=2))
    except Exception as e: print('SKIP',f,e)
pathlib.Path('results').mkdir(exist_ok=True); pathlib.Path('results/audit.json').write_text(json.dumps(reports,indent=2))
