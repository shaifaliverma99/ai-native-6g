import sys
sys.path.insert(0,'/workspace/shaifali/ai6g_work/extra')
from lib2 import *
import pandas as pd
from src.sixg import policies as P
from src.sixg.mux import MuxSliceEnv
from src.sixg.policies_mux import full_heuristic_suite
cell=sys.argv[1]; kn,phi=cell.split('_'); k=M.KAPPAS[kn]; phi=float(phi)
rng=np.random.default_rng(0); mask=rng.random(len(M.DF))<0.7; DA=M.DF[mask].reset_index(drop=True); DB=M.DF[~mask].reset_index(drop=True)
mk=lambda df:(lambda: MuxSliceEnv(df,kappa=k,phi=phi,load_factor=1.0,disciplines=4,observable='reactive'))
fb=mk(DB); suite=full_heuristic_suite()
fl={'1_0.0':'Floor[need]+SmallestFirst','inf_0.0':'Floor[demand]+MaxCI','1_0.9':'Floor[need]+SmallestFirst'}[cell]
ca=int(np.load(f'/workspace/shaifali/ai6g_work/extra/const_{cell}.npy').argmax())
rows=[]
for nm,p in {'floor':suite[fl],'oracle':P.oracle_policy,'const':(lambda o,env=None,a=ca:a)}.items():
    t=M.episode_table(fb,p,M.EVAL_SEEDS,10); t['who']=nm; t['cell']=cell; rows.append(t)
pd.concat(rows).to_csv(f'/workspace/shaifali/ai6g_work/extra/out4/ref_{cell}.csv',index=False)
