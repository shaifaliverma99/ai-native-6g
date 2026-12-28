import pathlib as _pl; _W=str(_pl.Path(__file__).resolve().parent.parent)
import sys
sys.path.insert(0,_W+'/extra')
from lib2 import *
import pandas as pd
from src.sixg import policies as P
from src.sixg.policies_mux import full_heuristic_suite
kn,load=sys.argv[1],float(sys.argv[2]); fn=M.env_fn(M.KAPPAS[kn],load,0.0,'reactive'); suite=full_heuristic_suite()
ms=pd.read_csv(_W+'/ai-native-6g-main/results/mux_map_summary.csv'); ms['kappa']=ms.kappa.astype(str)
row=ms[(ms.kappa==kn)&(ms.load==load)].iloc[0]
n=len(fn().ACTIONS)*4
rows=[]; const=[]
pols={'floor':suite[row.best_floor],'orig':suite[row.best_original],'oracle':P.oracle_policy}
for a in range(n): pols[f'c{a}']=(lambda o,env=None,a=a:a)
res={}
for nm,p in pols.items():
    for split,seeds in (('eval',M.EVAL_SEEDS),('heldout',[200,201,202,203,204])):
        t=M.episode_table(fn,p,seeds,10); t['split']=split; t['policy']=nm; res[(nm,split)]=t
const_eval=np.array([res[(f'c{a}','eval')].reward.mean() for a in range(n)]); ca=int(const_eval.argmax())
out=[]
for nm in ('floor','orig','oracle'):
    for split in ('eval','heldout'): out.append(res[(nm,split)])
for split in ('eval','heldout'):
    t=res[(f'c{ca}',split)].copy(); t['policy']='const'; out.append(t)
r=pd.concat(out); r['kappa']=kn; r['load']=load; r['floor_name']=row.best_floor
r.to_csv(f'{_W}/extra/out5/ref_{kn}_{load}.csv',index=False)
