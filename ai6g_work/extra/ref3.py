import sys, json
sys.path.insert(0,'/workspace/shaifali/ai6g_work/extra')
from lib2 import *
import pandas as pd
from src.sixg import policies as P
from src.sixg.policies_mux import full_heuristic_suite
cell=sys.argv[1]; obs=sys.argv[2]; fn=env_fn(cell,obs); suite=full_heuristic_suite()
floor_name={'1_0.0':'Floor[need]+SmallestFirst','inf_0.0':'Floor[demand]+MaxCI','1_0.9':'Floor[need]+SmallestFirst','regime95':'Floor[need]+SmallestFirst','real_0.0':'Floor[demand]+SmallestFirst'}[cell]
orig_name={'1_0.0':'DemandProp+SmallestFirst','inf_0.0':'DemandProp+MaxCI','1_0.9':'DemandProp+MaxCI','regime95':'DemandProp+SmallestFirst','real_0.0':'DemandProp+SmallestFirst'}[cell]
ca=int(np.load(f'/workspace/shaifali/ai6g_work/extra/const_{cell}.npy').argmax())
pols={'floor':suite[floor_name],'orig':suite[orig_name],'oracle':P.oracle_policy,'const':(lambda o,env=None,a=ca:a),'rr':suite['RoundRobin']}
rows=[]
for nm,p in pols.items():
    for split,seeds in (('eval',M.EVAL_SEEDS),('heldout',[200,201,202,203,204])):
        t=M.episode_table(fn,p,seeds,10); t['split']=split; t['policy']=nm; rows.append(t)
r=pd.concat(rows); r['cell']=cell; r.to_csv(f'/workspace/shaifali/ai6g_work/extra/out3/ref_{cell}_{obs}.csv',index=False)
