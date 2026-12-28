import sys; sys.path.insert(0,'.')
from zmixlib import *
from src.sixg.policies_mux import full_heuristic_suite, floor_suite
from src.sixg import policies as P
kind=sys.argv[1]
suite=full_heuristic_suite(); orig=['DemandProportional','ChannelAwareGreedy','DemandProp+MaxCI','DemandProp+Coverage','DemandProp+SmallestFirst']
FAM={'original':{k:suite[k] for k in orig},'floor':floor_suite()}
ft,fe=zfn(kind,'tune'),zfn(kind,'eval')
rows=[]
orc=M.episode_table(fe,P.oracle_policy,M.EVAL_SEEDS,M.EVAL_EPISODES); ro=orc.reward.mean()
for fam,d in FAM.items():
    t={n:M.episode_table(ft,p,M.TUNE_SEEDS,M.TUNE_EPISODES).reward.mean() for n,p in d.items()}
    b=max(t,key=t.get); e=M.episode_table(fe,d[b],M.EVAL_SEEDS,M.EVAL_EPISODES)
    rows.append(dict(mix=kind,family=fam,variant=b,reward=e.reward.mean(),sla=e.sla.mean(),oracle=ro,oracle_sla=orc.sla.mean(),headroom_pct=100*(ro/e.reward.mean()-1)))
pd.DataFrame(rows).to_csv(f'rules_{kind}.csv',index=False); print(pd.DataFrame(rows).round(4).to_string())
