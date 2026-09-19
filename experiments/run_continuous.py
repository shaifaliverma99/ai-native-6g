"""Continuous-allocation study: does the 112-action space hide headroom?

Stages
  headroom : on IDENTICAL slots, compare the discrete oracle (112 actions) with the
             continuous best-found bound. This isolates how much the coarse action
             space concealed.
  policies : continuous heuristics + learned PPO vs the bound, multi-seed.
  loads    : the same comparison across traffic regimes.

Outputs results/cont_*.csv and registry rows.
"""
import argparse, sys, pathlib, time
import numpy as np, pandas as pd, torch
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import os; os.chdir(ROOT)
from src.data import load_primary
from src.sixg.continuous import (ContinuousAllocEnv, rollout_continuous, CONT_POLICIES,
                                 p_bestfound)
from src.sixg.agents_cont import train_cont_ppo
from src.sixg import tracking

R=ROOT/'results'; R.mkdir(exist_ok=True); (ROOT/'models').mkdir(exist_ok=True)
DF=load_primary()
KEYS=['reward','throughput_mbps','latency_ms','p95_latency_ms','energy_eff_mbps_per_w',
      'utilization','fairness','sla_violation_rate','satisfaction','energy_w']
SEEDS=[0,1,2,3,4]
TRAIN_SEEDS=[42,43,44]

def env(**kw):
    base=dict(users=20,steps=32); base.update(kw)
    return ContinuousAllocEnv(DF,**base)

def discrete_best_on_slot(e):
    """Best of the 112 discrete actions evaluated on the CURRENT slot."""
    d,l,s,sl=e._slot(); ef=e._eff(s); best=-1e18; barg=None
    n=len(e.ACTIONS)
    for a in range(n*4):
        w=e.ACTIONS[a%n]; disc=a//n
        b,_=e.allocate(w,d,ef,sl,disc)
        r=e._reward(e._metrics(b,d,l,s,sl,ef))
        if r>best: best,barg=r,b
    return best,barg

def stage_headroom(episodes=6):
    rows=[]
    for sd in SEEDS:
        e=env(); e.rng=np.random.default_rng(sd)
        for ep in range(episodes):
            e.reset()
            while True:
                d,l,s,sl=e._slot(); ef=e._eff(s)
                r_disc,_=discrete_best_on_slot(e)
                _,_,r_cont=e.best_found_composite()
                r_thr=e._reward(e._metrics(e.throughput_optimal()[0],d,l,s,sl,ef))
                rows.append({'seed':sd,'episode':ep,'discrete_oracle':r_disc,
                             'continuous_best_found':r_cont,'exact_throughput_opt':r_thr,
                             'load':float(d.sum()/e.capacity)})
                _,_,done,_=e.step(e.throughput_optimal()[0])
                if done: break
    d=pd.DataFrame(rows)
    d['hidden_headroom_pct']=100*(d.continuous_best_found-d.discrete_oracle)/d.discrete_oracle
    d.to_csv(R/'cont_headroom_per_slot.csv',index=False)
    summ=pd.DataFrame([{'slots':len(d),
        'discrete_oracle_mean':d.discrete_oracle.mean(),
        'continuous_bound_mean':d.continuous_best_found.mean(),
        'hidden_headroom_pct_mean':d.hidden_headroom_pct.mean(),
        'hidden_headroom_pct_median':d.hidden_headroom_pct.median(),
        'hidden_headroom_pct_p90':d.hidden_headroom_pct.quantile(0.9),
        'slots_where_continuous_strictly_better_pct':100*(d.hidden_headroom_pct>1e-6).mean(),
        'exact_throughput_opt_mean':d.exact_throughput_opt.mean()}])
    summ.to_csv(R/'cont_headroom_summary.csv',index=False)
    print(summ.round(4).to_string(index=False),flush=True)
    tracking.log('continuous_headroom',{'users':20,'steps':32,'episodes':episodes,'seeds':SEEDS},
                 {'reward':float(d.continuous_best_found.mean())},stage='continuous')
    return summ

def stage_policies(episodes=6,iterations=400,device='cpu'):
    """Every policy -- heuristic, learned and the bound -- is evaluated on the SAME
    evaluation seeds and the SAME episode count. An earlier version scored the bound on
    3 seeds/3 episodes and the learned agent on a single seed while heuristics used 5
    seeds, which is not a comparable measurement."""
    out=[]
    def score(pol,label,kind,extra=None,seed=None,ck=''):
        per=[pd.DataFrame(rollout_continuous(env(),pol,episodes=episodes,seed=sd)[0]).mean()
             for sd in SEEDS]
        d=pd.DataFrame(per)
        row={'method':label,'kind':kind,**{k:d[k].mean() for k in KEYS},
             'reward_std':d.reward.std(),'eval_seeds':len(SEEDS),'eval_episodes':episodes}
        tracking.log(label,{'users':20,'steps':32,'episodes':episodes,'seeds':SEEDS,**(extra or {})},
                     {k:float(d[k].mean()) for k in KEYS},seed=seed,checkpoint=ck,stage='continuous')
        print(f"  {label:34s} {d.reward.mean():.4f} +-{d.reward.std():.4f}",flush=True)
        return row
    for name,pol in CONT_POLICIES.items():
        out.append(score(pol,name,'heuristic'))
    # learned: one training run per train seed, each evaluated on ALL eval seeds
    curves=[]; per_seed=[]
    for sd in TRAIN_SEEDS:
        ag,hist,dt=train_cont_ppo(env(),iterations=iterations,horizon=256,device=device,seed=sd)
        ck=f'models/ppo_cont_seed{sd}.pt'; torch.save(ag.net.state_dict(),ROOT/ck)
        r=score(ag.policy(),f'PPO-continuous (seed {sd})','learned_run',
                {'iterations':iterations,'train_seconds':round(dt,1)},seed=sd,ck=ck)
        per_seed.append(r)
        for h in hist: curves.append({'seed':sd,**h})
    pd.DataFrame(curves).to_csv(R/'cont_ppo_curves.csv',index=False)
    ps=pd.DataFrame(per_seed)
    out.append({'method':'PPO-continuous (mean over train seeds)','kind':'learned',
                **{k:ps[k].mean() for k in KEYS},'reward_std':ps.reward.std(),
                'eval_seeds':len(SEEDS),'eval_episodes':episodes})
    # bound on the identical protocol
    out.append(score(p_bestfound,'Best-found bound (not deployable)','bound'))
    res=pd.DataFrame(out).sort_values('reward',ascending=False)
    res.to_csv(R/'cont_policies.csv',index=False)
    print(res[['method','kind','reward','reward_std','throughput_mbps','sla_violation_rate']].round(4).to_string(index=False),flush=True)
    return res

def stage_loads(slots=160):
    """PAIRED per-slot comparison across offered loads.

    An earlier version evaluated the continuous bound as a policy over one set of
    episodes and the discrete oracle over a different set of slots. Because the two
    were measured on different traffic, the reported "hidden headroom" came out
    NEGATIVE at low load -- impossible by construction, since the continuous candidate
    set contains every discrete action. Every quantity below is now computed on the
    SAME slot before stepping.
    """
    out=[]; per_slot=[]
    for lf in [0.5,1.0,1.5,2.0,3.0]:
        e=env(load_factor=lf); e.rng=np.random.default_rng(0); e.reset()
        rd_,rc_,rm_,ld_=[],[],[],[]
        for i in range(slots):
            d,l,s,sl=e._slot(); ef=e._eff(s)
            r_disc,_=discrete_best_on_slot(e)
            _,_,r_cont=e.best_found_composite()
            r_maxci=e._reward(e._metrics(e.throughput_optimal()[0],d,l,s,sl,ef))
            rd_.append(r_disc); rc_.append(r_cont); rm_.append(r_maxci)
            ld_.append(float(d.sum()/e.capacity))
            per_slot.append({'load_factor':lf,'slot':i,'discrete_oracle':r_disc,
                             'continuous_bound':r_cont,'maxci':r_maxci,'offered_load':ld_[-1]})
            _,_,done,_=e.step(e.throughput_optimal()[0])
            if done: e.reset()
        rd_,rc_,rm_=map(np.array,(rd_,rc_,rm_))
        row={'load_factor':lf,'offered_load_mean':float(np.mean(ld_)),
             'discrete_oracle':float(rd_.mean()),'continuous_bound':float(rc_.mean()),
             'MaxC/I':float(rm_.mean()),
             'hidden_headroom_pct':float((100*(rc_-rd_)/rd_).mean()),
             'learnable_gap_pct':float((100*(rc_-rm_)/rm_).mean()),
             'slots':slots}
        out.append(row)
        print('  ',{k:(round(v,4) if isinstance(v,float) else v) for k,v in row.items()},flush=True)
    pd.DataFrame(per_slot).to_csv(R/'cont_loads_per_slot.csv',index=False)
    d=pd.DataFrame(out); d.to_csv(R/'cont_loads.csv',index=False)
    assert (d.hidden_headroom_pct>=-1e-6).all(), 'continuous bound below discrete oracle: not a paired comparison'
    return d


def stage_verify(slots=120,restarts=8):
    """Adversarial check on the central claim.

    The headroom result rests on the continuous search being strong enough to find an
    improvement if one exists. Here we attack the best discrete allocation with two
    derivative-free optimisers (Powell, Nelder-Mead) from the discrete optimum AND from
    `restarts` random basins, on a softmax parametrisation of the simplex. If none of
    them improves, "no headroom" is a measurement rather than a search failure.
    """
    from scipy.optimize import minimize
    e=env(); e.rng=np.random.default_rng(0); e.reset()
    rng=np.random.default_rng(1); rows=[]
    for i in range(slots):
        d,l,s,sl=e._slot(); ef=e._eff(s)
        def score(b): return e._reward(e._metrics(np.maximum(b,0.0),d,l,s,sl,ef))
        cands=e.candidates(); vals=[score(c) for c in cands]
        best=max(vals); b0=np.asarray(cands[int(np.argmax(vals))],float)
        def neg(z):
            w=np.exp(z-z.max()); return -score(e.capacity*w/w.sum())
        found=best; evals=0
        z0=np.log(np.maximum(b0,1e-9)/e.capacity+1e-12)
        for meth in ('Powell','Nelder-Mead'):
            r=minimize(neg,z0,method=meth,options={'maxiter':3000,'maxfev':3000})
            found=max(found,-r.fun); evals+=int(getattr(r,'nfev',0) or 0)
        for _ in range(restarts):
            r=minimize(neg,rng.normal(0,2.0,len(d)),method='Powell',
                       options={'maxiter':2000,'maxfev':2000})
            found=max(found,-r.fun); evals+=int(getattr(r,'nfev',0) or 0)
        rows.append({'slot':i,'best_discrete':best,'best_continuous_search':found,
                     'gain_pct':100*(found-best)/best,'objective_evals':evals,
                     'offered_load':float(d.sum()/e.capacity)})
        _,_,done,_=e.step(e.throughput_optimal()[0])
        if done: e.reset()
    d_=pd.DataFrame(rows); d_.to_csv(R/'cont_verify_per_slot.csv',index=False)
    summ=pd.DataFrame([{'slots':len(d_),'restarts_per_slot':restarts+2,
        'total_objective_evals':int(d_.objective_evals.sum()),
        'slots_improved':int((d_.gain_pct>1e-6).sum()),
        'gain_pct_mean':d_.gain_pct.mean(),'gain_pct_max':d_.gain_pct.max()}])
    summ.to_csv(R/'cont_verify_summary.csv',index=False)
    print(summ.round(6).to_string(index=False),flush=True)
    tracking.log('continuous_search_verification',{'slots':slots,'restarts':restarts},
                 {'reward':float(d_.best_continuous_search.mean())},stage='continuous')
    return summ

STAGES={'headroom':stage_headroom,'verify':stage_verify,'policies':stage_policies,'loads':stage_loads}

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--stage',nargs='+',default=['all'])
    ap.add_argument('--device',default='cpu'); a=ap.parse_args()
    names=list(STAGES) if 'all' in a.stage else a.stage
    for n in names:
        print(f'=== CONTINUOUS STAGE {n} ===',flush=True); t0=time.time()
        import inspect
        fn=STAGES[n]
        fn(device=a.device) if 'device' in inspect.signature(fn).parameters else fn()
        print(f'=== {n} done in {time.time()-t0:.0f}s ===\n',flush=True)
