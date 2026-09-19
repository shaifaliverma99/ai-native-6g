"""Full experimental programme. Each stage writes a CSV under results/ and appends
provenance rows to results/experiment_summary.csv.

  python experiments/run_all.py --stage all
  python experiments/run_all.py --stage baselines drl ablation
"""
import argparse, time, inspect, pandas as pd, torch
from common import (ROOT,load_primary,SixGSliceEnv,rollout,P,train_dqn,train_ppo,
                    tracking,eval_policy,agg,TRAIN_SEEDS)

R=ROOT/'results'; R.mkdir(exist_ok=True); (ROOT/'models').mkdir(exist_ok=True)
KEYS=['reward','throughput_mbps','latency_ms','p95_latency_ms','energy_eff_mbps_per_w',
      'utilization','fairness','sla_violation_rate','satisfaction','energy_w']
DF=load_primary()

def env_fn(**kw):
    base=dict(disciplines=4)
    base.update(kw)
    return lambda: SixGSliceEnv(DF,**base)

def record(stage,name,cfg,m,s,seed=None,ckpt='',notes=''):
    tracking.log(name,cfg,{k:m[k] for k in KEYS},seed=seed,checkpoint=ckpt,stage=stage,notes=notes)
    return {'method':name,**{k:m[k] for k in KEYS},'reward_std':s['reward'],
            'sla_violation_rate_std':s['sla_violation_rate'],'throughput_mbps_std':s['throughput_mbps']}

# ------------------------------------------------------------------ 1. baselines
def stage_baselines():
    out=[]
    for mode in ['reactive','blind']:
        fn=env_fn(observable=mode)
        suite=P.heuristic_suite()
        a,_=P.grid_search_static(DF,disciplines=4,observable=mode)
        suite['StaticOpt(grid)']=P.make_static(a)
        suite['Oracle(upper bound)']=P.oracle_policy
        for n,pol in suite.items():
            m,s=eval_policy(fn,pol)
            r=record('baselines',n,fn().config(),m,s,notes=f'observable={mode}')
            r['observable']=mode; out.append(r)
            print(f'  [{mode}] {n:26s} reward {m["reward"]:.4f} +-{s["reward"]:.4f} thr {m["throughput_mbps"]:8.0f} sla {m["sla_violation_rate"]:.3f}',flush=True)
    d=pd.DataFrame(out); d.to_csv(R/'table3_baselines.csv',index=False); return d

# ------------------------------------------------------------------ 2. DRL
def stage_drl(episodes=800,ppo_iters=300,device='cpu'):
    out=[]; curves=[]
    for mode in ['reactive','blind']:
        fn=env_fn(observable=mode)
        for algo,trainer,kw in [('DQN',train_dqn,dict(episodes=episodes,eps1=0.02)),
                                ('PPO',train_ppo,dict(iterations=ppo_iters,horizon=512))]:
            per=[]
            for sd in TRAIN_SEEDS:
                ag,hist,dt=trainer(fn(),device=device,seed=sd,**kw)
                ck=f'models/{algo.lower()}_{mode}_seed{sd}.pt'
                torch.save((ag.q if algo=='DQN' else ag.net).state_dict(),ROOT/ck)
                m,s=eval_policy(fn,ag.policy())
                per.append(m)
                for h in hist: curves.append({'algorithm':algo,'observable':mode,'seed':sd,**h})
                tracking.log(algo,fn().config()|{'train_seconds':round(dt,1),**kw},
                             {k:m[k] for k in KEYS},seed=sd,checkpoint=ck,stage='drl',
                             notes=f'observable={mode}')
                print(f'  [{mode}] {algo} seed {sd}: eval reward {m["reward"]:.4f} ({dt:.0f}s train)',flush=True)
            d=pd.DataFrame(per); m=d.mean().to_dict(); s=d.std().to_dict()
            row={'method':algo,**{k:m[k] for k in KEYS},'reward_std':s['reward'],
                 'sla_violation_rate_std':s['sla_violation_rate'],'throughput_mbps_std':s['throughput_mbps'],
                 'observable':mode}
            out.append(row)
    pd.DataFrame(curves).to_csv(R/'drl_curves.csv',index=False)
    d=pd.DataFrame(out); d.to_csv(R/'table3_drl.csv',index=False); return d

# ------------------------------------------------------------------ 3. reward ablation
def stage_reward(episodes=800,device='cpu'):
    out=[]
    for rm in ['v1_original','v2_multi']:
        per=[]
        for sd in TRAIN_SEEDS:
            ag,hist,dt=train_dqn(SixGSliceEnv(DF,disciplines=4,reward=rm),episodes=episodes,eps1=0.02,device=device,seed=sd)
            # Always SCORE on the v2 multi-objective metrics so the two reward
            # functions are compared on the same yardstick.
            m,s=eval_policy(env_fn(reward='v2_multi'),ag.policy())
            per.append(m)
            tracking.log(f'DQN[{rm}]',SixGSliceEnv(DF,disciplines=4,reward=rm).config(),
                         {k:m[k] for k in KEYS},seed=sd,stage='reward_ablation',
                         notes='scored on v2_multi metrics')
        d=pd.DataFrame(per)
        out.append({'train_reward':rm,**{k:d[k].mean() for k in KEYS},'reward_std':d.reward.std()})
        print(f'  reward={rm:12s} scored reward {d.reward.mean():.4f} sla {d.sla_violation_rate.mean():.3f}',flush=True)
    d=pd.DataFrame(out); d.to_csv(R/'table_reward_ablation.csv',index=False); return d

# ------------------------------------------------------------------ 4. ablation
def stage_ablation():
    best=P.with_discipline(P.demand_proportional,1)     # proposed scheduler
    cfgs=[('RoundRobin only (no demand, no channel)',P.equal_policy,dict()),
          ('+ demand-proportional weights',P.demand_proportional,dict()),
          ('+ channel-aware discipline (MaxCI)',best,dict()),
          ('+ bounded overbooking',best,dict(spillover=True)),
          ('- overbooking (strict isolation)',best,dict(spillover=False)),
          ('- channel model (flat SNR)',best,dict(channel_aware=False)),
          ('- disciplines (prop-fair only)',P.demand_proportional,dict(disciplines=1)),
          ('proactive obs (blind)',best,dict(observable='blind'))]
    out=[]
    for name,pol,kw in cfgs:
        fn=env_fn(**kw); m,s=eval_policy(fn,pol)
        out.append({'configuration':name,**{k:m[k] for k in KEYS},'reward_std':s['reward']})
        tracking.log('ablation:'+name,fn().config(),{k:m[k] for k in KEYS},stage='ablation')
        print(f'  {name:42s} reward {m["reward"]:.4f} thr {m["throughput_mbps"]:8.0f} sla {m["sla_violation_rate"]:.3f} fair {m["fairness"]:.3f}',flush=True)
    d=pd.DataFrame(out); d.to_csv(R/'table4_ablation.csv',index=False); return d

# ------------------------------------------------------------------ 5. generalization
def stage_generalization():
    conds=[('low traffic (0.5x)',dict(load_factor=0.5)),('nominal (1.0x)',dict(load_factor=1.0)),
           ('high traffic (1.5x)',dict(load_factor=1.5)),('overload (2.0x)',dict(load_factor=2.0)),
           ('severe overload (3.0x)',dict(load_factor=3.0)),
           ('resource shortage (capacity -50%)',dict(capacity_ratio=0.3)),
           ('flat channel (no SNR variation)',dict(channel_aware=False))]
    base=P.equal_policy; prop=P.with_discipline(P.demand_proportional,1); out=[]
    for name,kw in conds:
        fn=env_fn(**kw)
        mb,_=eval_policy(fn,base); mp,sp=eval_policy(fn,prop); mo,_=eval_policy(fn,P.oracle_policy)
        out.append({'condition':name,'baseline_reward':mb['reward'],'proposed_reward':mp['reward'],
                    'oracle_reward':mo['reward'],'change_pct':100*(mp['reward']-mb['reward'])/abs(mb['reward']),
                    'gap_to_oracle_pct':100*(mo['reward']-mp['reward'])/abs(mp['reward']),
                    'proposed_thr':mp['throughput_mbps'],'proposed_sla':mp['sla_violation_rate'],
                    'proposed_lat':mp['latency_ms'],'proposed_fair':mp['fairness'],
                    'proposed_util':mp['utilization'],'reward_std':sp['reward']})
        tracking.log('generalization:'+name,fn().config(),{k:mp[k] for k in KEYS},stage='generalization')
        print(f'  {name:34s} base {mb["reward"]:.4f} prop {mp["reward"]:.4f} oracle {mo["reward"]:.4f} gap {out[-1]["gap_to_oracle_pct"]:+.2f}%',flush=True)
    d=pd.DataFrame(out); d.to_csv(R/'table5_generalization.csv',index=False); return d

# ------------------------------------------------------------------ 6. scalability
def stage_scalability():
    prop=P.with_discipline(P.demand_proportional,1); out=[]
    for K in [10,20,50,100,200,400]:
        fn=env_fn(users=K)
        t0=time.perf_counter(); rows,_=rollout(fn(),prop,episodes=5,seed=0); dt=time.perf_counter()-t0
        steps=5*fn().T; a=agg(rows)
        out.append({'users':K,'capacity_mbps':fn().capacity,'reward':a['reward'],
                    'throughput_mbps':a['throughput_mbps'],'latency_ms':a['latency_ms'],
                    'sla_violation_rate':a['sla_violation_rate'],'utilization':a['utilization'],
                    'fairness':a['fairness'],'ms_per_decision':1000*dt/steps,
                    'decisions_per_s':steps/dt})
        tracking.log('scalability',fn().config(),{k:a[k] for k in KEYS},stage='scalability')
        print(f'  users {K:4d}: {1000*dt/steps:7.2f} ms/decision  reward {a["reward"]:.4f} sla {a["sla_violation_rate"]:.3f}',flush=True)
    d=pd.DataFrame(out); d.to_csv(R/'table_scalability.csv',index=False); return d

# ------------------------------------------------------------------ 7. GPU benchmark
def stage_gpu(episodes=200):
    out=[]
    devs=['cpu']+(['cuda'] if torch.cuda.is_available() else [])
    for dev in devs:
        ag,hist,dt=train_dqn(env_fn()(),episodes=episodes,device=dev,seed=42)
        # inference latency of a single allocation decision
        env=env_fn()(); o=env.reset(); t0=time.perf_counter()
        for _ in range(2000): ag.act(o,0.0)
        inf=(time.perf_counter()-t0)/2000*1000
        mem=torch.cuda.max_memory_allocated()/2**20 if dev=='cuda' else 0.0
        out.append({'device':dev,'train_seconds':dt,'episodes':episodes,
                    'inference_ms_per_decision':inf,'peak_gpu_mem_mib':mem,
                    'gpu_name':torch.cuda.get_device_name(0) if dev=='cuda' else 'n/a'})
        print(f'  {dev}: train {dt:.1f}s  inference {inf:.3f} ms/decision  peak mem {mem:.1f} MiB',flush=True)
    d=pd.DataFrame(out); d.to_csv(R/'gpu_benchmark.csv',index=False); return d

STAGES={'baselines':stage_baselines,'drl':stage_drl,'reward':stage_reward,'ablation':stage_ablation,
        'generalization':stage_generalization,'scalability':stage_scalability,'gpu':stage_gpu}

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--stage',nargs='+',default=['all'])
    ap.add_argument('--device',default='cpu'); a=ap.parse_args()
    names=list(STAGES) if 'all' in a.stage else a.stage
    for n in names:
        print(f'=== STAGE {n} ===',flush=True); t0=time.time()
        fn=STAGES[n]
        STAGES[n](device=a.device) if 'device' in inspect.signature(fn).parameters else fn()
        print(f'=== {n} done in {time.time()-t0:.0f}s ===\n',flush=True)
