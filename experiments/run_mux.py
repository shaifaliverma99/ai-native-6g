"""Objective 2 experiments: where does achievability headroom open under traffic
multiplexing, and does deep RL capture it beyond a strengthened heuristic?

Stages (each writes results/mux_*.csv and is resumable):

  audit  : how single-slice is the public trace? mix statistics of the real trace and of
           every generated condition (the instance coordinates of the study).
  map    : reactive observability. For every (kappa, load) cell: the original heuristic
           suite, the strengthened (floor) suite, round-robin and the per-step oracle,
           all on the SAME evaluation episodes. Heuristics are SELECTED on tuning
           seeds that are disjoint from the evaluation seeds.
  drl    : DQN and PPO (3 training seeds each) trained in chosen cells with the same
           budget as the original study, scored on the same evaluation episodes.
  verify : is the 112-action oracle itself a valid reference in mixed epochs? Compare it
           with the unrestricted per-user best-found bound on identical epochs.

  python experiments/run_mux.py --stage audit map
  python experiments/run_mux.py --stage drl --cells real:1.0 1:1.0
  python experiments/run_mux.py --stage verify
"""
import os, sys, time, argparse, pathlib, json
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, pandas as pd

from src.data import load_primary
from src.sixg.env import SixGSliceEnv, rollout, METRICS
from src.sixg.mux import MuxSliceEnv, real_trace_mix_stats, sampled_mix_stats
from src.sixg import policies as P
from src.sixg.policies_mux import full_heuristic_suite, floor_suite
from src.sixg import tracking

R = ROOT / 'results'; R.mkdir(exist_ok=True); (ROOT / 'models').mkdir(exist_ok=True)
DF = load_primary()

KAPPAS = {'real': None, '0.3': 0.3, '1': 1.0, '3': 3.0, '10': 10.0, 'inf': np.inf}
LOADS = [0.5, 1.0, 1.5, 2.0, 3.0]
EVAL_SEEDS = [0, 1, 2, 3, 4]; EVAL_EPISODES = 10
TUNE_SEEDS = [100, 101, 102]; TUNE_EPISODES = 6
TRAIN_SEEDS = [42, 43, 44]
ORIG = ['DemandProportional', 'ChannelAwareGreedy', 'DemandProp+MaxCI',
        'DemandProp+Coverage', 'DemandProp+SmallestFirst']


def env_fn(kappa, load=1.0, phi=0.0, observable='reactive'):
    return lambda: MuxSliceEnv(DF, kappa=kappa, phi=phi, load_factor=load,
                               disciplines=4, observable=observable)


def episode_table(fn, policy, seeds, episodes):
    """Per-episode rewards (+ SLA, throughput). Episodes are paired across policies:
    the env RNG is seeded identically and no policy consumes it."""
    rows = []
    for s in seeds:
        r, _ = rollout(fn(), policy, episodes=episodes, seed=s)
        for ep, x in enumerate(r):
            rows.append({'seed': s, 'episode': ep, 'reward': x['reward'],
                         'sla': x['sla_violation_rate'], 'thr': x['throughput_mbps'],
                         'fair': x['fairness'], 'lat': x['latency_ms']})
    return pd.DataFrame(rows)


def cell_label(k, load): return f'{k}|{load}'


# ------------------------------------------------------------------ audit
def stage_audit():
    rows = []
    e0 = SixGSliceEnv(DF)
    st = real_trace_mix_stats(e0); rows.append({'condition': 'real trace (original order)', 'kappa': 'real', **st})
    for name, k in KAPPAS.items():
        if k is None: continue
        st = sampled_mix_stats(MuxSliceEnv(DF, kappa=k), episodes=40, seed=0)
        rows.append({'condition': f'generated kappa={name}', 'kappa': name, **st})
    d = pd.DataFrame(rows); d.to_csv(R / 'mux_audit.csv', index=False)
    print(d.round(4).to_string(index=False), flush=True)

    # run structure of the raw trace
    from src.sixg.slices import classify
    m = classify(DF); a = DF.app.to_numpy(); ch = np.flatnonzero(np.diff(a) != 0) + 1
    starts = np.r_[0, ch]; lens = np.diff(np.r_[starts, len(a)])
    runs = pd.DataFrame({'run': range(len(starts)), 'app': a[starts], 'slice': [m[x] for x in a[starts]],
                         'start_row': starts, 'rows': lens,
                         'mean_demand_mbps': [DF.required.to_numpy()[s:s + n].mean() for s, n in zip(starts, lens)]})
    runs.to_csv(R / 'mux_trace_runs.csv', index=False)
    print(runs.to_string(index=False), flush=True)

    # real-trace epochs: single-slice vs boundary epochs, oracle headroom in each
    env = SixGSliceEnv(DF, disciplines=4); K = env.K; n = len(env.d) // K
    best_h = 'DemandProp+SmallestFirst'; hp = full_heuristic_suite()[best_h]
    out = []
    for t in range(n):
        env.i = t * K; env.t = 0; env._prev = (0.0, 1.0, np.zeros(3)); env._lag = None
        d_, l_, s_, sl_ = env._slot(); e = env._eff(s_)
        best = -1e9
        for a_ in range(env.n_actions):
            w, disc = env.decode(a_); b, _ = env.allocate(w, d_, e, sl_, disc)
            served = np.minimum(d_, b * e); unmet = np.maximum(d_ - served, 0.0); sat = served / (d_ + 1e-9)
            lat = l_ * (1 + 2.0 * unmet / (d_ + 1e-9))
            viol = (lat > env.lat_budget[sl_]) | (sat < env.rate_req[sl_])
            info = {'throughput_mbps': served.sum(), 'demand_mbps': d_.sum(), 'latency_ms': lat.mean(),
                    'sla_violation_rate': viol.mean(), 'fairness': __import__('src.sixg.env', fromlist=['jain']).jain(sat),
                    'energy_eff_mbps_per_w': served.sum() / (200.0 + 0.02 * b.sum()),
                    'waste': max(0.0, env.capacity - b.sum()) / env.capacity * float(unmet.sum() > 1.0)}
            best = max(best, env._reward(info))
        out.append({'epoch': t, 'n_slices': len(set(sl_.tolist())), 'oracle': best})
    pd.DataFrame(out).to_csv(R / 'mux_real_epochs.csv', index=False)


# ------------------------------------------------------------------ map
def stage_map(kappas=None, loads=None):
    kappas = kappas or list(KAPPAS); loads = loads or LOADS
    path_s = R / 'mux_map_summary.csv'; path_e = R / 'mux_map_episodes.csv'
    done = set()
    if path_s.exists():
        old = pd.read_csv(path_s); done = set(zip(old.kappa.astype(str), old.load))
    summ = pd.read_csv(path_s).to_dict('records') if path_s.exists() else []
    eps = pd.read_csv(path_e) if path_e.exists() else pd.DataFrame()
    suite = {k: v for k, v in full_heuristic_suite().items() if k != 'Random'}
    for kn in kappas:
        for load in loads:
            if (kn, load) in done: continue
            t0 = time.time(); fn = env_fn(KAPPAS[kn], load)
            tune = {}
            for name, pol in suite.items():
                if name == 'RoundRobin': continue
                tune[name] = episode_table(fn, pol, TUNE_SEEDS, TUNE_EPISODES).reward.mean()
            best_orig = max(ORIG, key=lambda n: tune[n])
            floor_names = list(floor_suite())
            best_floor = max(floor_names, key=lambda n: tune[n])
            roles = {'round_robin': ('RoundRobin', suite['RoundRobin']),
                     'best_original': (best_orig, suite[best_orig]),
                     'best_floor': (best_floor, suite[best_floor]),
                     'oracle': ('Oracle', P.oracle_policy)}
            tabs = {}
            for role, (nm, pol) in roles.items():
                t = episode_table(fn, pol, EVAL_SEEDS, EVAL_EPISODES); t['role'] = role; t['policy'] = nm
                t['kappa'] = kn; t['load'] = load; tabs[role] = t
            eps = pd.concat([eps] + list(tabs.values()), ignore_index=True)
            m = {r: tabs[r].reward.mean() for r in tabs}
            mix = real_trace_mix_stats(SixGSliceEnv(DF)) if KAPPAS[kn] is None else \
                sampled_mix_stats(MuxSliceEnv(DF, kappa=KAPPAS[kn]), episodes=10, seed=1)
            row = {'kappa': kn, 'load': load, 'best_original': best_orig, 'best_floor': best_floor,
                   'r_round_robin': m['round_robin'], 'r_original': m['best_original'],
                   'r_floor': m['best_floor'], 'r_oracle': m['oracle'],
                   'headroom_original_pct': 100 * (m['oracle'] / m['best_original'] - 1),
                   'headroom_floor_pct': 100 * (m['oracle'] / m['best_floor'] - 1),
                   'sla_original': tabs['best_original'].sla.mean(), 'sla_floor': tabs['best_floor'].sla.mean(),
                   'sla_oracle': tabs['oracle'].sla.mean(),
                   'entropy_norm': mix['entropy_norm'], 'single_slice_frac': mix['single_slice_frac'],
                   'seconds': time.time() - t0}
            summ.append(row)
            pd.DataFrame(summ).to_csv(path_s, index=False); eps.to_csv(path_e, index=False)
            tracking.log('mux_map', env_fn(KAPPAS[kn], load)().config(),
                         {'reward': float(m['oracle'])}, stage='mux_map', notes=json.dumps(
                             {'best_original': best_orig, 'best_floor': best_floor}))
            print(f"  kappa={kn:>4s} load={load:3.1f}  orig {m['best_original']:.4f} ({best_orig})  "
                  f"floor {m['best_floor']:.4f} ({best_floor})  oracle {m['oracle']:.4f}  "
                  f"headroom orig {row['headroom_original_pct']:6.2f}%  floor {row['headroom_floor_pct']:5.2f}%  "
                  f"[{row['seconds']:.0f}s]", flush=True)


# ------------------------------------------------------------------ drl
def stage_drl(cells, episodes=800, ppo_iters=300, algos=('DQN', 'PPO')):
    import torch
    torch.set_num_threads(1)
    from src.sixg.agents import train_dqn, train_ppo
    torch.set_num_threads(1)
    tag = os.environ.get('MUX_DRL_TAG', ''); pe = R / f'mux_drl_episodes{tag}.csv'; pc = R / f'mux_drl_curves{tag}.csv'
    eps = pd.read_csv(pe) if pe.exists() else pd.DataFrame()
    cur = pd.read_csv(pc) if pc.exists() else pd.DataFrame()
    have = set()
    if len(eps): have = set(zip(eps.kappa.astype(str), eps.load, eps.algo, eps.train_seed))
    for cell in cells:
        kn, load = cell.split(':'); load = float(load); fn = env_fn(KAPPAS[kn], load)
        for algo in algos:
            for sd in TRAIN_SEEDS:
                if (kn, load, algo, sd) in have: continue
                if algo == 'DQN':
                    trainer, kw = train_dqn, dict(episodes=episodes, eps1=0.02)
                elif algo == 'DQN-tuned':
                    best = json.loads((R / 'mux_dqn_tuning.json').read_text())
                    trainer, kw = train_dqn, dict(episodes=episodes, eps1=0.02, lr=best['lr'], gamma=best['gamma'])
                else:
                    trainer, kw = train_ppo, dict(iterations=ppo_iters, horizon=512)
                ag, hist, dt = trainer(fn(), device='cpu', seed=sd, **kw)
                ck = f'models/mux_{algo.lower()}_k{kn}_l{load}_seed{sd}.pt'
                torch.save((ag.q if algo.startswith('DQN') else ag.net).state_dict(), ROOT / ck)
                t = episode_table(fn, ag.policy(), EVAL_SEEDS, EVAL_EPISODES)
                t['algo'] = algo; t['train_seed'] = sd; t['kappa'] = kn; t['load'] = load
                eps = pd.concat([eps, t], ignore_index=True)
                h = pd.DataFrame(hist); h['algo'] = algo; h['train_seed'] = sd; h['kappa'] = kn; h['load'] = load
                cur = pd.concat([cur, h], ignore_index=True)
                eps.to_csv(pe, index=False); cur.to_csv(pc, index=False)
                tracking.log(f'mux_{algo}', fn().config() | {'train_seconds': round(dt, 1), **kw},
                             {'reward': float(t.reward.mean())}, seed=sd, checkpoint=ck, stage='mux_drl')
                print(f'  [{kn}|{load}] {algo} seed {sd}: eval reward {t.reward.mean():.4f} ({dt:.0f}s)', flush=True)


# ------------------------------------------------------------------ verify
def stage_verify(slots=80, attack_slots=24, cells=(('real', 1.0), ('1', 1.0), ('inf', 1.0), ('1', 2.0))):
    from scipy.optimize import minimize
    from src.sixg.continuous import ContinuousAllocEnv
    class MuxCont(MuxSliceEnv, ContinuousAllocEnv):
        pass
    rows = []
    for kn, load in cells:
        e = MuxCont(DF, kappa=KAPPAS[kn], load_factor=load, disciplines=4); e.rng = np.random.default_rng(7)
        e.reset(); rng = np.random.default_rng(11); t0 = time.time()
        for i in range(slots):
            d, l, s, sl = e._slot(); ef = e._eff(s)
            n = len(e.ACTIONS); best = -1e18
            for a_ in range(n * 4):
                b, _ = e.allocate(e.ACTIONS[a_ % n], d, ef, sl, a_ // n)
                best = max(best, e._reward(e._metrics(b, d, l, s, sl, ef)))
            _, _, r_cont = e.best_found_composite()
            found = max(best, r_cont); evals = 0
            if i < attack_slots:                     # adversarial derivative-free search
                def score(b): return e._reward(e._metrics(np.maximum(b, 0.0), d, l, s, sl, ef))
                cands = e.candidates(); vals = [score(c) for c in cands]
                b0 = np.asarray(cands[int(np.argmax(vals))], float)
                def neg(z):
                    w = np.exp(z - z.max()); return -score(e.capacity * w / w.sum())
                z0 = np.log(np.maximum(b0, 1e-9) / e.capacity + 1e-12)
                for meth in ('Powell', 'Nelder-Mead'):
                    r = minimize(neg, z0, method=meth, options={'maxiter': 2000, 'maxfev': 2000})
                    found = max(found, -r.fun); evals += int(getattr(r, 'nfev', 0) or 0)
                for _ in range(6):
                    r = minimize(neg, rng.normal(0, 2.0, len(d)), method='Powell', options={'maxiter': 1500, 'maxfev': 1500})
                    found = max(found, -r.fun); evals += int(getattr(r, 'nfev', 0) or 0)
            rows.append({'kappa': kn, 'load': load, 'slot': i, 'discrete_oracle': best,
                         'best_found': r_cont, 'best_found_with_attack': found, 'attacked': i < attack_slots,
                         'gain_pct': 100 * (r_cont - best) / best, 'gain_attack_pct': 100 * (found - best) / best,
                         'evals': evals, 'n_active_slices': len(set(sl.tolist()))})
            _, _, done, _ = e.step(np.ones(len(d)))
            if done: e.reset()
        print(f'  verify kappa={kn} load={load}: {time.time()-t0:.0f}s', flush=True)
        pd.DataFrame(rows).to_csv(R / 'mux_verify.csv', index=False)



# ------------------------------------------------------------------ tune (DQN)
def stage_tune(cell='1:1.0', episodes=800, seeds=(1, 2)):
    """Small DQN grid on ONE cell, scored on tuning seeds disjoint from the training
    seeds (42-44) and the evaluation seeds (0-4). gamma=0 is the contextual-bandit
    setting: in the reactive formulation the reward of epoch t depends only on epoch t
    and the action, so bootstrapping through i.i.d. next epochs only adds noise."""
    import torch
    torch.set_num_threads(1)
    from src.sixg.agents import train_dqn
    torch.set_num_threads(1)
    kn, load = cell.split(':'); load = float(load); fn = env_fn(KAPPAS[kn], load)
    rows = []
    for gamma in (0.0, 0.5, 0.95):
        for lr in (1e-3, 3e-4):
            sc = []
            for sd in seeds:
                ag, hist, dt = train_dqn(fn(), episodes=episodes, eps1=0.02, seed=sd, lr=lr, gamma=gamma)
                sc.append(episode_table(fn, ag.policy(), TUNE_SEEDS, TUNE_EPISODES).reward.mean())
            rows.append({'gamma': gamma, 'lr': lr, 'tune_reward': float(np.mean(sc)), 'tune_std': float(np.std(sc)),
                         'cell': cell, 'episodes': episodes})
            pd.DataFrame(rows).to_csv(R / 'mux_dqn_tuning.csv', index=False)
            print(f'  gamma={gamma} lr={lr}: tuning reward {np.mean(sc):.4f} +-{np.std(sc):.4f}', flush=True)
    d = pd.DataFrame(rows); b = d.loc[d.tune_reward.idxmax()]
    (R / 'mux_dqn_tuning.json').write_text(json.dumps({'gamma': float(b.gamma), 'lr': float(b.lr),
                                                       'tune_reward': float(b.tune_reward), 'cell': cell}))
    print('  best', dict(b), flush=True)


# ------------------------------------------------------------------ fi (full-information ceiling)
def stage_fi(cells, n_train=16000, n_val=2000, epochs=40):
    """Full-information supervised ceiling: what an agent reading the SAME 15-dim
    observation could do if it saw the reward of ALL 112 actions at every epoch (a DRL
    agent sees only the reward of the action it took). Separates an information limit of
    the observation from an exploration / credit-assignment limit of the learner."""
    import torch, torch.nn as nn
    torch.set_num_threads(1)
    from src.sixg.policies_mux import reward_vector
    out = []
    for cell in cells:
        kn, load = cell.split(':'); load = float(load); fn = env_fn(KAPPAS[kn], load)
        def collect(n, seed):
            env = fn(); env.rng = np.random.default_rng(seed); rng = np.random.default_rng(seed + 1)
            X, Y = [], []
            while len(X) < n:
                o = env.reset(); done = False
                while not done and len(X) < n:
                    rv = reward_vector(env); X.append(o.copy()); Y.append(rv)
                    a = int(rng.integers(env.n_actions)) if rng.random() < 0.5 else int(np.argmax(rv))
                    o, _, done, _ = env.step(a)
            return np.array(X, np.float32), np.array(Y, np.float32)
        t0 = time.time(); Xt, Yt = collect(n_train, 900); Xv, Yv = collect(n_val, 901)
        mu = Yt.mean(1, keepdims=True); sc = float(Yt.std()) + 1e-6
        Tt = torch.tensor((Yt - mu) / sc); Tv = torch.tensor((Yv - Yv.mean(1, keepdims=True)) / sc)
        net = nn.Sequential(nn.Linear(15, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 112))
        opt = torch.optim.Adam(net.parameters(), 1e-3); Xt_, Xv_ = torch.tensor(Xt), torch.tensor(Xv)
        torch.manual_seed(0); best = (1e9, None)
        for ep in range(epochs):
            perm = torch.randperm(len(Xt_))
            for i in range(0, len(perm), 256):
                j = perm[i:i + 256]; loss = ((net(Xt_[j]) - Tt[j]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad(): v = float(((net(Xv_) - Tv) ** 2).mean())
            if v < best[0]: best = (v, {k: x.clone() for k, x in net.state_dict().items()})
        net.load_state_dict(best[1])
        def pol(o, env, net=net):
            with torch.no_grad(): return int(net(torch.tensor(np.asarray(o, np.float32))[None]).argmax(1))
        t = episode_table(fn, pol, EVAL_SEEDS, EVAL_EPISODES); t['algo'] = 'FullInfo-MLP'; t['kappa'] = kn; t['load'] = load
        out.append(t); print(f'  [{kn}|{load}] FullInfo-MLP eval reward {t.reward.mean():.4f} (val mse {best[0]:.4f}, {time.time()-t0:.0f}s)', flush=True)
        pf = R / 'mux_fi_episodes.csv'
        prev = pd.read_csv(pf) if pf.exists() else pd.DataFrame()
        if len(prev): prev = prev[~((prev.kappa.astype(str) == kn) & (prev.load == load))]
        pd.concat([prev, t], ignore_index=True).to_csv(pf, index=False)


# ------------------------------------------------------------------ info (decision-time information)
def stage_info(kappas=('1', '10'), phis=(0.0, 0.5, 0.9, 0.99), load=1.0):
    """Reactive (current epoch visible) vs blind (capacity committed before the epoch is
    seen; only the previous epoch is visible) under a controlled predictability of the
    next epoch's slice mix (phi). Blind candidates: the previous-epoch rules, an
    exponentially-smoothed mix forecaster feeding the same floor rule, and the best FIXED
    action (needs no information at all). Every class is selected on tuning seeds."""
    from src.sixg.policies_mux import ewma_suite, make_static_by_index
    base = {k: v for k, v in full_heuristic_suite().items() if k not in ('Random', 'RoundRobin')}
    rows = []
    for kn in kappas:
        for phi in phis:
            t0 = time.time()
            def best_of(fn, cands):
                tune = {n: episode_table(fn, p, TUNE_SEEDS, TUNE_EPISODES).reward.mean() for n, p in cands.items()}
                nm = max(tune, key=tune.get)
                return nm, episode_table(fn, cands[nm], EVAL_SEEDS, EVAL_EPISODES)
            fr = env_fn(KAPPAS[kn], load, phi=phi, observable='reactive')
            fb = env_fn(KAPPAS[kn], load, phi=phi, observable='blind')
            orc = episode_table(fr, P.oracle_policy, EVAL_SEEDS, EVAL_EPISODES).reward.mean()
            classes = {
                ('reactive', 'original'): (fr, {n: base[n] for n in ORIG}),
                ('reactive', 'floor'): (fr, floor_suite()),
                ('blind', 'original'): (fb, {n: base[n] for n in ORIG}),
                ('blind', 'floor_prev'): (fb, floor_suite()),
                ('blind', 'floor_ewma'): (fb, ewma_suite()),
                ('blind', 'static'): (fb, {f'Static[{a}]': make_static_by_index(a) for a in range(448 // 4)}),
            }
            for (mode, cls), (fn, cands) in classes.items():
                nm, tb = best_of(fn, cands)
                rows.append({'kappa': kn, 'phi': phi, 'mode': mode, 'class': cls, 'policy': nm,
                             'reward': tb.reward.mean(), 'r_oracle': orc,
                             'headroom_pct': 100 * (orc / tb.reward.mean() - 1)})
            d = pd.DataFrame(rows); d.to_csv(R / 'mux_info.csv', index=False)
            q = d[(d.kappa == kn) & (d.phi == phi)].set_index(['mode', 'class']).reward
            print(f"  kappa={kn} phi={phi}: reactive floor {q[('reactive','floor')]:.4f} | blind prev {q[('blind','floor_prev')]:.4f} "
                  f"ewma {q[('blind','floor_ewma')]:.4f} static {q[('blind','static')]:.4f} | oracle {orc:.4f}  [{time.time()-t0:.0f}s]", flush=True)

STAGES = {'audit': stage_audit, 'map': stage_map, 'drl': stage_drl, 'verify': stage_verify}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', nargs='+', default=['audit', 'map'])
    ap.add_argument('--cells', nargs='*', default=['real:1.0', '1:1.0'])
    ap.add_argument('--kappas', nargs='*', default=None); ap.add_argument('--loads', nargs='*', type=float, default=None)
    ap.add_argument('--episodes', type=int, default=800); ap.add_argument('--ppo-iters', type=int, default=300)
    ap.add_argument('--algos', nargs='*', default=['DQN', 'PPO'])
    a = ap.parse_args()
    for s in a.stage:
        print(f'=== STAGE {s} ===', flush=True); t0 = time.time()
        if s == 'map': stage_map(a.kappas, a.loads)
        elif s == 'drl': stage_drl(a.cells, a.episodes, a.ppo_iters, tuple(a.algos))
        elif s == 'tune': stage_tune(a.cells[0], a.episodes)
        elif s == 'fi': stage_fi(a.cells)
        elif s == 'info': stage_info()
        else: STAGES[s]()
        print(f'=== {s} done in {time.time()-t0:.0f}s ===\n', flush=True)
