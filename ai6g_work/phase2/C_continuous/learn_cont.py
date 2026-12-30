"""E3: learned continuous (per-user) PPO vs the rules and bounds, on the identical slots of E2.
Usage: learn_cont.py <mix> <train_seed> [iterations]. Evaluation seeds 300-309, 3 episodes each
(same slots as cont_gap.py). Training seeds (500+) are disjoint from every other seed."""
import sys, pathlib, time, torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); sys.path.insert(0, str(pathlib.Path(__file__).parent))
from contmux import *
from src.sixg.agents_cont import train_cont_ppo
from src.sixg.continuous import rollout_continuous
torch.set_num_threads(1)
mix, ts = sys.argv[1], int(sys.argv[2]); iters = int(sys.argv[3]) if len(sys.argv) > 3 else 400
_ = make_env_fn(mix, 'base'); kappa, phi = KAPPAS[mix]
mk = lambda: ContMux(DF, kappa, phi, users=20, steps=64, load_factor=1.0)
t0 = time.time(); ag, hist, dt = train_cont_ppo(mk(), iterations=iters, horizon=256, device='cpu', seed=ts)
pol = ag.policy(); rows = []
for sd in range(300, 310):
    r, _ = rollout_continuous(mk(), pol, episodes=3, seed=sd)
    rows += [{'mix': mix, 'train_seed': ts, 'seed': sd, 'episode': i, 'reward': x['reward']} for i, x in enumerate(r)]
pd.DataFrame(rows).to_csv(pathlib.Path(__file__).parent / 'out_ppo' / f'{mix}__{ts}__{iters}.csv', index=False)
print(mix, ts, round(np.mean([x['reward'] for x in rows]), 4), f'{time.time()-t0:.0f}s', flush=True)
