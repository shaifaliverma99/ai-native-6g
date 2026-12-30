"""E2: how much does the 112-action restriction hide?  Per slot, on identical slots:
discrete oracle (112 actions) vs continuous best-found bound (per-user allocation; the candidate
set contains all 112 discrete allocations, so the gap is >= 0 by construction) vs the original
and repaired rules.  Usage: cont_gap.py <mix> <perturbation> <seed>   (seed from 300-309)."""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from p2lib import *
from src.sixg.continuous import ContinuousAllocEnv, p_capped_need
from src.sixg.env import SixGSliceEnv
from src.sixg.policies_mux import make_floor
from src.sixg import policies as PP

class ContMux(ContinuousAllocEnv):
    """ContinuousAllocEnv driven by the Mux slice-mix process (same trace rows, same slots)."""
    def __init__(self, df, kappa, phi, **kw):
        super().__init__(df, disciplines=4, **kw)
        self.kappa, self.phi = kappa, phi
        counts = np.bincount(self.sl, minlength=3).astype(float); self.pi0 = counts / counts.sum()
        self.pool = [np.flatnonzero(self.sl == g) for g in range(3)]; self._ep = None
    _draw_episode = MuxSliceEnv._draw_episode
    def reset(self, start=None):
        if self.kappa is None:
            return super().reset(start)
        self.t = 0; self._prev = (0.0, 1.0, np.zeros(3)); self._lag = None
        self._ep = self._draw_episode(); return self.observe()
    def _slot(self):
        if self.kappa is None: return super()._slot()
        k = self._ep[self.t]; return self.d[k] * self.load, self.l[k], self.s[k], self.sl[k]

mix, pert, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
kw = apply_perturb(pert) if False else None
_ = make_env_fn(mix, pert)                      # applies constants / SLA scaling in this process
kappa, phi = KAPPAS[mix]; envkw = PERTURB[pert].get('env', {})
e = ContMux(DF, kappa, phi, users=20, steps=64, load_factor=1.0, **envkw)
e.rng = np.random.default_rng(seed)
orig_rule = PP.with_discipline(PP.demand_proportional, 3)       # DemandProp+SmallestFirst
rep_rule = make_floor('demand', 3)                              # Floor[demand]+SmallestFirst
n = len(e.ACTIONS); rows = []; EPISODES = 3; t0 = time.time()
for ep in range(EPISODES):
    e.reset()
    while True:
        d, l, s, sl = e._slot(); ef = e._eff(s)
        rv = np.empty(n * 4)
        for a in range(n * 4):
            b, _ = e.allocate(e.ACTIONS[a % n], d, ef, sl, a // n)
            rv[a] = e._reward(e._metrics(b, d, l, s, sl, ef))
        obs = SixGSliceEnv._features(e, d, l, s, sl)
        _, _, r_cont = e.best_found_composite()
        bc = p_capped_need(None, e)
        rows.append({'mix': mix, 'perturbation': pert, 'seed': seed, 'episode': ep, 't': e.t,
                     'discrete_oracle': rv.max(), 'continuous_best_found': r_cont,
                     'original_rule': rv[orig_rule(obs, e)], 'repaired_rule': rv[rep_rule(obs, e)],
                     'capped_need': e._reward(e._metrics(bc, d, l, s, sl, ef)),
                     'load': float(d.sum() / e.capacity)})
        _, _, done, _ = e.step(bc)
        if done: break
df = pd.DataFrame(rows)
df.to_csv(pathlib.Path(__file__).parent / 'out' / f'{mix}__{pert}__{seed}.csv', index=False)
print(mix, pert, seed, len(df), f'{time.time()-t0:.0f}s',
      (df.continuous_best_found - df.discrete_oracle).min().round(6),
      (100 * (df.continuous_best_found / df.discrete_oracle - 1)).mean().round(4), flush=True)
