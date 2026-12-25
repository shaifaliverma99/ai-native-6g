"""Controlled traffic-multiplexing variant of the slice-scheduling environment.

WHY THIS EXISTS (Objective 2)
-----------------------------
The public Zenodo trace is ordered in 11 contiguous runs of ONE application type each
(~1,450 rows per run). The simulator serves K=20 consecutive rows per decision epoch,
so 778 of 787 epochs contain users of a SINGLE slice; only 9 epochs sit on a run
boundary (see `slot_mix_stats`, `experiments/run_mux.py --stage audit`). With one
active slice the weight decision is almost trivial ("give that slice everything"),
which is a structural reason why a demand-proportional rule lands near the oracle.

This module removes that confound while keeping everything else real:

  * every user's demand d_k, latency l_k and signal s_k is a REAL trace row;
  * only the SLICE MIX of each epoch is generated, by a two-parameter process:

        eps_t ~ Dirichlet(kappa * pi0)                 # fresh mix draw
        pi_t  = phi * pi_{t-1} + (1-phi) * eps_t       # temporal persistence
        n_t   ~ Multinomial(K, pi_t)                   # users per slice
        users of slice g are drawn uniformly from the real rows of slice g

    kappa -> inf : every epoch has the same mix pi0 (smooth multiplexing)
    kappa -> 0   : every epoch is dominated by one slice (bursty mix)
    phi          : how predictable the next epoch's mix is from the last one

The real trace corresponds to the corner kappa -> 0, phi -> 1 (the mix is one slice and
it changes only at 9 boundaries). `kappa=None` reproduces the original environment
exactly, so the real-trace condition is run through the same code path.

pi0 is the empirical share of trace rows per slice (data-driven, not chosen).

SCOPE: this is a controlled perturbation of the MIX PROCESS, not a model of real
multi-tenant traffic. Results are simulation results on real per-user statistics under a
synthetic mixing process; they are not measurements of any operator network.
"""
import numpy as np
from .env import SixGSliceEnv

def _dirichlet(rng, alpha):
    """Dirichlet draw that stays finite for very small concentrations (a plain
    `rng.dirichlet` can return NaN when every gamma variate underflows)."""
    g = rng.gamma(np.maximum(alpha, 1e-12))
    s = g.sum()
    if not np.isfinite(s) or s <= 0:                     # all underflowed: pick one slice
        g = np.zeros_like(alpha); g[rng.choice(len(alpha), p=alpha / alpha.sum())] = 1.0
        s = 1.0
    return g / s


class MuxSliceEnv(SixGSliceEnv):
    """SixGSliceEnv whose per-epoch slice mix is generated (see module docstring)."""

    def __init__(self, df, kappa=None, phi=0.0, **kw):
        super().__init__(df, **kw)
        self.kappa = kappa                  # None => original trace order
        self.phi = float(phi)
        counts = np.bincount(self.sl, minlength=3).astype(float)
        self.pi0 = counts / counts.sum()    # empirical slice share of trace rows
        self.pool = [np.flatnonzero(self.sl == g) for g in range(3)]
        self._ep = None                     # cached episode arrays (T, K)

    # ---- episode generation ----------------------------------------------------
    def _draw_episode(self):
        T, K = self.T, self.K
        idx = np.empty((T, K), dtype=np.int64)
        pi_prev = None
        for t in range(T):
            if np.isinf(self.kappa):
                eps = self.pi0.copy()
            else:
                eps = _dirichlet(self.rng, self.kappa * self.pi0)
            pi = eps if (pi_prev is None or self.phi <= 0) else self.phi * pi_prev + (1 - self.phi) * eps
            pi = pi / pi.sum(); pi_prev = pi
            n = self.rng.multinomial(K, pi)
            rows = [self.rng.choice(self.pool[g], size=int(n[g])) for g in range(3) if n[g] > 0]
            idx[t] = np.concatenate(rows)
        return idx

    def reset(self, start=None):
        if self.kappa is None:
            return super().reset(start)
        self.t = 0; self._prev = (0.0, 1.0, np.zeros(3)); self._lag = None
        self._ep = self._draw_episode()
        return self._obs()

    def _slot(self):
        if self.kappa is None:
            return super()._slot()
        k = self._ep[self.t]
        return self.d[k] * self.load, self.l[k], self.s[k], self.sl[k]

    def config(self):
        c = super().config()
        c.update({'kappa': None if self.kappa is None else float(self.kappa), 'phi': self.phi,
                  'pi0': [round(float(x), 4) for x in self.pi0]})
        return c


# ---- diagnostics ----------------------------------------------------------------
def slot_mix_stats(sl_matrix, d_matrix=None):
    """Mix statistics of a (T, K) matrix of slice ids.

    single_slice_frac : fraction of epochs whose users all belong to one slice
    entropy_norm      : mean Shannon entropy of the per-epoch user shares, divided by
                        log2(3), so 0 = single slice and 1 = perfectly balanced
    active_slices     : mean number of slices with at least one user
    """
    T = sl_matrix.shape[0]
    ent = np.empty(T); act = np.empty(T)
    for t in range(T):
        c = np.bincount(sl_matrix[t], minlength=3).astype(float)
        p = c / c.sum(); nz = p[p > 0]
        ent[t] = float(-(nz * np.log2(nz)).sum()) / np.log2(3); act[t] = len(nz)
    out = {'single_slice_frac': float((act == 1).mean()),
           'entropy_norm': float(ent.mean()), 'active_slices': float(act.mean()),
           'epochs': int(T)}
    if d_matrix is not None:
        dsh = np.empty(T)
        for t in range(T):
            dd = np.array([d_matrix[t][sl_matrix[t] == g].sum() for g in range(3)])
            dsh[t] = dd.max() / (dd.sum() + 1e-9)
        out['top_slice_demand_share'] = float(dsh.mean())
    return out


def real_trace_mix_stats(env):
    """Mix statistics of the ORIGINAL environment: non-overlapping K-row epochs that
    tile the whole trace, exactly the epochs the simulator serves."""
    K = env.K; n = len(env.d) // K
    sl = env.sl[: n * K].reshape(n, K); d = env.d[: n * K].reshape(n, K)
    return slot_mix_stats(sl, d)


def sampled_mix_stats(env, episodes=20, seed=0):
    """Mix statistics of a MuxSliceEnv, measured on generated episodes."""
    env.rng = np.random.default_rng(seed); S = []; D = []
    for _ in range(episodes):
        env.reset()
        S.append(env.sl[env._ep]); D.append(env.d[env._ep])
    return slot_mix_stats(np.concatenate(S), np.concatenate(D))
