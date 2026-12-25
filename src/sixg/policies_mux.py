"""Strengthened hand-designed heuristics for contended (multi-slice) epochs.

The original suite (`policies.py`) turns observed per-slice demand shares into slice
weights by snapping to the nearest point of the 1/6-grid. That is adequate when one slice
dominates the epoch, but a slice holding < 1/12 of the demand snaps to weight ZERO, and a
zero-weight slice receives nothing (its overbooking ceiling is 1.5 x 0 = 0). With
URLLC's strict SLA that is a plain design weakness of the baseline, not of heuristics in
general.

Comparing a learner with that weakness would repeat the exact error this project warns
about (a gain over a weak reference). So we add the obvious repair and let the learner
face the stronger reference:

  floor_apportion : largest-remainder apportionment of the 6 grid units, guaranteeing
                    every slice that has users at least one unit.

Variants differ in the share they apportion (demand or need = demand / efficiency) and in
the intra-slice discipline. All are deployable: they read only the 15-dim observation
that the learned agents also read.
"""
import numpy as np

UNITS = 6   # grid granularity 1/6, matching SixGSliceEnv.ACTIONS


def floor_apportion(shares, present, units=UNITS):
    """Integer units per slice: >=1 for every present slice, the rest by largest remainder."""
    shares = np.asarray(shares, float); present = np.asarray(present, bool)
    u = np.zeros(3, int); u[present] = 1
    if not present.any():
        return np.array([2, 2, 2])
    rem = units - u.sum()
    if rem < 0:                                   # more present slices than units (never for 3/6)
        rem = 0
    s = np.where(present, shares, 0.0); s = s / (s.sum() + 1e-12)
    target = s * rem
    add = np.floor(target).astype(int); u += add
    left = units - u.sum()
    order = np.argsort(-(target - add))
    for g in order[:left]:
        if present[g]:
            u[g] += 1
    while u.sum() < units:                         # numerical safety
        u[int(np.argmax(np.where(present, s, -1)))] += 1
    return u


def _action_index(env, units, disc):
    w = np.asarray(units, float) / UNITS
    n = len(env.ACTIONS)
    a = int(np.argmin(np.abs(env.ACTIONS - w).sum(1)))
    return a + disc * n


def make_floor(mode, disc):
    """mode: 'demand' or 'need'."""
    def pol(o, env):
        d = np.array([o[0], o[4], o[8]]); e = np.maximum(np.array([o[1], o[5], o[9]]) * 2, 1e-6)
        present = np.array([o[2], o[6], o[10]]) > 0
        sh = d if mode == 'demand' else d / e
        return _action_index(env, floor_apportion(sh, present), disc)
    return pol


DISC = {0: 'PropFair', 1: 'MaxCI', 2: 'Coverage', 3: 'SmallestFirst'}


def floor_suite():
    s = {}
    for mode in ('demand', 'need'):
        for d, n in DISC.items():
            s[f'Floor[{mode}]+{n}'] = make_floor(mode, d)
    return s


def full_heuristic_suite():
    """Original heuristics + strengthened floor heuristics (no oracle, no learners)."""
    from .policies import heuristic_suite
    s = heuristic_suite()
    s.update(floor_suite())
    return s


def reward_vector(env):
    """Reward of EVERY one of the env's actions on the CURRENT epoch (same arithmetic as
    `policies.oracle_policy`, which is its argmax). Used by the oracle-style references."""
    from .env import ALPHA, P_STATIC, BETA, jain
    d, l, s, sl = env._slot(); e = env._eff(s); out = np.empty(env.n_actions)
    for a in range(env.n_actions):
        w, disc = env.decode(a); b, _ = env.allocate(w, d, e, sl, disc)
        served = np.minimum(d, b * e); unmet = np.maximum(d - served, 0.0); sat = served / (d + 1e-9)
        lat = l * (1.0 + ALPHA * unmet / (d + 1e-9))
        viol = (lat > env.lat_budget[sl]) | (sat < env.rate_req[sl])
        power = P_STATIC + BETA * b.sum()
        info = {'throughput_mbps': served.sum(), 'demand_mbps': d.sum(), 'latency_ms': lat.mean(),
                'sla_violation_rate': viol.mean(), 'fairness': jain(sat),
                'energy_eff_mbps_per_w': served.sum() / power,
                'waste': max(0.0, env.capacity - b.sum()) / env.capacity * float(unmet.sum() > 1.0)}
        out[a] = env._reward(info)
    return out


def make_ewma_floor(mode, disc, alpha):
    """Forecast-driven floor rule for the BLIND setting: exponentially smoothed estimate of
    the observation (a minimal 'predict' step), then the same floor apportionment
    ('optimise' step). alpha=1 is 'use the previous epoch', smaller alpha averages more
    history. The forecaster keeps state across epochs and resets at t == 0."""
    st = {'f': None}
    def pol(o, env):
        if env.t == 0: st['f'] = None
        o = np.asarray(o, float)
        if np.any(o):                                   # blind obs is all-zero at t=0
            st['f'] = o.copy() if st['f'] is None else alpha * o + (1 - alpha) * st['f']
        f = st['f'] if st['f'] is not None else o
        d = np.array([f[0], f[4], f[8]]); e = np.maximum(np.array([f[1], f[5], f[9]]) * 2, 1e-6)
        present = np.array([f[2], f[6], f[10]]) > 0
        sh = d if mode == 'demand' else d / e
        return _action_index(env, floor_apportion(sh, present), disc)
    return pol


def ewma_suite(alphas=(0.1, 0.2, 0.4)):
    s = {}
    for al in alphas:
        for mode in ('demand', 'need'):
            for d, n in DISC.items():
                s[f'EWMA{al}[{mode}]+{n}'] = make_ewma_floor(mode, d, al)
    return s


def make_static_by_index(a):
    """Fixed action: needs no observation at all (the information-free reference)."""
    return lambda o, env, a=a: int(a)
