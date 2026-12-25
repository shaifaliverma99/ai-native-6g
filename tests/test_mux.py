"""Tests for the Objective-2 multiplexing environment, heuristics and diagnostics."""
import numpy as np, pytest
from src.sixg.env import SixGSliceEnv, rollout
from src.sixg.mux import MuxSliceEnv, real_trace_mix_stats, sampled_mix_stats, slot_mix_stats
from src.sixg import policies as P
from src.sixg.policies_mux import floor_apportion, floor_suite, reward_vector, full_heuristic_suite


@pytest.fixture(scope='module')
def df():
    from src.data import load_primary
    return load_primary()


def test_kappa_none_reproduces_original_env(df):
    """The real-trace condition must go through the SAME numbers as the original env."""
    pol = P.with_discipline(P.demand_proportional, 3)
    a, _ = rollout(SixGSliceEnv(df, disciplines=4), pol, episodes=3, seed=2)
    b, _ = rollout(MuxSliceEnv(df, kappa=None, disciplines=4), pol, episodes=3, seed=2)
    assert np.allclose([x['reward'] for x in a], [x['reward'] for x in b])


def test_real_trace_is_overwhelmingly_single_slice(df):
    st = real_trace_mix_stats(SixGSliceEnv(df))
    assert st['single_slice_frac'] > 0.98 and st['entropy_norm'] < 0.02


def test_generated_epochs_are_wellformed(df):
    env = MuxSliceEnv(df, kappa=1.0); env.rng = np.random.default_rng(0); env.reset()
    assert env._ep.shape == (env.T, env.K)
    for t in range(env.T):
        sl = env.sl[env._ep[t]]
        assert len(sl) == env.K and np.isfinite(env.d[env._ep[t]]).all()
        # every drawn row really belongs to the slice recorded for it
        for g in range(3):
            assert set(env._ep[t][sl == g]) <= set(env.pool[g])


def test_episode_is_deterministic_given_seed(df):
    pol = P.equal_policy
    a, _ = rollout(MuxSliceEnv(df, kappa=0.3), pol, episodes=2, seed=5)
    b, _ = rollout(MuxSliceEnv(df, kappa=0.3), pol, episodes=2, seed=5)
    assert [x['reward'] for x in a] == [x['reward'] for x in b]


def test_mix_entropy_increases_with_kappa(df):
    ents = [sampled_mix_stats(MuxSliceEnv(df, kappa=k), episodes=8)['entropy_norm'] for k in (0.3, 1.0, 10.0, np.inf)]
    assert ents == sorted(ents) and ents[0] < 0.4 < ents[-1]


def test_persistence_makes_consecutive_mixes_more_similar(df):
    def lag1_corr(phi):
        env = MuxSliceEnv(df, kappa=1.0, phi=phi, steps=64); env.rng = np.random.default_rng(0)
        x = []
        for _ in range(12):
            env.reset(); x.append([np.mean(env.sl[env._ep[t]] == 0) for t in range(env.T)])
        x = np.array(x); return np.corrcoef(x[:, :-1].ravel(), x[:, 1:].ravel())[0, 1]
    assert lag1_corr(0.9) > lag1_corr(0.0) + 0.3


def test_very_small_concentration_stays_finite(df):
    env = MuxSliceEnv(df, kappa=1e-4); env.rng = np.random.default_rng(0); env.reset()
    assert np.isfinite(env.d[env._ep]).all()


@pytest.mark.parametrize('shares,present', [([0.9, 0.05, 0.05], [1, 1, 1]), ([0.5, 0.5, 0.0], [1, 1, 0]),
                                            ([0.0, 0.0, 1.0], [0, 0, 1]), ([0.34, 0.33, 0.33], [1, 1, 1])])
def test_floor_apportion_invariants(shares, present):
    u = floor_apportion(shares, present)
    assert u.sum() == 6 and (u >= 0).all()
    assert (u[np.array(present, bool)] >= 1).all() and (u[~np.array(present, bool)] == 0).all()


def test_original_rule_starves_small_slices_floor_rule_does_not(df):
    """The documented weakness that motivates the stronger reference."""
    env = MuxSliceEnv(df, kappa=np.inf, disciplines=4); env.rng = np.random.default_rng(1); o = env.reset()
    w_orig, _ = env.decode(P.demand_proportional(o, env))
    w_floor, _ = env.decode(floor_suite()['Floor[demand]+PropFair'](o, env))
    assert (w_orig == 0).any() and (w_floor > 0).all()


def test_reward_vector_argmax_is_oracle(df):
    env = MuxSliceEnv(df, kappa=1.0, disciplines=4); env.rng = np.random.default_rng(3); env.reset()
    for _ in range(10):
        assert int(np.argmax(reward_vector(env))) == P.oracle_policy(None, env); env.step(0)


def test_oracle_dominates_every_heuristic_in_mixed_epochs(df):
    env = MuxSliceEnv(df, kappa=1.0, disciplines=4); env.rng = np.random.default_rng(4); o = env.reset()
    suite = {k: v for k, v in full_heuristic_suite().items() if k != 'Random'}
    for _ in range(15):
        rv = reward_vector(env)
        for n, p in suite.items():
            assert rv[int(p(o, env))] <= rv.max() + 1e-12
        o, *_ = env.step(0)
