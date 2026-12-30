"""Joint grid capacity x borrowing ceiling (3x3 per mix). Cells with one factor at base come from
the one-at-a-time runs. Fast bootstrap on per-seed means (equal episodes per seed)."""
import pathlib, numpy as np, pandas as pd
P2 = pathlib.Path(__file__).resolve().parent; rng = np.random.default_rng(777)
def load(mix, c, o):
    if (c, o) == (0.6, 1.5): f = f'B_robust/out/{mix}__base.csv'
    elif o == 1.5: f = f'B_robust/out/{mix}__capacity={c}.csv'
    elif c == 0.6: f = f'B_robust/out/{mix}__overbook={o}.csv'
    else: f = f'B_robust/out_joint/{mix}__joint:capacity={c},overbook={o}.csv'
    return pd.read_csv(P2 / f)
rows = []
for mix in ('real', 'k1', 'kinf'):
    for c in (0.3, 0.6, 1.0):
        for o in (1.0, 1.5, 3.0):
            d = load(mix, c, o); m = d.groupby(['role', 'seed']).reward.mean().unstack(0)   # per-seed means
            def H(x, r): return 100 * (x.oracle.mean() / x[r].mean() - 1)
            B = [m.iloc[rng.integers(0, len(m), len(m))] for _ in range(4000)]
            ho = [H(b, 'original') for b in B]; hr = [H(b, 'repaired') for b in B]
            rows.append({'mix': mix, 'capacity': c, 'ceiling': o, 'H_original': H(m, 'original'), 'H_orig_lo': np.percentile(ho, 2.5), 'H_orig_hi': np.percentile(ho, 97.5),
                         'H_repaired': H(m, 'repaired'), 'H_rep_lo': np.percentile(hr, 2.5), 'H_rep_hi': np.percentile(hr, 97.5),
                         'repaired_beats_original_all_seeds': bool((m.repaired > m.original).all())})
o = pd.DataFrame(rows); o.to_csv(P2 / 'B_robust/joint_summary.csv', index=False)
pd.set_option('display.width', 200); print(o.round(2).to_string(index=False))
