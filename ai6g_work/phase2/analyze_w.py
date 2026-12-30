"""Reward-weight changes: headroom of original/repaired rule (fast seed-block bootstrap)."""
import glob, pathlib, numpy as np, pandas as pd
P2 = pathlib.Path(__file__).resolve().parent; rng = np.random.default_rng(31)
rows = []
for f in sorted(glob.glob(str(P2 / 'B_robust/out_w/*.csv'))):
    d = pd.read_csv(f); m = d.groupby(['role', 'seed']).reward.mean().unstack(0)
    H = lambda x, r: 100 * (x.oracle.mean() / x[r].mean() - 1)
    B = [m.iloc[rng.integers(0, len(m), len(m))] for _ in range(4000)]
    ho = [H(b, 'original') for b in B]; hr = [H(b, 'repaired') for b in B]
    rows.append({'mix': d.mix.iloc[0], 'weights': d.perturbation.iloc[0].split('=')[1], 'H_original': H(m, 'original'), 'H_orig_lo': np.percentile(ho, 2.5),
                 'H_orig_hi': np.percentile(ho, 97.5), 'H_repaired': H(m, 'repaired'), 'H_rep_lo': np.percentile(hr, 2.5), 'H_rep_hi': np.percentile(hr, 97.5),
                 'repaired_beats_original_all_seeds': bool((m.repaired > m.original).all())})
o = pd.DataFrame(rows).sort_values(['mix', 'weights']); o.to_csv(P2 / 'B_robust/weights_summary.csv', index=False)
pd.set_option('display.width', 200); print(o.round(2).to_string(index=False))
