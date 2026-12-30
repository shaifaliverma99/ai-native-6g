"""Aggregate E1 and E2. Headroom H = 100*(R_ref/R_policy - 1) on pooled means; 95% CI by
bootstrap over the 10 evaluation seeds (blocks), 4000 resamples, fixed RNG."""
import glob, pathlib, numpy as np, pandas as pd
P2 = pathlib.Path(__file__).resolve().parent; rng = np.random.default_rng(12345)
def boot(fn, df, key='seed', B=4000):
    seeds = df[key].unique(); groups = {s: df[df[key] == s] for s in seeds}; v = []
    for _ in range(B):
        pick = rng.choice(seeds, len(seeds)); v.append(fn(pd.concat([groups[s] for s in pick])))
    return np.percentile(v, [2.5, 97.5])
# ---- E1
d = pd.concat(pd.read_csv(f) for f in glob.glob(str(P2 / 'B_robust/out/*.csv')))
rows = []
for (mix, pert), g in d.groupby(['mix', 'perturbation']):
    m = g.groupby('role').reward.mean()
    hf = lambda x, r: 100 * (x[x.role == 'oracle'].reward.mean() / x[x.role == r].reward.mean() - 1)
    lo_o, hi_o = boot(lambda x: hf(x, 'original'), g); lo_r, hi_r = boot(lambda x: hf(x, 'repaired'), g)
    gap = lambda x: x[x.role == 'repaired'].reward.mean() - x[x.role == 'original'].reward.mean()
    lo_g, hi_g = boot(gap, g)
    rows.append({'mix': mix, 'perturbation': pert, 'original_rule': g[g.role == 'original'].policy.iloc[0],
        'repaired_rule': g[g.role == 'repaired'].policy.iloc[0], 'R_oracle': m['oracle'], 'R_original': m['original'],
        'R_repaired': m['repaired'], 'H_original_pct': hf(g, 'original'), 'H_orig_lo': lo_o, 'H_orig_hi': hi_o,
        'H_repaired_pct': hf(g, 'repaired'), 'H_rep_lo': lo_r, 'H_rep_hi': hi_r,
        'repaired_minus_original': gap(g), 'gap_lo': lo_g, 'gap_hi': hi_g,
        'sla_original': g[g.role == 'original'].sla.mean(), 'sla_repaired': g[g.role == 'repaired'].sla.mean(),
        'sla_oracle': g[g.role == 'oracle'].sla.mean()})
e1 = pd.DataFrame(rows).sort_values(['mix', 'perturbation']); e1.to_csv(P2 / 'B_robust/robustness_summary.csv', index=False)
# ---- E2
c = pd.concat(pd.read_csv(f) for f in glob.glob(str(P2 / 'C_continuous/out/*.csv')))
rows = []
for (mix, pert), g in c.groupby(['mix', 'perturbation']):
    H = lambda x, num, den: 100 * (x[num].mean() / x[den].mean() - 1)
    r = {'mix': mix, 'perturbation': pert, 'slots': len(g), 'min_cont_minus_disc': (g.continuous_best_found - g.discrete_oracle).min()}
    for name, (a, b) in {'hidden_headroom_pct': ('continuous_best_found', 'discrete_oracle'),
                         'repaired_vs_cont_pct': ('continuous_best_found', 'repaired_rule'),
                         'original_vs_cont_pct': ('continuous_best_found', 'original_rule'),
                         'repaired_vs_disc_pct': ('discrete_oracle', 'repaired_rule'),
                         'cappedneed_vs_cont_pct': ('continuous_best_found', 'capped_need')}.items():
        r[name] = H(g, a, b); lo, hi = boot(lambda x: H(x, a, b), g); r[name + '_lo'], r[name + '_hi'] = lo, hi
    r['slots_strictly_better_pct'] = 100 * ((g.continuous_best_found - g.discrete_oracle) > 1e-9).mean()
    r['p90_slot_gain_pct'] = np.percentile(100 * (g.continuous_best_found / g.discrete_oracle - 1), 90)
    rows.append(r)
e2 = pd.DataFrame(rows).sort_values(['mix', 'perturbation']); e2.to_csv(P2 / 'C_continuous/continuous_summary.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(e1[['mix', 'perturbation', 'H_original_pct', 'H_orig_lo', 'H_orig_hi', 'H_repaired_pct', 'H_rep_lo', 'H_rep_hi', 'repaired_minus_original', 'gap_lo', 'gap_hi']].round(3).to_string(index=False))
print(e2[['mix', 'perturbation', 'slots', 'min_cont_minus_disc', 'hidden_headroom_pct', 'hidden_headroom_pct_lo', 'hidden_headroom_pct_hi', 'repaired_vs_cont_pct', 'repaired_vs_cont_pct_lo', 'repaired_vs_cont_pct_hi', 'original_vs_cont_pct', 'slots_strictly_better_pct']].round(3).to_string(index=False))
