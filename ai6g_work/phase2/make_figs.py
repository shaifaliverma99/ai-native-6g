import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'axes.linewidth': 0.5})
BL, OR = '#0072B2', '#D55E00'                    # Okabe-Ito blue / vermillion; markers differ too
e = pd.read_csv('B_robust/robustness_summary.csv')
order = ['base'] + [p for p in e.perturbation.unique() if p != 'base']
order = ['base', 'capacity=0.3', 'capacity=0.45', 'capacity=0.8', 'capacity=1.0', 'overbook=1.0', 'overbook=1.25', 'overbook=2.0',
         'overbook=3.0', 'spillover=off', 'snr_clip=15.0', 'snr_clip=45.0', 'alpha=1.0', 'alpha=4.0', 'sla_latency_x0.5',
         'sla_latency_x2.0', 'sla_rate_x0.8', 'sla_rate_x1.2']
lab = {'base': 'base', 'capacity=0.3': 'capacity 0.30', 'capacity=0.45': 'capacity 0.45', 'capacity=0.8': 'capacity 0.80',
       'capacity=1.0': 'capacity 1.00', 'overbook=1.0': 'ceiling 1.0', 'overbook=1.25': 'ceiling 1.25', 'overbook=2.0': 'ceiling 2.0',
       'overbook=3.0': 'ceiling 3.0', 'spillover=off': 'no spillover', 'snr_clip=15.0': 'SNR clip 15 dB', 'snr_clip=45.0': 'SNR clip 45 dB',
       'alpha=1.0': 'latency slope 1', 'alpha=4.0': 'latency slope 4', 'sla_latency_x0.5': 'latency target x0.5',
       'sla_latency_x2.0': 'latency target x2', 'sla_rate_x0.8': 'rate target x0.8', 'sla_rate_x1.2': 'rate target x1.2'}
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.9), sharey=True)
for ax, mix, ttl in zip(axs, ['k1', 'kinf'], ['(a) random mix, $\\kappa=1$', '(b) fixed mix, $\\kappa\\to\\infty$']):
    d = e[e.mix == mix].set_index('perturbation').loc[order]; y = np.arange(len(order))[::-1]
    ax.hlines(y, d.H_repaired_pct, d.H_original_pct, color='#999999', lw=0.6)
    ax.errorbar(d.H_repaired_pct, y, xerr=[d.H_repaired_pct - d.H_rep_lo, d.H_rep_hi - d.H_repaired_pct], fmt='o', color=BL, ms=3.5, lw=0.7, label='repaired rule')
    ax.errorbar(d.H_original_pct, y, xerr=[d.H_original_pct - d.H_orig_lo, d.H_orig_hi - d.H_original_pct], fmt='s', color=OR, ms=3.5, lw=0.7, label='original rule')
    ax.set_xscale('log'); ax.set_xlim(0.03, 60); ax.set_title(ttl, fontsize=7.5); ax.set_xlabel('headroom to oracle (%), log scale')
    ax.set_yticks(y); ax.set_yticklabels([lab[o] for o in order]); ax.grid(axis='x', lw=0.3, color='#dddddd'); ax.tick_params(length=2)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
axs[0].legend(loc='lower left', frameon=False, fontsize=6.5)
plt.tight_layout(); plt.savefig('paper/fig_robust.pdf'); plt.close()
c = pd.read_csv('C_continuous/continuous_summary.csv')
P = ['base', 'capacity=0.3', 'capacity=0.45', 'capacity=0.8', 'overbook=1.0', 'overbook=3.0', 'sla_latency_x0.5']
pl = ['base', 'cap 0.30', 'cap 0.45', 'cap 0.80', 'ceiling 1.0\n(=no spill.)', 'ceiling 3.0', 'lat. x0.5']
fig, ax = plt.subplots(figsize=(3.45, 2.2)); w = 0.26
for i, (mix, col, nm) in enumerate([('real', '#000000', 'real trace'), ('k1', BL, '$\\kappa=1$'), ('kinf', OR, '$\\kappa\\to\\infty$')]):
    d = c[c.mix == mix].set_index('perturbation').loc[P]; x = np.arange(len(P)) + (i - 1) * w
    ax.bar(x, d.hidden_headroom_pct, w, color=col, label=nm, yerr=[d.hidden_headroom_pct - d.hidden_headroom_pct_lo, d.hidden_headroom_pct_hi - d.hidden_headroom_pct], error_kw=dict(lw=0.5, capsize=1))
ax.set_xticks(np.arange(len(P))); ax.set_xticklabels(pl, fontsize=5.5); ax.set_ylabel('hidden headroom (%)'); ax.legend(frameon=False, fontsize=6)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig('paper/fig_hidden.pdf'); plt.close()
