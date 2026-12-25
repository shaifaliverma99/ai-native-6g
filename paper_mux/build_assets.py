"""Builds every figure, table and in-text number of the Objective-2 paper from results/*.csv.
Nothing is typed by hand. Run:  python paper_mux/build_assets.py"""
import pathlib, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; RES = HERE.parent / 'results'
FIG = HERE / 'figures'; TAB = HERE / 'tables'; FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, GREY, INK = '#257de0', '#f47230', '#00b894', '#9c9c9c', '#191919'
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'axes.labelcolor': INK, 'text.color': INK,
                     'xtick.color': '#444444', 'ytick.color': '#444444', 'figure.dpi': 150,
                     'pdf.fonttype': 42})
KORD = ['real', '0.3', '1', '3', '10', 'inf']; KLAB = {'real': 'real trace', 'inf': r'$\infty$'}
def klab(k): return KLAB.get(k, k)
M = {}                                   # macros -> numbers in the text
def mac(name, val): M[name] = val
rng = np.random.default_rng(0)

def boot_headroom(orc, pol, n=2000):
    """95% CI of 100*(mean(oracle)/mean(policy)-1), resampling PAIRED episodes."""
    orc, pol = np.asarray(orc), np.asarray(pol); idx = rng.integers(0, len(orc), (n, len(orc)))
    h = 100 * (orc[idx].mean(1) / pol[idx].mean(1) - 1); return np.percentile(h, [2.5, 97.5])

# ---------------------------------------------------------------- audit + Fig 1
aud = pd.read_csv(RES / 'mux_audit.csv'); runs = pd.read_csv(RES / 'mux_trace_runs.csv')
real = aud[aud.kappa == 'real'].iloc[0]
mac('RealSingle', f'{100*real.single_slice_frac:.1f}'); mac('RealEntropy', f'{real.entropy_norm:.3f}')
mac('RealEpochs', int(real.epochs)); mac('RealMixedEpochs', int(round((1-real.single_slice_frac)*real.epochs)))
mac('NRuns', len(runs)); mac('RunMean', f'{runs.rows.mean():.0f}')
fig, ax = plt.subplots(2, 1, figsize=(3.5, 3.5), gridspec_kw={'height_ratios': [1, 1.5], 'hspace': 0.75})
col = {'eMBB': BLUE, 'URLLC': ORANGE, 'mMTC': AQUA}
for _, r in runs.iterrows():
    ax[0].barh(0, r.rows, left=r.start_row, color=col[r.slice], edgecolor='white', linewidth=1.0, height=0.6)
for s, c in col.items(): ax[0].barh(-5, 0, color=c, label=s)
ax[0].set_ylim(-0.6, 0.6); ax[0].set_yticks([]); ax[0].set_xlim(0, runs.rows.sum())
ax[0].set_xlabel('trace row (time order, 5 s per row)'); ax[0].spines['left'].set_visible(False)
ax[0].legend(ncol=3, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1, columnspacing=1.2)
ax[0].set_title('(a) the public trace is 11 single-application runs', fontsize=8, pad=18, loc='left')
ks = [k for k in KORD if k in set(aud.kappa)]; v = [100 * aud[aud.kappa == k].single_slice_frac.iloc[0] for k in ks]
ax[1].bar(range(len(ks)), v, color=[GREY if k == 'real' else BLUE for k in ks], width=0.62)
for i, y in enumerate(v): ax[1].text(i, y + 2, f'{y:.1f}', ha='center', fontsize=7)
ax[1].set_xticks(range(len(ks))); ax[1].set_xticklabels([klab(k) for k in ks]); ax[1].set_ylim(0, 112)
ax[1].set_ylabel('single-slice epochs (%)'); ax[1].set_xlabel(r'mix concentration $\kappa$ (generated conditions)')
ax[1].set_title('(b) share of epochs in which only one slice is active', fontsize=8, loc='left')
fig.savefig(FIG / 'fig_trace.pdf', bbox_inches='tight'); plt.close(fig)

rows = []
for k in ks:
    a = aud[aud.kappa == k].iloc[0]
    rows.append(f"{'real trace' if k=='real' else ('$\\kappa=\\infty$' if k=='inf' else '$\\kappa='+k+'$')} & {100*a.single_slice_frac:.1f} & {a.entropy_norm:.3f} & {a.active_slices:.2f} & {a.top_slice_demand_share:.3f} \\\\")
(TAB / 'tab_audit.tex').write_text('\\begin{tabular}{lrrrr}\\toprule\nCondition & Single-slice (\\%) & $\\bar H$ & Active slices & Top-slice demand \\\\\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\\end{tabular}\n')

# ---------------------------------------------------------------- map + Fig 2
mp = pd.read_csv(RES / 'mux_map_summary.csv'); mp['kappa'] = mp.kappa.astype(str)
ep = pd.read_csv(RES / 'mux_map_episodes.csv'); ep['kappa'] = ep.kappa.astype(str)
loads = sorted(mp.load.unique())
def piv(c): return mp.pivot(index='kappa', columns='load', values=c).reindex(KORD)
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw={'wspace': 0.28})
for a, c, t in zip(axs, ['headroom_original_pct', 'headroom_floor_pct'],
                   ['(a) original demand-proportional rule', '(b) floor-repaired rule']):
    z = piv(c); im = a.imshow(z.values, cmap='Blues', aspect='auto', vmin=0, vmax=max(z.values.max(), 1))
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            val = z.values[i, j]; a.text(j, i, f'{val:.1f}', ha='center', va='center', fontsize=7,
                                         color='white' if val > 0.55 * z.values.max() else INK)
    a.set_xticks(range(len(loads))); a.set_xticklabels([f'{l:g}' for l in loads])
    a.set_yticks(range(len(KORD))); a.set_yticklabels([klab(k) for k in KORD])
    a.set_xlabel(r'offered load ($\times$ trace demand)'); a.set_ylabel(r'mix concentration $\kappa$')
    a.set_title(t, fontsize=8, loc='left'); a.spines[:].set_visible(False); a.tick_params(length=0)
    cb = fig.colorbar(im, ax=a, fraction=0.05, pad=0.02); cb.set_label('headroom to oracle (%)', fontsize=7); cb.outline.set_visible(False)
fig.savefig(FIG / 'fig_map.pdf', bbox_inches='tight'); plt.close(fig)

hh = {}
for (k, l), g in ep.groupby(['kappa', 'load']):
    o = g[g.role == 'oracle'].sort_values(['seed', 'episode']).reward.values
    for role in ('best_original', 'best_floor'):
        p = g[g.role == role].sort_values(['seed', 'episode']).reward.values
        hh[(k, l, role)] = (100 * (o.mean() / p.mean() - 1), *boot_headroom(o, p))
sel = [0.5, 1.0, 2.0, 3.0]; rws = []
for k in KORD:
    cells = []
    for l in sel:
        a, lo, hi = hh[(k, l, 'best_original')]; b, lo2, hi2 = hh[(k, l, 'best_floor')]
        cells.append(f'{a:.1f} / {b:.1f}')
    rws.append(f"{'real trace' if k=='real' else ('$\\kappa=\\infty$' if k=='inf' else '$\\kappa='+k+'$')} & " + ' & '.join(cells) + ' \\\\')
(TAB / 'tab_map.tex').write_text('\\begin{tabular}{l' + 'r' * len(sel) + '}\\toprule\nCondition & ' + ' & '.join(f'load {l:g}$\\times$' for l in sel) + ' \\\\\\midrule\n' + '\n'.join(rws) + '\n\\bottomrule\\end{tabular}\n')
mixed = mp[mp.kappa != 'real']
mac('OrigRealNom', f"{hh[('real',1.0,'best_original')][0]:.2f}")
mac('FloorRealNom', f"{hh[('real',1.0,'best_floor')][0]:.2f}")
mac('FloorRealMax', f'{mp[mp.kappa=="real"].headroom_floor_pct.max():.1f}')
mac('OrigMixMin', f'{mixed.headroom_original_pct.min():.1f}'); mac('OrigMixMax', f'{mixed.headroom_original_pct.max():.1f}')
mac('FloorMixMax', f'{mixed.headroom_floor_pct.max():.2f}'); mac('FloorMixMean', f'{mixed.headroom_floor_pct.mean():.2f}')
nom = mp[mp.load == 1.0].set_index('kappa')
mac('OrigInfNom', f"{nom.loc['inf','headroom_original_pct']:.1f}"); mac('OrigOneNom', f"{nom.loc['1','headroom_original_pct']:.1f}")
mac('FloorInfNom', f"{nom.loc['inf','headroom_floor_pct']:.2f}"); mac('FloorOneNom', f"{nom.loc['1','headroom_floor_pct']:.2f}")
mac('OrigPointThreeNom', f"{nom.loc['0.3','headroom_original_pct']:.1f}")
mac('NCells', len(mp))
mac('SlaOrigInfNom', f"{100*nom.loc['inf','sla_original']:.0f}"); mac('SlaFloorInfNom', f"{100*nom.loc['inf','sla_floor']:.0f}")
mac('SlaOrcInfNom', f"{100*nom.loc['inf','sla_oracle']:.0f}")

# ---------------------------------------------------------------- optional stages
def optional(path): return pd.read_csv(path) if path.exists() else None
exec(open(HERE / 'build_assets_part2.py').read()) if (HERE / 'build_assets_part2.py').exists() else None

(HERE / 'macros.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M.items()))
print('wrote', len(M), 'macros')
