"""Build every figure, table and in-text number of paper_fresh from results/*.csv.
Nothing in main.tex is typed by hand: numbers are macros in macros.tex."""
import pathlib, pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
R = HERE.parent/'results'; F = HERE/'figures'; T = HERE/'tables'
rd = lambda n: pd.read_csv(R/n)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 200, 'savefig.bbox': 'tight'})
BLUE, ORANGE, GREY, GREEN, RED = '#0072B2', '#E69F00', '#7f7f7f', '#009E73', '#D55E00'

base = rd('table3_baselines.csv'); drl = rd('table3_drl.csv')
bre = base[base.observable == 'reactive'].set_index('method')
dre = drl[drl.observable == 'reactive'].set_index('method')
orc = bre.loc['Oracle(upper bound)', 'reward']
heur = bre.drop(['Oracle(upper bound)']).reward
best_name = heur.idxmax(); best = heur.max()
hs = rd('cont_headroom_summary.csv').iloc[0]; vs = rd('cont_verify_summary.csv').iloc[0]
fc = rd('forecast_metrics.csv'); fo = rd('table7b_original_forecast.csv')
fnp = rd('forecast_metrics_nopos.csv'); cp = rd('cont_policies.csv')
loads = rd('cont_loads.csv'); gen = rd('table5_generalization.csv')
sc = rd('table_scalability.csv'); gpu = rd('gpu_benchmark.csv'); abl = rd('table4_ablation.csv')
rew = rd('table_reward_ablation.csv')
sd = rd('table_seeds_stats.csv').set_index('algorithm')
tn = rd('table_tuned_stats.csv').set_index('algorithm')
tg = rd('table_tuning.csv')
mp = rd('forecast_mape.csv').set_index(['split', 'model'])

def r2(df, split, model, col='r2', extra=None):
    d = df[(df.split == split) & (df.model == model)]
    if extra is not None: d = d[d.protocol == extra]
    return float(d[col].iloc[0])
pct = lambda a, b: 100*(a-b)/b
M = {
 'Oracle': f'{orc:.4f}', 'BestHeur': f'{best:.4f}', 'BestHeurName': best_name.replace('+', ' + '),
 'DiscGap': f'{pct(orc,best):.2f}', 'RR': f'{bre.loc["RoundRobin","reward"]:.4f}',
 'DQN': f'{dre.loc["DQN","reward"]:.4f}', 'DQNstd': f'{dre.loc["DQN","reward_std"]:.4f}',
 'PPO': f'{dre.loc["PPO","reward"]:.4f}', 'PPOstd': f'{dre.loc["PPO","reward_std"]:.4f}',
 'DQNvsRR': f'{pct(dre.loc["DQN","reward"], bre.loc["RoundRobin","reward"]):.0f}',
 'DQNvsBest': f'{pct(best, dre.loc["DQN","reward"]):.1f}',
 'DQNgapOracle': f'{pct(orc, dre.loc["DQN","reward"]):.1f}',
 'HeadMean': f'{hs.hidden_headroom_pct_mean:.3f}', 'HeadMed': f'{hs.hidden_headroom_pct_median:.3f}',
 'Slots': f'{int(hs.slots):,}', 'HeadStrict': f'{hs.slots_where_continuous_strictly_better_pct:.0f}',
 'VerEvals': f'{int(vs.total_objective_evals):,}', 'VerSlots': f'{int(vs.slots)}',
 'VerImp': f'{int(vs.slots_improved)}', 'VerImpPct': f'{100*vs.slots_improved/vs.slots:.0f}',
 'VerGain': f'{vs.gain_pct_mean:.3f}', 'VerMax': f'{vs.gain_pct_max:.2f}',
 'ContBest': f'{cp.reward.iloc[0]:.4f}', 'ContMaxCI': f'{cp.set_index("method").loc["MaxC/I (exact throughput opt)","reward"]:.4f}',
 'ContPPO': f'{cp[cp.method.str.startswith("PPO")].reward.iloc[0]:.4f}',
 'RsqVal': f'{r2(fc,"val","transformer"):.3f}', 'RsqTest': f'{r2(fc,"test","transformer"):.3f}',
 'RsqValP': f'{r2(fc,"val","persistence"):.3f}', 'RsqTestP': f'{r2(fc,"test","persistence"):.3f}',
 'RsqValOrig': f'{r2(fo,"val","transformer",extra="original_chronological"):.3f}',
 'RsqTestOrig': f'{r2(fo,"test","transformer",extra="original_chronological"):.3f}',
 'MaeGain': f'{100*(1-r2(fc,"test","transformer","mae")/r2(fc,"test","persistence","mae")):.0f}',
 'GPUcpu': f'{gpu.train_seconds.iloc[0]:.1f}', 'GPUgpu': f'{gpu.train_seconds.iloc[1]:.1f}',
 'GPUname': gpu.gpu_name.iloc[1],
 'LoadGapLo': f'{loads.hidden_headroom_pct.iloc[0]:.2f}', 'LoadGapHi': f'{loads.hidden_headroom_pct.max():.2f}',
 'SeedN': f'{int(sd.n_seeds.iloc[0])}',
 'SDQN': f'{sd.loc["DQN","mean"]:.4f}', 'SDQNstd': f'{sd.loc["DQN","std"]:.4f}',
 'SDQNlo': f'{sd.loc["DQN","ci95_lo"]:.3f}', 'SDQNhi': f'{sd.loc["DQN","ci95_hi"]:.3f}',
 'SDQNmax': f'{sd.loc["DQN","max"]:.4f}', 'SDQNabove': f'{int(sd.loc["DQN","seeds_above_heuristic"])}',
 'SDQNp': f'{sd.loc["DQN","wilcoxon_p_below_heuristic"]:.4f}', 'SDQNgap': f'{sd.loc["DQN","gap_to_oracle_pct"]:.1f}',
 'SPPO': f'{sd.loc["PPO","mean"]:.4f}', 'SPPOstd': f'{sd.loc["PPO","std"]:.4f}',
 'SPPOlo': f'{sd.loc["PPO","ci95_lo"]:.3f}', 'SPPOhi': f'{sd.loc["PPO","ci95_hi"]:.3f}',
 'SPPOabove': f'{int(sd.loc["PPO","seeds_above_heuristic"])}',
 'SPPOp': f'{sd.loc["PPO","wilcoxon_p_below_heuristic"]:.4f}', 'SPPOgap': f'{sd.loc["PPO","gap_to_oracle_pct"]:.1f}',
 'WapeT': f'{mp.loc[("test","transformer"),"wape_pct"]:.1f}', 'WapeP': f'{mp.loc[("test","persistence"),"wape_pct"]:.1f}',
 'MapeTen': f'{mp.loc[("test","transformer"),"mape_pct_floor10"]:.1f}', 'MapePen': f'{mp.loc[("test","persistence"),"mape_pct_floor10"]:.1f}',
 'MapeTone': f'{mp.loc[("test","transformer"),"mape_pct_floor1"]:.1f}', 'MapePone': f'{mp.loc[("test","persistence"),"mape_pct_floor1"]:.1f}',
 'SmapeT': f'{mp.loc[("test","transformer"),"smape_pct"]:.1f}', 'SmapeP': f'{mp.loc[("test","persistence"),"smape_pct"]:.1f}',
 'KeptTen': f'{mp.loc[("test","transformer"),"rows_kept_floor10_pct"]:.0f}',
 'NgridD': f'{int((tg.algorithm=="DQN").sum())}', 'NgridP': f'{int((tg.algorithm=="PPO").sum())}',
 'TDQN': f'{tn.loc["DQN","tuned_mean"]:.4f}', 'TDQNlo': f'{tn.loc["DQN","tuned_ci_lo"]:.3f}', 'TDQNhi': f'{tn.loc["DQN","tuned_ci_hi"]:.3f}',
 'TDQNd': f'{tn.loc["DQN","tuned_minus_default"]:+.4f}', 'TDQNpd': f'{tn.loc["DQN","p_tuned_better_than_default"]:.3f}',
 'TDQNp': f'{tn.loc["DQN","p_below_heuristic"]:.4f}', 'TDQNgap': f'{tn.loc["DQN","gap_to_oracle_pct"]:.1f}',
 'TPPO': f'{tn.loc["PPO","tuned_mean"]:.4f}', 'TPPOlo': f'{tn.loc["PPO","tuned_ci_lo"]:.3f}', 'TPPOhi': f'{tn.loc["PPO","tuned_ci_hi"]:.3f}',
 'TPPOd': f'{tn.loc["PPO","tuned_minus_default"]:+.4f}', 'TPPOpd': f'{tn.loc["PPO","p_tuned_better_than_default"]:.4f}',
 'TPPOp': f'{tn.loc["PPO","p_below_heuristic"]:.4f}', 'TPPOgap': f'{tn.loc["PPO","gap_to_oracle_pct"]:.1f}',
 'TDQNabove': f'{int(tn.loc["DQN","seeds_above_heuristic"])}', 'TPPOabove': f'{int(tn.loc["PPO","seeds_above_heuristic"])}',
 'PeakLoad': f'{loads.loc[loads.learnable_gap_pct.idxmax(),"load_factor"]:g}', 'LearnMax': f'{loads.learnable_gap_pct.max():.2f}',
 'RewVone': f'{rew.reward.iloc[0]:.4f}', 'RewVtwo': f'{rew.reward.iloc[1]:.4f}',
 'BlindGap': f'{pct(orc, base[(base.observable=="blind")&(base.method=="DemandProp+SmallestFirst")].reward.iloc[0]):.2f}',
 'DecPerSec': f'{sc.decisions_per_s.iloc[0]:.0f}', 'DecPerSecMin': f'{sc.decisions_per_s.iloc[-1]:.0f}',
}
(HERE/'macros.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M.items()))

def esc(s): return str(s).replace('_', '\\_').replace('&', '\\&').replace('%', '\\%').replace('+', '$+$')
def table(name, cap, label, head, rows, fmt='l' + 'r'*9):
    cols = fmt if len(fmt) == len(head) else 'l' + 'r'*(len(head)-1)
    s = ['\\begin{table}[t]\\centering\\caption{'+cap+'}\\label{'+label+'}\\small',
         '\\resizebox{\\columnwidth}{!}{\\begin{tabular}{'+cols+'}\\toprule', ' & '.join(head)+' \\\\ \\midrule']
    s += [' & '.join(r)+' \\\\' for r in rows] + ['\\bottomrule\\end{tabular}}\\end{table}']
    (T/f'{name}.tex').write_text('\n'.join(s)+'\n')

# T1: policies vs oracle
order = ['Oracle(upper bound)', 'DemandProp+SmallestFirst', 'DemandProp+MaxCI', 'DQN', 'DemandProportional',
         'PPO', 'StaticOpt(grid)', 'DemandProp+Coverage', 'RoundRobin', 'Random']
allr = pd.concat([bre, dre[['reward', 'reward_std', 'throughput_mbps', 'latency_ms', 'sla_violation_rate', 'fairness']]]).loc[lambda d: ~d.index.duplicated()]
allr = pd.concat([bre.drop(['DQN', 'PPO'], errors='ignore'), dre]).sort_values('reward', ascending=False)
rows = [[esc(i), f'{r.reward:.4f}', f'{r.reward_std:.3f}', f'{100*(r.reward-orc)/orc:+.1f}',
         f'{r.throughput_mbps/1e3:.1f}', f'{r.latency_ms:.1f}', f'{r.sla_violation_rate:.3f}'] for i, r in allr.iterrows()]
table('tab_policies', 'Policies on the capacity-constrained simulator (reactive observation, 5 evaluation seeds; DQN/PPO also averaged over 3 training seeds). Reward in [0,1]; $\\Delta$ is relative to the per-step oracle.',
      'tab:policies', ['Policy', 'Reward', '$\\sigma$', '$\\Delta$\\%', 'Thr. (Gb/s)', 'Lat. (ms)', 'SLA viol.'], rows)
# T2: forecast
rows = []
for lab, df, ex in [('Chronological 70/15/15', fo, 'original_chronological')]:
    for sp in ('val', 'test'):
        rows.append([lab, sp, f'{r2(df,sp,"transformer",extra=ex):.3f}', f'{r2(df,sp,"persistence",extra=ex):.3f}'])
for sp in ('val', 'test'):
    rows.append(['Rotating blocked split', sp, f'{r2(fc,sp,"transformer"):.3f}', f'{r2(fc,sp,"persistence"):.3f}'])
table('tab_forecast', 'Demand forecaster $R^2$ under two splitting protocols (one-step-ahead).', 'tab:forecast',
      ['Protocol', 'Split', 'Transformer', 'Persistence'], rows, 'llrr')
# T3: headroom / continuous
rows = [['Discrete oracle vs unrestricted bound', f'{hs.slots:.0f} slots', f'{hs.hidden_headroom_pct_mean:.3f}\\% mean, {hs.hidden_headroom_pct_median:.3f}\\% median'],
        ['Adversarial search (Powell + Nelder--Mead)', f'{vs.slots:.0f} slots, {vs.total_objective_evals:,.0f} evals',
         f'better on {vs.slots_improved:.0f} slots; mean {vs.gain_pct_mean:.3f}\\%, max {vs.gain_pct_max:.2f}\\%']]
for _, r in cp.iterrows():
    rows.append([esc(r.method), 'continuous action space', f'reward {r.reward:.4f}'])
table('tab_cont', 'Does the 112-action restriction hide improvement? Unrestricted per-user allocation $b\\in\\mathbb{R}_+^K$.', 'tab:cont',
      ['Measurement', 'Scope', 'Result'], rows, 'lll')
# T4: load sweep
rows = [[f'{r.load_factor:g}$\\times$', f'{r.offered_load_mean:.2f}', f'{r.discrete_oracle:.4f}', f'{r.continuous_bound:.4f}',
         f'{r["MaxC/I"]:.4f}', f'{r.hidden_headroom_pct:.3f}', f'{r.learnable_gap_pct:.3f}'] for _, r in loads.iterrows()]
table('tab_loads', 'Achievability gap versus offered load (160 paired slots per load). Learnable gap = mean per-slot shortfall of exact-throughput MaxC/I against the best-found bound.',
      'tab:loads', ['Load', 'Offered/C', 'Disc. oracle', 'Cont. bound', 'MaxC/I', 'Hidden \\%', 'Gap \\%'], rows)
# T5: ablation (compact)
rows = [[esc(r.configuration), f'{r.reward:.4f}', f'{r.throughput_mbps/1e3:.1f}', f'{r.latency_ms:.1f}', f'{r.sla_violation_rate:.3f}'] for _, r in abl.iterrows()]
table('tab_abl', 'Component ablation of the heuristic scheduler.', 'tab:abl', ['Configuration', 'Reward', 'Thr. (Gb/s)', 'Lat. (ms)', 'SLA viol.'], rows, 'lrrrr')
# T6: generalisation
rows = [[esc(r.condition), f'{r.baseline_reward:.3f}', f'{r.proposed_reward:.3f}', f'{r.oracle_reward:.3f}', f'{r.change_pct:+.1f}', f'{r.gap_to_oracle_pct:.2f}'] for _, r in gen.iterrows()]
table('tab_gen', 'Heuristic (DemandProp+MaxC/I) versus round-robin and oracle under shifted conditions.', 'tab:gen',
      ['Condition', 'RR', 'Heur.', 'Oracle', 'vs RR \\%', 'Gap \\%'], rows, 'lrrrrr')

# T7: seeds
rows = [[a, f'{int(sd.loc[a,"n_seeds"])}', f'{sd.loc[a,"mean"]:.4f}', f'{sd.loc[a,"std"]:.4f}',
         f'[{sd.loc[a,"ci95_lo"]:.3f}, {sd.loc[a,"ci95_hi"]:.3f}]', f'{sd.loc[a,"min"]:.3f}--{sd.loc[a,"max"]:.3f}',
         f'{int(sd.loc[a,"seeds_above_heuristic"])}/{int(sd.loc[a,"n_seeds"])}', f'{sd.loc[a,"wilcoxon_p_below_heuristic"]:.4f}',
         f'{sd.loc[a,"gap_to_oracle_pct"]:.1f}'] for a in ('DQN', 'PPO')]
table('tab_seeds', 'Learned policies over independent training seeds (reactive setting, 5 evaluation seeds each). CI: 95\\% bootstrap interval of the mean. $p$: one-sided Wilcoxon signed-rank test that seed rewards are below the best heuristic.',
      'tab:seeds', ['Alg.', 'Seeds', 'Mean', 'Std', '95\\% CI', 'Range', 'Above heur.', '$p$', 'Gap\\%'], rows, 'lrrrlrrrr')

# T8: percentage errors
rows = []
for sp in ('val', 'test'):
    for md in ('transformer', 'persistence'):
        r = mp.loc[(sp, md)]
        rows.append([sp, md.capitalize(), f'{r.wape_pct:.1f}', f'{r.smape_pct:.1f}', f'{r.median_ape_pct:.1f}',
                     f'{r.mape_pct_floor10:.1f}', f'{r.mape_pct_floor100:.1f}', f'{r.mape_pct_floor1:.1f}'])
table('tab_mape', 'Percentage errors of the demand forecaster (\\%). WAPE $=\\sum|e|/\\sum|y|$; sMAPE and median APE use all rows; MAPE is computed only where true demand $\\ge$ the stated floor (Mbps; $\\ge10$ keeps about 92\\% of rows).',
      'tab:mape', ['Split', 'Model', 'WAPE', 'sMAPE', 'Med. APE', 'MAPE$_{\\ge10}$', 'MAPE$_{\\ge100}$', 'MAPE$_{\\ge1}$'], rows, 'llrrrrrr')

# T9: tuned vs default
rows = []
for a in ('DQN', 'PPO'):
    c = ', '.join(f'{k[4:]}={v:g}'.replace('_', '\\_') for k, v in tn.loc[a].items() if k.startswith('cfg_') and v == v)
    rows.append([a, c, f'{tn.loc[a,"default_mean"]:.4f}', f'{tn.loc[a,"tuned_mean"]:.4f}',
                 f'[{tn.loc[a,"tuned_ci_lo"]:.3f}, {tn.loc[a,"tuned_ci_hi"]:.3f}]', f'{tn.loc[a,"p_tuned_better_than_default"]:.4f}',
                 f'{int(tn.loc[a,"seeds_above_heuristic"])}/{int(tn.loc[a,"n_seeds"])}', f'{tn.loc[a,"p_below_heuristic"]:.4f}', f'{tn.loc[a,"gap_to_oracle_pct"]:.1f}'])
table('tab_tuned', 'Effect of hyperparameter tuning (12 final seeds, reactive setting). Configurations were selected on separate tuning seeds and evaluation seeds. $p_1$: one-sided Wilcoxon, tuned better than default (paired by seed); $p_2$: tuned below the best heuristic.',
      'tab:tuned', ['Alg.', 'Selected config', 'Default', 'Tuned', '95\\% CI', '$p_1$', 'Above heur.', '$p_2$', 'Gap\\%'], rows, 'llrrlrrrr')

# T10: summary of key results
bq = float(bre.loc['RoundRobin','reward']); rows = []
def srow(lab, v): return [lab, f'{v:.4f}', f'{100*v/orc:.1f}', f'{100*(v-best)/best:+.1f}']
items = [('Oracle (upper bound)', orc), (f'Best heuristic ({best_name.replace("+", "$+$")})', best),
         ('DQN, default (12 seeds)', sd.loc['DQN','mean']), ('DQN, tuned (12 seeds)', tn.loc['DQN','tuned_mean']),
         ('PPO, default (12 seeds)', sd.loc['PPO','mean']), ('PPO, tuned (12 seeds)', tn.loc['PPO','tuned_mean']), ('Round-robin', bq)]
table('tab_summary', 'Summary of the main result: mean reward, share of the per-step oracle, and difference from the best heuristic (reactive setting).',
      'tab:summary', ['Policy', 'Reward', '\\% of oracle', '$\\Delta$ vs heur. (\\%)'], [srow(a, b) for a, b in items], 'lrrr')

# ---------- figures
fig, ax = plt.subplots(figsize=(3.4, 2.7))
names = allr.index.tolist() + ['Oracle(upper bound)']
vals = allr.reward.tolist() + [orc]; errs = allr.reward_std.tolist() + [0]
o = np.argsort(vals); cols = []
for i in o:
    n = names[i]; cols.append(GREEN if 'Oracle' in n else ORANGE if n in ('DQN', 'PPO') else BLUE if 'Demand' in n or 'Static' in n else GREY)
ax.barh([names[i].replace('DemandProp+', 'DP+').replace('DemandProportional', 'DemandProp.') for i in o], [vals[i] for i in o], xerr=[errs[i] for i in o], color=cols, error_kw={'lw': .6})
ax.axvline(orc, color=GREEN, lw=.8, ls='--'); ax.set_xlabel('Reward (higher is better)'); ax.tick_params(axis='y', labelsize=6.5)
fig.savefig(F/'fig_policies.pdf'); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.4, 2.2))
ax.plot(loads.load_factor, loads.hidden_headroom_pct, 'o-', color='black', label='Hidden by 112-action space')
ax.plot(loads.load_factor, loads.learnable_gap_pct, 's--', color='dimgray', label='MaxC/I shortfall vs bound')
ax.set_xlabel('Offered-load factor'); ax.set_ylabel('Mean gap (%)'); ax.legend(frameon=False, fontsize=6.5)
fig.savefig(F/'fig_loads.pdf'); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.4, 2.2))
x = np.arange(2); w = .2
for k, (lab, df, ex, c) in enumerate([('Transformer, chronological', fo, 'original_chronological', RED), ('Persistence, chronological', fo, 'original_chronological', GREY)]):
    m = 'transformer' if k == 0 else 'persistence'
    ax.bar(x+(k-1.5)*w, [r2(df, s, m, extra=ex) for s in ('val', 'test')], w, color=c, label=lab)
for k, (m, c, lab) in enumerate([('transformer', BLUE, 'Transformer, blocked'), ('persistence', '#bbbbbb', 'Persistence, blocked')]):
    ax.bar(x+(k-.5)*w+w, [r2(fc, s, m) for s in ('val', 'test')], w, color=c, label=lab)
ax.axhline(0, color='k', lw=.5); ax.set_xticks(x); ax.set_xticklabels(['validation', 'test']); ax.set_ylabel('$R^2$'); ax.legend(frameon=False, fontsize=6, ncol=2, loc='lower center')
fig.savefig(F/'fig_forecast.pdf'); plt.close(fig)

hp = rd('cont_headroom_per_slot.csv')
fig, ax = plt.subplots(figsize=(3.4, 2.2))
ax.hist(np.clip(hp.hidden_headroom_pct, 1e-8, None), bins=np.logspace(-8, 1, 40), color=BLUE)
ax.set_xscale('log'); ax.set_xlabel('Per-slot headroom of unrestricted bound (%)'); ax.set_ylabel('Slots')
fig.savefig(F/'fig_headroom.pdf'); plt.close(fig)

dc = rd('drl_curves.csv'); dc = dc[dc.observable == 'reactive']
fig, ax = plt.subplots(figsize=(3.4, 2.2))
for alg, c in (('DQN', ORANGE), ('PPO', RED)):
    d = dc[dc.algorithm == alg]; xk = 'episode' if alg == 'DQN' else 'iteration'
    if d[xk].notna().any():
        g = d.groupby(xk).reward.mean().rolling(10, min_periods=1).mean(); ax.plot(g.index, g.values, color=c, label=alg)
ax.set_xlabel('Training episode / iteration'); ax.set_ylabel('Reward'); ax.legend(frameon=False, fontsize=6.5)
fig.savefig(F/'fig_convergence.pdf'); plt.close(fig)
print('assets built;', len(M), 'macros')
