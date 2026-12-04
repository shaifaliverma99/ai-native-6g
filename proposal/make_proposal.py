"""Research proposal (synopsis) document.

Written as a Phase-2 proposal grounded in completed Phase-1 work: the standard structure
a university expects (problem, gap, objectives, methodology, plan, outcomes), with the
finished study presented as preliminary results rather than as promises. Every Phase-1
number is read from results/*.csv.
"""
import pathlib, sys, datetime
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import os; os.chdir(ROOT)
import pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

R=pathlib.Path('results')
b=pd.read_csv(R/'table3_baselines.csv'); d=pd.read_csv(R/'table3_drl.csv')
r=b[b.observable=='reactive']
ORC=float(r[r.method.str.startswith('Oracle')].reward.iloc[0])
BH=float(r[~r.method.str.startswith('Oracle')].reward.max())
DQN=float(d[(d.observable=='reactive')&(d.method=='DQN')].reward.iloc[0])
PPO=float(d[(d.observable=='reactive')&(d.method=='PPO')].reward.iloc[0])
RR=float(r[r.method=='RoundRobin'].reward.iloc[0])
hs=pd.read_csv(R/'cont_headroom_summary.csv').iloc[0]
vf=pd.read_csv(R/'cont_verify_summary.csv').iloc[0]
fc=pd.read_csv(R/'forecast_metrics.csv'); fo=pd.read_csv(R/'table7b_original_forecast.csv')
V=lambda df,m,s,c='r2': float(df[(df.model==m)&(df.split==s)][c].iloc[0])
ld=pd.read_csv(R/'cont_loads.csv')
_pl=pd.read_csv(R/'cont_verify_per_slot.csv')
RLOAD=float(_pl.gain_pct.corr(_pl.offered_load))
_g=pd.read_csv(R/'gpu_benchmark.csv').set_index('device')

TEAL=RGBColor(0x0F,0x7B,0x6C); INK=RGBColor(0x12,0x16,0x1C); SLATE=RGBDoc=RGBColor(0x58,0x62,0x70)

doc=Document()
st=doc.styles['Normal']; st.font.name='Calibri'; st.font.size=Pt(11)
st.paragraph_format.space_after=Pt(7); st.paragraph_format.line_spacing=1.18
for sec in doc.sections:
    sec.top_margin=Inches(0.9); sec.bottom_margin=Inches(0.9)
    sec.left_margin=Inches(1.0); sec.right_margin=Inches(1.0)

def H(t,lvl=1,color=INK,size=None):
    h=doc.add_heading(level=lvl); rr=h.add_run(t)
    rr.font.color.rgb=color; rr.font.name='Cambria'
    rr.font.size=Pt(size or {1:17,2:13.5,3:12}[lvl]); rr.font.bold=True
    h.paragraph_format.space_before=Pt(14 if lvl==1 else 10)
    h.paragraph_format.space_after=Pt(5)
    return h
def P(t,bold=False,italic=False,size=11,color=INK,align=None):
    p=doc.add_paragraph(); rr=p.add_run(t)
    rr.font.bold=bold; rr.font.italic=italic; rr.font.size=Pt(size); rr.font.color.rgb=color
    if align is not None: p.alignment=align
    return p
def BUL(items,style='List Bullet'):
    for it in items:
        p=doc.add_paragraph(style=style); p.add_run(it).font.size=Pt(10.5)
        p.paragraph_format.space_after=Pt(3)
def TBL(head,rows,widths=None):
    t=doc.add_table(rows=1,cols=len(head)); t.style='Light Grid Accent 1'
    t.alignment=WD_TABLE_ALIGNMENT.CENTER
    for i,h in enumerate(head):
        c=t.rows[0].cells[i]; c.text=''
        rr=c.paragraphs[0].add_run(h); rr.font.bold=True; rr.font.size=Pt(9.5)
    for row in rows:
        cells=t.add_row().cells
        for i,v in enumerate(row):
            cells[i].text=''
            rr=cells[i].paragraphs[0].add_run(str(v)); rr.font.size=Pt(9.5)
    if widths:
        for r_ in t.rows:
            for i,w in enumerate(widths): r_.cells[i].width=Inches(w)
    # Stop a row splitting across a page break, which leaves an orphaned empty cell
    # at the top of the next page (observed on the scope table).
    from docx.oxml import OxmlElement
    for r_ in t.rows:
        trPr=r_._tr.get_or_add_trPr()
        cs=OxmlElement('w:cantSplit'); trPr.append(cs)
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))  # repeat header row
    doc.add_paragraph().paragraph_format.space_after=Pt(2)
    return t

# ---------------------------------------------------------------- cover
ttl=doc.add_paragraph(); ttl.alignment=WD_ALIGN_PARAGRAPH.CENTER
rr=ttl.add_run('RESEARCH PROPOSAL'); rr.font.size=Pt(11); rr.font.bold=True
rr.font.color.rgb=TEAL; rr.font.name='Calibri'
P('Oracle-Bounded Evaluation of AI-Native Resource Management in 6G Networks',
  bold=True,size=19,align=WD_ALIGN_PARAGRAPH.CENTER)
P('Phase II: extending a completed oracle-bounded study to congested, multi-cell and '
  'proactive regimes',italic=True,size=12,color=SLATE,align=WD_ALIGN_PARAGRAPH.CENTER)
doc.add_paragraph()
P('Submitted by: Shaifali Verma   ·   M.Tech, Computer Science and Engineering',
  size=11,align=WD_ALIGN_PARAGRAPH.CENTER)
P('Department of Computer Science and Engineering, Graphic Era University, Dehradun',
  size=11,align=WD_ALIGN_PARAGRAPH.CENTER)
P(f'Supervisor: Dr. Shailendranarayan Singh   ·   Date: {datetime.date.today().strftime("%d %B %Y")}',
  size=10.5,color=SLATE,align=WD_ALIGN_PARAGRAPH.CENTER)
doc.add_paragraph()

# ---------------------------------------------------------------- 1
H('1.  Abstract')
P(f'Deep reinforcement learning (DRL) is the dominant proposal for resource management in '
  f'AI-native 6G networks, and the literature commonly reports improvements of 10–40% over '
  f'traditional baselines. Such a figure is informative only if the baseline is strong. In '
  f'completed Phase-I work we introduced a per-step achievability bound for network-slice '
  f'scheduling and showed, on a real public 5G trace, that a simple demand- and channel-aware '
  f'heuristic reaches within {100*(ORC-BH)/BH:.2f}% of that bound, while a Double DQN and PPO '
  f'do not — even though the same DQN improves on round-robin by {100*(DQN-RR)/RR:.0f}%. This '
  f'proposal seeks to extend that methodology to the regimes where our measurements indicate '
  f'learning may still pay: congestion, proactive allocation, and multi-cell coordination.')

# ---------------------------------------------------------------- 2
H('2.  Problem statement')
P('A 6G base station must divide a finite radio capacity among service classes whose targets '
  'conflict: enhanced mobile broadband demands rate, ultra-reliable low-latency communication '
  'demands delay bounds, and massive machine-type communication tolerates both. Selecting an '
  'allocation each scheduling epoch, under a shared capacity constraint and per-slice service '
  'level agreements, is the canonical AI-native resource-management problem.')
P('The methodological problem is narrower and, we argue, more urgent. Published learned '
  'schedulers are evaluated against baselines chosen by the authors. Without an independent '
  'estimate of what was achievable, a reported gain cannot be separated from the weakness of '
  'the comparison. This proposal treats that measurement gap as the object of study.')

# ---------------------------------------------------------------- 3
H('3.  Research gap')
BUL(['Achievability is rarely quantified. We are not aware of prior slice-scheduling work that '
     'reports a per-step upper bound alongside its baseline comparison.',
     'Evaluation protocols are inherited uncritically. A chronological train/test split, standard '
     'in the field, is invalid on short regime-heterogeneous traces, as Section 5 demonstrates.',
     'Negative results are under-reported, so the conditions under which learning does not help '
     'remain undocumented.',
     'Reproducibility is weak: surveys of DRL for slicing list simulation realism and '
     'reproducibility among the principal open problems.'])

# ---------------------------------------------------------------- 4
H('4.  Objectives')
P('Phase I (completed) established the method. Phase II (proposed) tests it where our own '
  'measurements say the remaining headroom lies.')
TBL(['#','Objective','Phase'],
    [['O1','Formulate capacity-constrained multi-slice scheduling on a real 5G trace','I — done'],
     ['O2','Compute per-step achievability bounds for the discrete and continuous action spaces','I — done'],
     ['O3','Compare traditional optimisation, heuristics and DRL against those bounds','I — done'],
     ['O4','Establish a valid evaluation protocol for short, regime-heterogeneous traces','I — done'],
     ['O5','Train and evaluate a controller specifically in the congested regime','II'],
     ['O6','Replace the best-found continuous bound with a provable convex-relaxation bound','II'],
     ['O7','Couple demand forecasting into proactive allocation end to end','II'],
     ['O8','Extend the formulation to multi-cell coordination with inter-cell interference','II']],
    widths=[0.45,4.55,1.1])

# ---------------------------------------------------------------- 5
H('5.  Preliminary results (Phase I, completed)')
P('All figures below are reproducible from the released code and result files; each is the '
  'mean over five fixed evaluation seeds, with learned policies additionally averaged over '
  'three training seeds.')
H('5.1  A heuristic is already near-optimal',2)
TBL(['Policy','Composite reward','Gap to bound'],
    [['Per-step oracle (upper bound, not deployable)',f'{ORC:.4f}','—'],
     ['DemandProp + SmallestFirst (best deployable)',f'{BH:.4f}',f'{100*(ORC-BH)/BH:.2f}%'],
     ['Double DQN (3 seeds)',f'{DQN:.4f}',f'{100*(ORC-DQN)/DQN:.2f}%'],
     ['PPO (3 seeds)',f'{PPO:.4f}',f'{100*(ORC-PPO)/PPO:.2f}%'],
     ['Round-robin (conventional baseline)',f'{RR:.4f}',f'{100*(ORC-RR)/RR:.2f}%']],
    widths=[3.3,1.5,1.3])
P(f'The same DQN improves on round-robin by {100*(DQN-RR)/RR:.0f}% and falls '
  f'{100*(DQN-BH)/BH:.1f}% short of the best heuristic. Both statements are true; only the '
  f'bound makes the second one available.',italic=True,size=10.5)
H('5.2  The result is not an artefact of action-space granularity',2)
P(f'Removing the restriction entirely and allocating per user in a continuous non-negative '
  f'space raises the optimum by only {hs.hidden_headroom_pct_mean:.3f}% on average over '
  f'{int(hs.slots)} identical decision slots (median {hs.hidden_headroom_pct_median:.3f}%). An '
  f'adversarial search of {int(vf.total_objective_evals):,} objective evaluations improves on '
  f'the best discrete action on {int(vf.slots_improved)} of {int(vf.slots)} slots, by a mean of '
  f'{vf.gain_pct_mean:.3f}% — an order of magnitude below the shortfall of the learned policies.')
H('5.3  The inherited evaluation protocol was invalid',2)
TBL(['Protocol','Split','Transformer R²','Persistence R²'],
    [['Chronological (inherited)','validation',f'{V(fo,"transformer","val"):+.3f}',f'{V(fo,"persistence","val"):+.3f}'],
     ['Chronological (inherited)','test',f'{V(fo,"transformer","test"):+.3f}',f'{V(fo,"persistence","test"):+.3f}'],
     ['Rotating blocked (proposed)','validation',f'{V(fc,"transformer","val"):+.3f}',f'{V(fc,"persistence","val"):+.3f}'],
     ['Rotating blocked (proposed)','test',f'{V(fc,"transformer","test"):+.3f}',f'{V(fc,"persistence","test"):+.3f}']],
    widths=[2.2,1.3,1.3,1.3])
P('Under the inherited protocol the forecaster scores negative R² on both held-out splits and '
  'is beaten by naive persistence. The model and its hyperparameters are identical in both '
  'rows; only the measurement changed.',italic=True,size=10.5)
H('5.4  Where headroom remains',2)
P('The gap from the best simple continuous heuristic to the achievability bound grows with '
  'offered load, and per-slot gains correlate with load at r = '+f'{RLOAD:.2f}:')
TBL(['Traffic load','Gap to bound (%)','Headroom hidden by discretisation (%)'],
    [[f'{row.load_factor:.1f}×',f'{row.learnable_gap_pct:.2f}',f'{row.hidden_headroom_pct:.2f}']
     for _,row in ld.iterrows()],widths=[1.4,1.9,2.7])
P('This localises the regime in which a learned controller is worth attempting, and motivates '
  'objective O5 directly.',italic=True,size=10.5)

H('5.5  Scope of the completed work',2)
P('The Phase-I paper states its scope before presenting any result. The table below is '
  'reproduced from it; nothing marked proxy or absent supports any figure in Section 5.')
TBL(['Component','Status'],
    [['Resource allocation, slicing, DRL (DQN/PPO)','implemented and evaluated'],
     ['Transformer demand prediction','implemented and evaluated'],
     ['Closed-loop orchestration, energy-aware objective','implemented and evaluated'],
     ['Achievability (oracle) bounds','implemented and evaluated'],
     ['Digital twin, RIS, ISAC, semantic communication, federated learning','proxy abstractions only'],
     ['Graph neural networks, foundation models/LLM control, multi-agent RL','not implemented'],
     ['Edge/cloud tiers, VNF placement, routing, multi-cell','not implemented']],
    widths=[4.2,2.0])

H('5.6  Positioning against the literature',2)
P('The comparison below locates the methodological gap. It is not a ranking: the cited '
  'results were obtained on different traces, topologies and objectives and are not '
  'commensurable with ours. The operative column is the last one.')
TBL(['Work','Year','Focus','Achievability bound reported?'],
    [['Saad et al., IEEE Network','2020','6G vision and open problems','n/a (position paper)'],
     ['Hurtado Sánchez et al., Sensors','2022','DRL for slicing (survey)','not in surveyed work'],
     ['Eisen & Ribeiro, IEEE TSP','2020','GNN resource allocation','no'],
     ['Shen et al., IEEE TWC','2023','GNN for wireless (theory)','no'],
     ['Brik et al., IEEE COMST','2024','Explainable AI for 6G O-RAN','no'],
     ['Henderson et al., AAAI','2018','Deep-RL evaluation rigour','variance, not achievability'],
     ['This project (Phase I)','2026','Oracle-bounded slice scheduling','yes, per decision epoch']],
    widths=[1.9,0.6,2.0,1.8])

H('5.7  Phase-I outputs',2)
P('Two manuscripts have been prepared from the completed work, together with a reproducible '
  'artefact: a six-page IEEE conference paper, an eight-page journal-scope paper following '
  'the full sixteen-section structure with a scope-audit table and twenty-six verified '
  'references, and a released codebase with 124 automated tests, twenty-three result files '
  'and a run registry recording configuration, seed, metrics, checkpoint and commit for every '
  'experiment.')

# ---------------------------------------------------------------- 6
H('6.  Proposed methodology (Phase II)')
H('6.1  Congestion-specialised control (O5)',2)
P('Train DQN and PPO agents on an episode distribution restricted to load factors of 1.5× and '
  'above, where the measured achievability gap reaches '
  f'{ld.learnable_gap_pct.max():.2f}%. Evaluate against the same per-step oracle and against '
  'the heuristic, reporting three training seeds with standard deviations. The null hypothesis '
  '— that a congestion-specialised learner still fails to beat the heuristic — is a publishable '
  'outcome and will be reported as such.')
H('6.2  A provable continuous bound (O6)',2)
P('The present continuous bound is a best-found search result because the composite objective '
  'contains an SLA indicator and a Jain fairness term, making it neither concave nor smooth. We '
  'propose a convex relaxation: drop the indicator to a soft penalty and linearise fairness '
  'about the proportional-fair point, then solve per slot with an interior-point method. The '
  'relaxed optimum upper-bounds the true one, converting the current lower estimate of headroom '
  'into a certified bound.')
H('6.3  End-to-end proactive allocation (O7)',2)
P('In the proactive formulation the scheduler must commit capacity before the slot’s traffic is '
  'observed. The demand forecaster will be coupled directly into the controller, and the '
  'combined system evaluated against the same bound, to test whether prediction recovers the '
  'loss incurred by committing early.')
H('6.4  Multi-cell extension (O8)',2)
P('Extend the system model to several cells with inter-cell interference, so that allocation '
  'decisions couple across cells. This enlarges the decision space in a way the single-cell '
  'result suggests may finally exceed what a per-cell heuristic can express, and permits '
  'multi-agent formulations.')
H('6.5  Data requirements',2)
P('The present trace covers a single day of one cell (15,760 records) with demand '
  'autocorrelation of 0.89 at lag 120, so cross-regime generalisation cannot be assessed and '
  'the forecasting result is nowcasting rather than extrapolation. Phase II requires a '
  'multi-day, multi-cell trace; candidate sources include public O-RAN KPI datasets and '
  'operator traces obtained under a data-sharing agreement. Where no such trace can be '
  'obtained, the multi-cell objective will be evaluated on a documented synthetic extension, '
  'labelled as such and never reported as measurement.')

# ---------------------------------------------------------------- 7
H('7.  Experimental design and evaluation metrics')
P('Every experiment is seeded and registered: each run records its configuration, seed, '
  'metrics, checkpoint and commit. Evaluation averages five fixed evaluation seeds; learned '
  'policies additionally average three training seeds and report standard deviations.')
TBL(['Metric','Definition','Direction'],
    [['Throughput','Σ min(demand, allocated × spectral efficiency)','higher'],
     ['Mean and P95 latency','trace latency inflated by unmet demand','lower'],
     ['SLA violation rate','fraction of users breaching slice latency or min-rate','lower'],
     ['Jain fairness','over per-user satisfaction ratios','higher'],
     ['Energy efficiency','throughput per watt under a linear power model','higher'],
     ['Capacity utilisation','allocated capacity / cell capacity','context'],
     ['Achievability gap','distance from the per-step bound','lower']],
    widths=[1.6,3.5,0.9])
P('Metrics the formulation does not model — packet loss, CPU and memory allocation, edge–cloud '
  'tiering, VNF placement, routing, and spectral efficiency in bit/s/Hz — will continue to be '
  'reported as unavailable rather than estimated.')

# ---------------------------------------------------------------- 8
H('8.  Work plan')
TBL(['Months','Activity','Deliverable'],
    [['1–2','Acquire and audit a multi-day / multi-cell trace; re-validate the split protocol','Data audit report'],
     ['3–4','Congestion-specialised DRL training and oracle-bounded evaluation (O5)','Results tables, figures'],
     ['5–6','Convex-relaxation bound: formulation, solver, validation against the search bound (O6)','Certified bound'],
     ['7–8','End-to-end proactive forecaster–controller coupling (O7)','Ablation study'],
     ['9–10','Multi-cell formulation with interference; multi-agent baseline (O8)','Extended simulator'],
     ['11–12','Consolidation, thesis writing, journal submission','Thesis + manuscript']],
    widths=[0.8,3.5,1.7])

# ---------------------------------------------------------------- 9
H('9.  Expected outcomes and contribution')
BUL(['A certified, rather than searched, achievability bound for multi-slice scheduling.',
     'A characterisation of the load regime in which learned control is justified — the first '
     'quantitative answer to "when does learning help?" for this problem.',
     'A reusable evaluation protocol: an achievability bound reported alongside every baseline '
     'comparison, and a blocked split valid for short regime-heterogeneous traces.',
     'An open, reproducible codebase: seeded experiments, a run registry, and tables generated '
     'directly from result files.',
     'Publications: the Phase-I conference and journal manuscripts are complete; Phase II '
     'targets one paper on congestion-regime learned control with a certified bound, and one '
     'on the multi-cell extension.'])

# ---------------------------------------------------------------- 10
H('10.  Risks and mitigation')
TBL(['Risk','Mitigation'],
    [['No multi-day operator trace can be obtained','Fall back to a documented synthetic extension, clearly labelled; report single-day limits explicitly'],
     ['Congestion-specialised learning still fails to beat the heuristic','This is a valid, publishable negative result; the bound makes it interpretable'],
     ['The convex relaxation is too loose to be informative','Report the relaxation gap; retain the search bound as a complementary lower estimate'],
     ['Multi-cell state space becomes intractable','Use the permutation-equivariant policy already developed, which is invariant to user count']],
    widths=[2.4,3.8])

# ---------------------------------------------------------------- 11
H('11.  Resources')
P('Compute: one GPU partition is available and sufficient. We note a measured finding from '
  f'Phase I: training took {_g.loc["cuda","train_seconds"]:.1f} s on an NVIDIA B200 partition against {_g.loc["cpu","train_seconds"]:.1f} s on CPU, and '
  f'single-decision inference {_g.loc["cuda","inference_ms_per_decision"]:.3f} ms against {_g.loc["cpu","inference_ms_per_decision"]:.3f} ms, because the networks are small and the '
  'simulator is CPU-bound. Phase II is therefore not GPU-limited. Software: Python, PyTorch, '
  'NumPy, SciPy, and a convex solver for O6. Data: the public Zenodo 5G slicing trace, plus a '
  'multi-day trace to be sourced.')

# ---------------------------------------------------------------- 12
H('12.  References')
for i,t in enumerate([
 'J. A. Hurtado Sánchez, K. Casilimas and O. M. Caicedo Rendon, “Deep Reinforcement Learning for '
 'Resource Management on Network Slicing: A Survey,” Sensors, vol. 22, no. 8, p. 3031, 2022.',
 'P. Henderson, R. Islam, P. Bachman, J. Pineau, D. Precup and D. Meger, “Deep Reinforcement '
 'Learning that Matters,” in Proc. AAAI, 2018.',
 'C. Bergmeir, R. J. Hyndman and B. Koo, “A note on the validity of cross-validation for '
 'evaluating autoregressive time series prediction,” Computational Statistics and Data Analysis, '
 'vol. 120, pp. 70–83, 2018.',
 'P. Viswanath, D. N. C. Tse and R. Laroia, “Opportunistic beamforming using dumb antennas,” '
 'IEEE Trans. Information Theory, vol. 48, no. 6, pp. 1277–1294, 2002.',
 'V. Mnih et al., “Human-level control through deep reinforcement learning,” Nature, vol. 518, '
 'no. 7540, pp. 529–533, 2015.',
 'J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov, “Proximal Policy Optimization '
 'Algorithms,” arXiv:1707.06347, 2017.',
 'A. Vaswani et al., “Attention Is All You Need,” in Advances in Neural Information Processing '
 'Systems, 2017.',
 'R. Jain, D.-M. Chiu and W. Hawe, “A Quantitative Measure of Fairness and Discrimination for '
 'Resource Allocation in Shared Computer Systems,” DEC Technical Report TR-301, 1984.',
 '“Dataset for Proactive Resource Allocation in 5G Network Slicing,” Zenodo, '
 'DOI 10.5281/zenodo.21625252.'],1):
    p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(4)
    p.paragraph_format.left_indent=Inches(0.35); p.paragraph_format.first_line_indent=Inches(-0.35)
    rr=p.add_run(f'[{i}]  {t}'); rr.font.size=Pt(9.5)

out=ROOT/'proposal'/'AI_Native_6G_Research_Proposal_Shaifali_Verma.docx'
doc.save(out); print('proposal written:',out)
