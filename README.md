# Artificial Intelligence-Native 6G Networks
### Intelligent Resource Management, Network Orchestration and Open Research Challenges

An M.Tech CSE research prototype: a capacity-constrained 6G network-slicing resource
allocator driven by a **real public 5G trace**, evaluated against a **per-step oracle
upper bound** so that every claimed gain is measured against what is actually
achievable rather than against a weak baseline.

---

## 1. Project overview

The system implements a closed AI control loop over a simulated single-cell 6G radio
resource manager:

```
demand + channel state  ->  AI controller  ->  slice capacity split + scheduling discipline
        ^                                                     |
        |                                                     v
   measured metrics  <-  simulator (capacity, SNR, latency, power)
```

Two AI components:

1. **Demand forecaster** — `TemporalTransformer` (`src/models.py`) predicting next-slot
   bandwidth demand from the real trace.
2. **Resource manager / orchestrator** — heuristic and learned (DQN, PPO) policies
   choosing per-slice capacity shares and the intra-slice scheduling discipline
   (`src/sixg/`).

## 2. Research objective

Given finite cell capacity `C`, `K` concurrent users with measured demands, latencies
and signal levels, and three slices with different latency/rate targets, choose the
per-slice capacity split and scheduling discipline that jointly optimise throughput,
QoS, fairness and energy efficiency while limiting latency and waste.

**Decision variables** slice weights `w = (w_eMBB, w_URLLC, w_mMTC)`, `sum w = 1`, and an
intra-slice discipline `d ∈ {PropFair, MaxC/I, Coverage, SmallestFirst}`.
**Constraints** `sum_k b_k <= C`; each slice consumes at most `overbook x w_g x C`.
**Objective** `0.35·throughput + 0.25·QoS + 0.15·fairness + 0.10·energy_eff
− 0.10·latency − 0.05·waste`, each term normalised to [0,1] (`src/sixg/env.py`).

## 3. What is real and what is modelled

| Real (from the dataset) | Modelled (defined in this work) |
|---|---|
| Per-user demand, latency, signal strength, application type | Cell capacity `C`, overbooking limit |
| 15,760 records over one day, 5 s granularity | SNR→spectral-efficiency mapping, noise floor |
| Slice classes, derived from per-app statistics | Latency inflation model, power model, SLA targets |

The simulator is **custom Python/NumPy** — not ns-3, OMNeT++, OpenAirInterface or
MATLAB. There is no mobility model, no packet-level queueing, no HARQ/coding and no
multi-cell interference. Results are simulation results, not testbed measurements.
The RIS / ISAC / semantic-communication modules in `src/ainative6g/` are explicitly
labelled abstractions and are **not** used for any performance claim.

## 4. Defects found and fixed

Eleven defects were found by inspection and by running the code; each has a regression
test in `tests/test_bugfixes.py`. `results/RESULTS.md` Table 0 carries the full register
with measured effects. The ones that changed results:

| Defect | Original behaviour | Measured effect of the fix |
|---|---|---|
| Invalid forecasting split | Chronological cut over one blocky day → val variance 0.12x train; R² negative on both splits, beaten by persistence | val R² **−0.245 → +0.951**, test **−1.376 → +0.938** |
| No capacity constraint | `src/rl_env.py` coupled no users, so allocating ≈demand was optimal by construction | resource management became a real 112-action problem |
| Degenerate MDP | Unbounded slice spillover made all 28 actions return identical reward 0.6755 | action reward spread **0.0000 → 0.5367** |
| DQN trained on a 100-row prefix | `reset()` always returned to row 0 while evaluation swept all 15,760 rows | original DQN reward **+20.6%**, latency **−49.5%** |
| "Temporal" transformer ignored time | No positional encoding: permuting the context moved the output by ~2e-7 | now order-sensitive; **accuracy unchanged** (see below) |
| Orchestrator degraded service | Scaled allocations by `mean/max × 0.9`, unrelated to any objective: served −36.5%, latency +71%, while printing `SUCCESS` | served **+21.2%**, unmet **−100%**, latency **−41.1%** |
| Silent synthetic-data fallback | `load_primary()` could load the synthetic extension and report it as the real trace | now refuses unless `SIXG_ALLOW_SYNTHETIC=1` |
| Efficiency metric | Denominator clamped at 1 Mbps, mis-scoring sub-1-Mbps users | efficiency corrected (DQN 0.950 → 0.995) |
| cwd-dependent paths | Every script only worked from the project root; `run_all.py` crashed from `experiments/` | scripts run from any directory |
| Dead configuration | `configs/*.yaml` were read by nothing | config now drives the runs |
| Portability / hygiene | `"python"` on python3-only hosts; autograd graph built during action selection; `results/*.png` gitignored | fixed |

Two of these deserve emphasis because the honest answer is "no improvement":

- **Positional encoding is performance-neutral here.** The defect was real (the model
  provably could not distinguish lag 1 from lag 11), but val R² is 0.9512 with it and
  0.9518 without — within run-to-run noise. Demand is 0.95-autocorrelated at lag 1, so
  the most recent value dominates and context *order* carries almost nothing. The fix is
  kept because it is correct, not because it helps.
- **Deep RL does not beat a good heuristic on this problem.** See below.

## 4a. Follow-up study: does the action space hide the result?

The headline finding below rests on a per-step oracle over 112 discrete actions. A coarse
action space could hide headroom, so `src/sixg/continuous.py` removes the restriction
entirely: the decision becomes $b\in\mathbb{R}_+^K$ with $\sum_k b_k \le C$, of which
the 112-action space is a strict subset.

| Measurement | Result |
|---|---|
| Discrete oracle vs unrestricted optimum, 960 identical slots | **+0.312%** mean, **0.000%** median |
| Adversarial search (Powell + Nelder-Mead, 10 starts/slot, 1,479,920 objective evals) | improves on best discrete on **23/120 slots (19%)**, mean gain **0.166%**, max 2.98% |
| Learned PPO in the continuous space (permutation-equivariant, Dirichlet policy) | 0.5825 — **below** every strong heuristic (MaxC/I 0.6262) |
| Best continuous heuristic vs best-found bound | within **1.35%** |
| Per-slot gain vs offered load | correlated, r = **0.54** |

The mean gain from unrestricted allocation (0.166%) is an order of magnitude smaller than
the 2.6% by which the learned policies trail the best heuristic, so **action-space
granularity does not explain the negative result**. The structural reason: the objective is
dominated by throughput and its SLA term rewards serving a user *fully*, so the optimum
sits on corner-type "fill in priority order" allocations — exactly what the four
intra-slice disciplines already generate.

Reproduce with `python experiments/run_continuous.py --stage all`.

## 4b. Headline scientific finding

A simple demand-proportional, channel-aware scheduler lands within **~1%** of the
per-step oracle over the full action space. DQN (0.613 ± 0.010 over 3 seeds) and PPO
(~0.55) both score **below** the best heuristic (0.630). On this trace the allocation
problem is too easy to justify deep RL.

Reporting that is the point. Measured against round-robin alone (0.470), the same DQN
would have looked like a **+31% improvement** and could have been written up as a
success. The oracle bound is what makes the difference visible, and computing it is the
main methodological contribution here.

## 5. Project structure

```
AI_NATIVE_6G_FULL_B200_UPGRADED/
├── src/
│   ├── data.py                 dataset loading + feature engineering
│   ├── models.py               TemporalTransformer forecaster
│   ├── rl_env.py               ORIGINAL single-user env (kept for baseline reporting)
│   ├── ainative6g/             RIS / ISAC / semantic / federated abstractions
│   └── sixg/                   the contended formulation
│       ├── slices.py           data-driven slice mapping + SLA targets
│       ├── env.py              capacity-constrained multi-slice simulator
│       ├── policies.py         heuristics, grid-search optimum, oracle bound
│       ├── agents.py           DQN + PPO
│       ├── tracking.py         experiment registry
│       └── viz.py              figure style
├── scripts/                    original pipeline (download, audit, prepare, train, evaluate)
├── experiments/                run_all.py, make_figures.py, make_diagrams.py, make_report.py
├── dashboard/                  Streamlit control centre (app.py, backend/, components/, views/)
├── deployment/app.py           legacy shim -> dashboard/app.py
├── tests/                      pytest suite (17 tests)
├── configs/  data/  models/  results/  figures/  presentation_assets/  notebooks/
├── requirements-b200.txt   run.sh   README.md
```

## 6. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt          # CPU-only, pinned; what the deployments use
```

`requirements-b200.txt` is the original GPU/Blackwell environment. Use it only if you
intend to re-run the training on an NVIDIA GPU; nothing in the project requires one.

## 7. Dataset setup

**No setup needed.** The Zenodo 5G slicing trace is committed to this repository under
its CC-BY-4.0 licence, together with the 18 trained checkpoints and the derived splits,
so a clone runs immediately. See `DATA_SOURCES.md` for provenance and attribution.

To re-fetch or re-derive them from scratch:

```bash
python scripts/download_datasets.py --dataset zenodo   # re-download the trace
python scripts/audit_dataset.py                        # schema + missing-value audit
python scripts/prepare_data.py                         # rebuild the blocked splits
```

## 8. Reproduce everything

```bash
./run.sh                    # dataset -> forecaster -> experiments -> figures -> report -> tests
```

Or step by step:

```bash
# forecasting (blocked split, ~15 s on GPU)
python scripts/prepare_data.py
python scripts/train_forecaster.py --epochs 15 --batch-size 256

# original baseline, for Table 1
python scripts/train_dqn.py --episodes 300
python scripts/evaluate.py

# full experimental programme (~45-60 min on CPU; stages can be run individually)
python experiments/run_all.py --stage all
python experiments/run_all.py --stage baselines ablation      # subset

# figures, diagrams, report
python experiments/make_figures.py
python experiments/make_diagrams.py
python experiments/make_report.py     # -> results/RESULTS.md

# tests
python -m pytest tests -q
```

## 9. Deployment / demo

```bash
./run_dashboard.sh                       # or: streamlit run dashboard/app.py
```

Then open the printed URL (default <http://localhost:8501>).
(`streamlit run deployment/app.py` also still works — it is a shim that delegates here.)

**To publish it so it is reachable from anywhere, see [`DEPLOY.md`](DEPLOY.md).** It
covers Streamlit Community Cloud, Hugging Face Spaces, Docker (`docker compose up`) and
Render, with the measured memory footprint for each — including which free tiers are
too small. Because the data and checkpoints are committed, a deployed instance serves
the same real results as this repository, not a demo mode. Pages: Control Center,
Network Simulation, Intelligent Resource Management, AI Network Orchestrator, AI
Decision, Research Results, Architecture & Topology, Presentation Mode (10 slides,
5–10 minute demo). Every dashboard number is computed live by the simulator or read
from `results/*.csv`; nothing is mocked.

## 10. Results

See **`results/RESULTS.md`** (regenerated by `experiments/make_report.py`) for
Tables 1–7, and `figures/` for Figures 1–11. Raw CSVs:

| File | Contents |
|---|---|
| `results/table3_baselines.csv` | heuristics, grid-search optimum, oracle bound |
| `results/table3_drl.csv` | DQN / PPO, 3 training seeds |
| `results/table_reward_ablation.csv` | original vs multi-objective reward |
| `results/table4_ablation.csv` | component ablation |
| `results/table5_generalization.csv` | load 0.5x–3x, capacity shortage, flat channels |
| `results/table_scalability.csv` | 10–400 users, decision latency |
| `results/gpu_benchmark.csv` | CPU vs B200 training/inference |
| `results/forecast_metrics.csv` | forecaster vs persistence, val + test |
| `results/experiment_summary.csv` | one row per run: id, config, seed, metrics, checkpoint, commit |

## 10a. Final project report

`report/FINAL_REPORT.pdf` (9 pp) and `report/FINAL_REPORT.html` — status, defect register,
all results, deliverables, contribution and limits. Regenerate the PDF from the HTML with
any headless browser; every figure in it comes from `results/*.csv`.

## 10a2. Viva deck and research proposal

```bash
python presentation/make_deck.py       # -> presentation/AI_Native_6G_viva.pptx (14 slides)
python presentation/qa_deck.py         # geometry + text-fit check
python proposal/make_proposal.py       # -> proposal/AI_Native_6G_Research_Proposal.docx
```

The deck carries speaker notes on every slide and is sized for a 10-minute viva. The
proposal is a Phase-II research proposal grounded in the completed work: the finished
study appears as preliminary results rather than as promises. Both pull every number
from `results/*.csv`.

Note: `pptxgenjs` needs Node, which is absent here, so the deck is built with
`python-pptx`; LibreOffice's pptx import filter is also unavailable, so `qa_deck.py`
substitutes a programmatic geometry and text-fit check for a visual render.

## 10b. Manuscript

`paper/` contains a submission-ready IEEE conference manuscript, *"When Does Learning
Help 6G Slice Scheduling? An Oracle-Bounded Study on a Real 5G Trace"* (6 pages).

```bash
cd paper && ./build.sh        # tables from results/ -> main.pdf (IEEE) + main.docx (Word)
```

Deliverables: `paper/main.pdf` (**6-page** IEEE two-column, camera-ready) and
`paper/main.docx` (Word). Both carry the same 4 figures and 4 tables. The unabridged
9-page version with all 8 figures and 8 tables is kept as `paper/main_full.{tex,pdf}`.

Sections: Abstract · Index Terms · I Introduction · II Related Work · III System Model
(with notation table) · IV Evaluation Methodology · V Experimental Setup · VI Results
(6 subsections) · VII Discussion · VIII Threats to Validity + Future Work · IX Conclusion
· Acknowledgment · References.

Figures are produced by `paper/make_paper_figures.py`, sized for IEEE columns and drawn
only from `results/*.csv`. The 6-page version keeps the four load-bearing ones —
Fig. 1 system flow diagram · Fig. 2 forecasting protocol · Fig. 3 policies vs oracle ·
Fig. 4 headroom distribution + load correlation. The script also generates load sweep,
DRL convergence, ablation and scalability figures, used in `main_full.tex`.

Trimming 9 → 6 pages dropped four supporting figures and five tables (continuous
policies, ablation, load sweep, scalability, notation). **No result was deleted** — each
is still stated as a number in the text, with the full tables in `results/`.

Every table and every in-prose number is generated from `results/*.csv` by
`paper/make_tables.py` (tables in `paper/tables/`, prose numbers as macros in
`paper/macros.tex`); nothing is transcribed by hand.

The DOCX is generated by flattening the LaTeX (`paper/make_docx_src.py`): pandoc cannot
read IEEEtran markup, does not follow `\input`, and silently drops macros used inside
math. Inline and display maths are converted to Unicode text so the equations are
visible in Word, LibreOffice and Google Docs alike (pandoc's OMML output renders only in
Word). `tests/test_paper_docx.py` asserts that every headline number survives the
conversion.

**Before submission:** the author name and affiliation were inferred from the project
account and are flagged `VERIFY BEFORE SUBMISSION` in `main.tex`; add co-authors and
expand Related Work with further domain citations.

## 11. Reproducibility

- Every run appends to `results/experiment_summary.csv` with experiment id, algorithm,
  full config JSON, seed, metrics, checkpoint path, git commit and timestamp.
- Evaluation averages 5 fixed evaluation seeds; DRL results average 3 training seeds
  and report standard deviations.
- `scripts/prepare_data.py` and the env are deterministic given a seed;
  `test_rollout_is_seed_deterministic` asserts it.
- Model checkpoints: `models/forecaster.pt`, `models/{dqn,ppo}_{mode}_seed{n}.pt`.

## 12. Limitations

1. **Single-day, single-cell trace.** 15,760 records over one day. Demand
   autocorrelation is 0.95 at lag 1 and 0.89 at lag 120, so no split can decorrelate
   neighbouring blocks. The forecasting results measure **one-step-ahead nowcasting**,
   not extrapolation into an unseen future regime.
2. **Application-type legend is unpublished.** The slice mapping is derived from each
   type's own demand/latency statistics, not from a documented legend.
3. **No physical layer.** No mobility, queueing, HARQ, coding or interference. Capacity,
   power and SLA targets are defined parameters, not measurements.
4. **The oracle is restricted to this action space.** It bounds what any policy could
   achieve given 28 weight vectors x 4 disciplines and the fixed intra-slice rules — not
   the true optimum of unrestricted per-user allocation.
5. **DRL shows no benefit here.** This is a property of this trace and formulation, not
   a general claim about DRL for resource management.
6. **RIS / ISAC / semantic modules are proxies** with no validated physical model.

## 13. Future work

- Multi-day / multi-cell traces so cross-regime forecasting can be evaluated honestly.
- Per-user continuous allocation (the action space where learning may actually pay off),
  with a convex-optimisation oracle instead of exhaustive search.
- Couple the forecaster into the proactive controller end-to-end.
- Validate the RIS/ISAC abstractions against ns-3/5G-LENA or O-RAN traces before making
  any physical-layer claim.
- Multi-agent orchestration across cells.

## 14. Dataset citation

*Dataset for Proactive Resource Allocation in 5G Network Slicing*, Zenodo,
DOI [10.5281/zenodo.21625252](https://doi.org/10.5281/zenodo.21625252).
