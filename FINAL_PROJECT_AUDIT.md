# FINAL PROJECT AUDIT

**Artificial Intelligence-Native 6G Networks: Intelligent Resource Management, Network
Orchestration and Open Research Challenges**

Generated after running the full pipeline, the complete experiment programme, the
dashboard and the test suite. Every number below comes from a file in `results/`.

---

## 1. Project status

| Area | Status | Evidence |
|---|---|---|
| Dataset pipeline | **PASS** | real Zenodo trace, 15,760 records, 0 missing |
| Forecasting | **PASS** | val R² 0.953 / test R² 0.938, beats persistence on both |
| Simulation environment | **PASS** | capacity-constrained, 112-action slice scheduler, invariants tested |
| Resource management | **PASS** | within ~1% of the per-step oracle |
| Network orchestration | **PARTIAL** | slice orchestration works; VNF/routing/edge-cloud tiers not implemented |
| Deep RL | **PASS (negative result)** | DQN/PPO trained and evaluated; both score *below* the best heuristic |
| Dashboard | **PASS** | 15 pages, all render, live-wired to project code |
| Tests | **PASS** | 124 passed, 0 failed |
| Reproducibility | **PASS** | 64-row experiment registry + per-run config/results |
| GPU utilisation | **PASS (measured as unnecessary)** | GPU no faster than CPU for this workload |

## 2. What was changed

Three waves of work: fixing invalid evaluation, making resource management a real
problem, and building the dashboard.

### Defects found and fixed (11, each with a regression test)

| # | Defect | Effect of the fix |
|---|---|---|
| 1 | Chronological split invalid (val variance 0.12× train) | val R² −0.245 → **+0.951**, test −1.376 → **+0.938** |
| 2 | RL env had no capacity constraint | resource management became a real 112-action problem |
| 3 | Degenerate MDP: all 28 actions returned reward 0.6755 | action reward spread 0.0000 → **0.5367** |
| 4 | DQN trained on a 100-row prefix of 15,760 rows | original DQN reward **+20.6%**, latency **−49.5%** |
| 5 | "Temporal" transformer had no positional encoding | order-sensitive now; accuracy **unchanged** (reported) |
| 6 | Orchestrator degraded service while printing SUCCESS | served **+21.2%**, unmet **−100%**, latency **−41.1%** |
| 7 | Silent fallback to synthetic data | refuses unless `SIXG_ALLOW_SYNTHETIC=1` |
| 8 | Efficiency metric clamped its denominator at 1 Mbps | efficiency corrected (DQN 0.950 → 0.995) |
| 9 | cwd-relative paths everywhere | scripts run from any directory |
| 10 | `configs/*.yaml` read by nothing | config now drives runs; `purge` tied to `window` with validation |
| 11 | `"python"` binary, autograd graph in action selection, figures gitignored | portability + hygiene |

Also fixed: a mislabelled generalization condition ("poor channels (flat low SNR)" →
"flat channel (no SNR variation)") that would have gone into a published table, and the
deprecated `use_container_width` Streamlit API across 14 files.

## 3. Files created

```
PROJECT_WORKFLOW.md  BASELINE_RESULTS.json  BASELINE_RESULTS.csv  FINAL_PROJECT_AUDIT.md
README_DASHBOARD.md  requirements-dashboard.txt  run_dashboard.sh  run.sh

src/config.py                       config loader (configs were previously dead)
src/sixg/{slices,env,policies,agents,tracking,viz}.py
dashboard/app.py
dashboard/backend/{capabilities,simulator,resource_manager,orchestrator,predictor,
                   evaluator,topology,experiments,runs,hardware}.py
dashboard/components/{metrics,charts,topology_view,controls}.py
dashboard/views/p01…p15_*.py        15 page modules (NOT "pages/": reserved by Streamlit)
experiments/{common,run_all,make_figures,make_diagrams,make_report,
             make_baseline_results,reproduce_original_forecast}.py
tests/{test_sixg,test_bugfixes,test_dashboard,test_dashboard_backend,test_dashboard_docs}.py
figures/ (11)  presentation_assets/ (6 + INDEX.md)  results/ (15 CSVs + RESULTS.md)
```

## 4. Files modified

`src/data.py` (root-relative paths, synthetic-data guard), `src/models.py` (positional
encoding), `src/rl_env.py` (random episode starts + horizon), `scripts/prepare_data.py`
(rotating blocked split), `scripts/train_forecaster.py` (block-aware windows, full
metrics, config), `scripts/train_dqn.py` (random starts, config, no_grad),
`scripts/evaluate.py` (efficiency denominator), `scripts/audit_dataset.py`,
`scripts/download_datasets.py`, `scripts/run_all.py`, `scripts/run_full_6g_framework.py`,
`src/ainative6g/components.py` (orchestrator), `configs/full_6g.yaml`, `README.md`,
`.gitignore`, `requirements-b200.txt`, `notebooks/AI_Native_6G_FULL_B200.ipynb`,
`deployment/app.py` (now a shim to the modular dashboard).

## 5. Experiments executed

7 stages, 64 registry rows: `baselines` (18), `drl` (12), `reward_ablation` (6),
`ablation` (8), `generalization` (14), `scalability` (6), `gpu` (2).

## 6. Baseline results (original project)

| Method | Reward | Latency (ms) | Efficiency |
|---|---|---|---|
| Static | −1.6009 | 425.44 | 0.800 |
| Heuristic | 0.3223 | 134.65 | 0.950 |
| DQN | **0.4712** | **38.40** | **0.995** |

Throughput / utilisation / energy / QoS / SLA / fairness are **N/A** in the original env
(no capacity constraint) — recorded as unavailable with reasons in `BASELINE_RESULTS.json`.
Execution: audit 0.36 s, prepare 0.98 s, forecaster 11.96 s, DQN 57.18 s, evaluate 2.32 s.

## 7. AI results (capacity-constrained env, 5 eval seeds)

| Method | Reward | Throughput (Mbps) | SLA violations |
|---|---|---|---|
| Oracle (upper bound, not deployable) | 0.6347 | 26,405 | 0.383 |
| **DemandProp + SmallestFirst** | **0.6296** | 26,239 | 0.365 |
| DemandProp + MaxC/I (proposed) | 0.6270 | 26,488 | 0.375 |
| **DQN** | 0.6135 ± 0.010 | 24,549 | 0.420 |
| DemandProportional | 0.5805 | 22,567 | 0.563 |
| **PPO** | 0.5546 ± 0.013 | 24,235 | 0.481 |
| StaticOpt (exhaustive grid) | 0.5463 | 24,453 | 0.520 |
| RoundRobin | 0.4695 | 13,643 | 0.685 |
| Random | 0.3307 | 11,989 | 0.697 |

**Best deployable policy is within 0.8% of the oracle. Deep RL does not beat it.**

## 8. Ablation results

| Configuration | Reward | Throughput | SLA | Fairness |
|---|---|---|---|---|
| RoundRobin only | 0.4695 | 13,643 | 0.685 | 0.999 |
| + demand-proportional weights | 0.5805 | 22,567 | 0.563 | 0.997 |
| + channel-aware discipline | 0.6270 | 26,488 | 0.375 | 0.830 |
| + bounded overbooking | 0.6270 | 26,488 | 0.375 | 0.830 |
| − channel model (flat SNR) | 0.5417 | 17,632 | 0.487 | 0.746 |
| proactive obs (blind) | 0.6174 | 26,123 | 0.384 | 0.821 |

The channel model is the single largest contributor (−13.6% reward when removed).
Overbooking is worth ~0 for this heuristic, yet was **essential** to make the action space
non-degenerate. Note the fairness/throughput trade-off (0.997 → 0.830).

**Reward-function ablation (a failed improvement, reported):** the original unnormalised
reward trains a DQN scoring **0.6200** versus **0.6135** for the redesigned multi-objective
reward, on identical metrics. The reward redesign is *not* an improvement here.

## 9. Scalability results

| Users | Capacity (Mbps) | Reward | ms/decision | decisions/s | SLA violations |
|---|---|---|---|---|---|
| 10 | 14,539 | 0.7391 | 0.221 | 4,523 | 0.167 |
| 50 | 72,697 | 0.6855 | 0.247 | 4,053 | 0.230 |
| 100 | 145,395 | 0.6793 | 0.256 | 3,913 | 0.247 |
| 200 | 290,789 | 0.6629 | 0.298 | 3,360 | 0.314 |
| 400 | 581,579 | 0.6203 | 0.381 | 2,627 | 0.392 |

Decision latency grows only 1.7× from 10 → 400 users (sub-linear); SLA violations rise
because per-slot demand heterogeneity grows with K.

## 10. Robustness results

| Condition | Baseline | Proposed | Change | Gap to oracle |
|---|---|---|---|---|
| low traffic (0.5×) | 0.5602 | 0.6958 | +24.2% | 0.43% |
| nominal (1.0×) | 0.4695 | 0.6270 | +33.5% | 1.23% |
| high traffic (1.5×) | 0.4113 | 0.5670 | +37.9% | 2.41% |
| overload (2.0×) | 0.3908 | 0.5133 | +31.3% | 2.45% |
| severe overload (3.0×) | 0.3332 | 0.4520 | +35.7% | 3.82% |
| capacity −50% | 0.3852 | 0.5102 | +32.5% | 2.46% |
| flat channel | 0.4660 | 0.5417 | +16.2% | 3.55% |

The heuristic holds up across every regime, **and the oracle gap widens monotonically with
load** (0.43% → 3.82%). That is where a learned controller could still earn its place.

## 11. GPU performance

| Device | Train 200 ep (s) | Inference (ms/decision) | Peak GPU mem |
|---|---|---|---|
| CPU | 28.34 | 0.031 | — |
| CUDA (B200 MIG 1g.45gb) | 28.50 | 0.074 | 18.5 MiB |

**The GPU is not faster.** Networks are small and the simulator is NumPy on CPU, so the
CPU is the bottleneck and single-sample GPU inference adds launch overhead. The project
detects CUDA and uses it for training when asked, but does not force the workload onto it.

## 12. Deployment status

**PASS.** 15 pages, all verified by automated tests that execute the real page code
(`streamlit.testing.v1.AppTest`), click the RUN buttons and step through the demo. Live
server returns HTTP 200 and `/_stcore/health` → `ok`.

## 13. Known limitations

1. Single-day, single-cell trace; autocorrelation 0.95 at lag 1 and 0.89 at lag 120, so no
   split decorrelates neighbouring blocks — forecasting results are **nowcasting**, not
   cross-regime extrapolation.
2. Application_Type legend unpublished; slices derived from per-type statistics.
3. No physical layer: no mobility, queueing, HARQ/coding, interference.
4. The oracle bounds only this action space (28 weights × 4 disciplines).
5. Deep RL shows no benefit here — a property of this trace and formulation.
6. RIS/ISAC/semantic modules are proxies with no validated physical model.
7. Not modelled and never displayed as numbers: packet loss, CPU/memory allocation,
   edge/cloud tiers, VNF placement, routing, spectral efficiency in b/s/Hz.

## 14. How to run

```bash
pip install -r requirements-b200.txt -r requirements-dashboard.txt
python scripts/download_datasets.py --dataset zenodo
python scripts/prepare_data.py
python scripts/train_forecaster.py --epochs 15 --batch-size 256
python experiments/run_all.py --stage all       # ~45 min
python experiments/make_figures.py && python experiments/make_report.py
./run_dashboard.sh                              # http://localhost:8501
python -m pytest tests -q                       # 82 tests
```

`./run.sh` chains the whole pipeline.

## 15. How to present

Page **14 · Presentation Demo** — fixed config (20 users, 1.5× load, seed 42), eight
steps, all real code. Say out loud: (a) fairness drops while throughput rises — a real
trade-off; (b) the controller is within ~1% of the oracle, which is also why we can say
deep RL adds nothing here.

## 15b. Follow-up study: continuous allocation (recommended experiment, executed)

The recommended next experiment was carried out. `src/sixg/continuous.py` replaces the
112-action space with unrestricted per-user allocation; `src/sixg/agents_cont.py` adds a
permutation-equivariant PPO (shared per-user scorer -> Dirichlet over users, so the
capacity constraint holds by construction and one network serves any K).

| Result | Value |
|---|---|
| Hidden headroom, 960 identical slots | +0.312% mean, 0.000% median, 1.38% p90 |
| Adversarial verification | 1,479,920 objective evals; 23/120 slots improved; mean 0.166%, max 2.98% |
| Best continuous heuristic (MaxC/I, exact throughput optimum) | 0.6262 |
| Best-found continuous bound | 0.6346 (gap 1.35%) |
| PPO-continuous | 0.5825 (below all strong heuristics) |
| Learnable gap vs load | 0.01% at 0.5x -> 2.08% at 1.5x |
| Gain-load correlation | r = 0.54 |

**Three measurement bugs were found in my own experiment code and fixed**, each of which
had inflated a learned-policy or bound result:

1. The bound was scored on 3 seeds / 3 episodes while heuristics used 5 / 6, and the
   learned agent on a single seed. Under one common protocol PPO-continuous fell from
   0.6281 to 0.5825 — from "best policy" to below every strong heuristic.
2. The load sweep compared the bound and the oracle on *different slots*, producing
   **negative** hidden headroom (-3.4%), which is impossible for a superset. Now paired
   per-slot, with an assertion guarding the invariant.
3. `candidates()` did not actually contain all 112 discrete allocations, so the
   continuous bound was not a true superset (observed -0.012%). It now includes them, and
   a regression test asserts domination.

A fourth, non-code lesson: a 25-slot pilot of the adversarial search found *zero*
improvements, while the 120-slot run found 23. Null results of this kind are sample-size
sensitive; the larger measurement is the one reported.

## 15c. Manuscript

Two deliverables, both from `paper/build.sh`:

| File | Format |
|---|---|
| `paper/main.pdf` | **6-page** IEEE conference manuscript, 4 figures + 4 tables (venue-standard length) |
| `paper/main_full.pdf` | unabridged 9-page version, 8 figures + 8 tables |
| `paper/main.docx` | Word, for supervisor review / track changes |

*"When Does Learning Help 6G Slice Scheduling? An Oracle-Bounded Study on a Real 5G
Trace."* Sections: Abstract, Index Terms, I Introduction, II Related Work, III System
Model (notation table), IV Evaluation Methodology, V Experimental Setup, VI Results
(6 subsections), VII Discussion, VIII Threats to Validity + Future Work, IX Conclusion,
Acknowledgment, Reproducibility, 11 references. Eight figures, generated by
`paper/make_paper_figures.py` from the result CSVs and sized for IEEE columns.

All tables and every in-prose number are generated from `results/*.csv` by
`paper/make_tables.py`. References were **verified by search**, not generated:
Hurtado Sanchez et al. (Sensors 2022) for the 10-40% DRL-gains claim, Henderson et al.
(AAAI 2018) for RL evaluation rigour, Bergmeir et al. (CSDA 2018) for blocked
cross-validation, Viswanath et al. (IEEE T-IT 2002) for opportunistic scheduling, plus
DQN/PPO/GAE/Transformer/Jain and the dataset DOI.

Three conversion bugs were found and fixed while producing the DOCX, all of which DELETE
content silently rather than erroring:
1. pandoc drops user macros used inside math -- this removed every R^2 value from the
   abstract. Fixed by expanding macros textually before conversion.
2. A bare `%` in the flattened source is a LaTeX comment -- it truncated
   ", which is impossible for a superset". Fixed by keeping `\%` escaped.
3. `\resizebox` and `\input` are not handled by pandoc, and the `\author{}` regex
   replacement mangled the byline to "uthorAbhinav". All fixed and regression-tested in
   `tests/test_paper_docx.py`.

Display equations are flattened to Unicode rather than left as OMML, because OMML renders
in Word but appears BLANK in LibreOffice and Google Docs (verified in the render).

**Outstanding before submission:** author/affiliation were inferred from the project
account and are flagged in `main.tex`; co-authors and further domain citations are needed.

## 15d. Later defect sweep (post-delivery)

A systematic sweep after delivery found four more issues, all fixed and regression-tested:

| Defect | Severity | Fix |
|---|---|---|
| `scripts/run_full_6g_framework.py` raised `ModuleNotFoundError: src` --- it put only `ROOT/src` on `sys.path`, so the later `from src.config import ...` failed | shipped entry point broken | added `ROOT` to the path; now runs from any cwd |
| `make_report.py` runs the full pytest suite, and the suite runs `make_report.py` --- unbounded recursion (three nested runs spinning 13 min) | **infinite recursion** | recursion guard via `PYTEST_CURRENT_TEST` / `SIXG_SKIP_SELFTEST`; guarded tests assert both branches |
| `tracking.py` `pd.concat` on all-NA columns raised a pandas `FutureWarning` | breaks on a pandas upgrade | appends with `csv.DictWriter`; widening a new column is tested |
| AI Controller page computed per-seed s.d. and never displayed it | a mean reported without its spread | ±1 s.d. bands and a KPI annotation |

The first two matter beyond their own fix: **108 tests passed while a shipped script was
completely broken**, because nothing in the suite executed it. `tests/test_scripts_run.py`
now runs every entry point from the project root, re-runs three from a foreign working
directory, checks `--help` on each argparse script, and asserts no script defines `main()`
without calling it. Adding that test is what exposed the recursion.

## 16. Research contribution

1. **Oracle-bounded evaluation.** Computing the per-step upper bound over the same action
   space converts "DRL beats round-robin by 31%" into a testable claim. Here it shows a
   simple heuristic is within 0.8% of optimal, so the 31% figure measures a weak baseline,
   not intelligence.
2. **A corrected forecasting protocol** for single-day, regime-heavy traces.
3. **A contended slice-scheduling formulation** with explicit separation of measured data
   from modelling assumptions.
4. **Two honest negative results**: deep RL does not beat the heuristic, and the
   multi-objective reward redesign does not beat the original reward.
5. **Eleven defects fixed** in the original project, each regression-tested, including a
   degenerate MDP in which every action produced identical reward; plus three
   measurement bugs found and fixed in the follow-up study's own code.
6. **A robustness check on the central claim**: the negative result survives removal of
   the action-space restriction, verified adversarially with 1.48M objective evaluations.
