# PROJECT_WORKFLOW — how this project actually works

Documented from the code as it exists, not from the reference architecture. Every box
names the module that implements it. Where the generic 6G pipeline expects a component
this project does not have, that is stated instead of assumed.

## 1. The pipeline as implemented

```
INPUT
  Zenodo 5G network-slicing trace (DOI 10.5281/zenodo.21625252)
  15,760 records · one day (2025-01-01 00:00 → 21:53) · 5 s median spacing
  Columns used: Timestamp, User_ID, Application_Type, Signal_Strength,
                Latency, Required_Bandwidth, Allocated_Bandwidth, Resource_Allocation
  scripts/download_datasets.py → data/raw/augmented_dataset_ready.csv
        |
        v
DATA / TRAFFIC GENERATION                              src/data.py, src/sixg/env.py
  load_primary()  canonicalises columns, coerces types, sorts by timestamp
  NO synthetic traffic generator is used for results: "traffic" is real trace rows
  drawn K at a time per decision epoch, optionally scaled by a load factor
  Slice classes derived from per-Application_Type statistics  src/sixg/slices.py
    URLLC : mean latency <= 20 ms        (apps 1, 9, 10)
    eMBB  : mean demand  >= 1500 Mbps    (apps 2, 4, 5, 6, 7)
    mMTC  : remainder                    (apps 0, 3, 8)
        |
        v
NETWORK STATE                                                     src/sixg/env.py
  15-dim observation, per slice: demand share, mean spectral efficiency,
  user share, previous unmet fraction;  plus load/C, previous utilisation, fairness
  observable='reactive' → current slot visible
  observable='blind'    → only the previous slot (proactive formulation)
        |
        v
AI PREDICTION / DECISION
  (a) Demand forecaster          src/models.py  TemporalTransformer
        12-step window → next-slot demand; sinusoidal positional encoding
        trained by scripts/train_forecaster.py on the rotating blocked split
  (b) Allocation decision        src/sixg/policies.py  /  src/sixg/agents.py
        action = 28 slice-weight vectors × 4 intra-slice disciplines = 112
        heuristics · exhaustive grid optimum · Double DQN · PPO · oracle bound
        |
        v
RESOURCE MANAGEMENT                                    src/sixg/env.py: allocate()
  need_k = demand_k / spectral_efficiency_k
  capacity split by slice weights; inside a slice one of
    PropFair (proportional to need) · MaxC/I · Coverage · SmallestFirst
  constraint: sum_k b_k <= C  and  slice total <= overbook × w_g × C
        |
        v
NETWORK ORCHESTRATION                                  src/sixg/env.py: allocate()
  slice isolation with bounded overbooking; unused capacity re-offered to short
  slices but never beyond a slice's ceiling
  NOT IMPLEMENTED: VNF placement, service chaining, routing, edge/cloud tiers
        |
        v
NETWORK SIMULATION                                     src/sixg/env.py: step()
  served_k  = min(demand_k, b_k × e_k)
  e_k       = log2(1+SNR_k)/log2(1+SNR_ref),  SNR_k = clip(signal_k − (−110 dBm), 0, 30)
  latency_k = trace_latency_k × (1 + 2.0 × unmet_k/demand_k)
  power     = 200 W + 0.02 W/Mbps × allocated
  NOT IMPLEMENTED: packets, queues, HARQ/coding, mobility, interference, multi-cell
        |
        v
PERFORMANCE METRICS                                    src/sixg/env.py: METRICS
  throughput · mean & P95 latency · utilisation · Jain fairness · SLA violation rate
  · site power · energy efficiency (Mbps/W) · satisfaction · unmet demand · waste
  NOT AVAILABLE: packet loss, CPU/memory allocation, spectral efficiency in b/s/Hz
        |
        v
FEEDBACK
  utilisation, fairness and per-slice unmet demand are written into the next
  observation (env._prev / env._lag), closing the loop
        |
        v
AI CONTROLLER UPDATE
  DQN: replay buffer + double-DQN target, ε-greedy      src/sixg/agents.py
  PPO: GAE(λ), clipped surrogate, entropy bonus
  Heuristics are stateless: they recompute from the observation each epoch
```

## 2. Input and output variables

| Role | Variable | Source |
|---|---|---|
| Input (real) | per-user demand `Required_Bandwidth` (Mbps) | dataset |
| Input (real) | per-user baseline latency `Latency` (ms) | dataset |
| Input (real) | per-user `Signal_Strength` (dBm) | dataset |
| Input (real) | `Application_Type` → slice class | dataset + `slices.py` |
| Input (config) | users K, load factor, capacity ratio, overbooking, observability | `configs/config.yaml`, CLI, dashboard |
| Decision | slice weights `w` (3-simplex) + intra-slice discipline | controller |
| Output | per-user allocation `b_k` (Mbps) | `env.allocate()` |
| Output | throughput, latency, SLA, energy, fairness, utilisation, reward | `env.step()` |
| Output (forecaster) | next-slot demand (Mbps) | `TemporalTransformer` |

## 3. Optimization objective actually coded

```
maximise 0.35·throughput_frac + 0.25·(1 − SLA_violation_rate)
       + 0.15·Jain_fairness    + 0.10·energy_efficiency_norm
       − 0.10·latency_vs_budget − 0.05·capacity_waste
subject to  sum_k b_k <= C ,  slice_g total <= overbook · w_g · C ,  b_k >= 0
```
Weights are in `src/sixg/env.py` (`W_THR … W_WASTE`). An alternative `reward='v1_original'`
reproduces the original unnormalised reward for controlled comparison.

## 4. Simulator classification

| Question | Answer |
|---|---|
| Simulator type | custom Python/NumPy, single cell, slotted |
| ns-3 / OMNeT++ / OAI / MATLAB | **not used** |
| Kubernetes / real edge-cloud | **not used** |
| Traffic source | real trace rows (not a synthetic generator) |
| Topology | one scheduler, 3 logical slices, K users per slot |
| Mobility model | none |
| Energy model | linear in allocated capacity (defined here) |

## 5. Entry points

| Purpose | Command |
|---|---|
| Fetch dataset | `python scripts/download_datasets.py --dataset zenodo` |
| Preprocess (blocked split) | `python scripts/prepare_data.py` |
| Train forecaster | `python scripts/train_forecaster.py --epochs 15 --batch-size 256` |
| Original baseline (Table 1) | `python scripts/train_dqn.py && python scripts/evaluate.py` |
| Full experiment programme | `python experiments/run_all.py --stage all` |
| Figures / diagrams / report | `python experiments/make_figures.py`, `make_diagrams.py`, `make_report.py` |
| Baseline record | `python experiments/make_baseline_results.py` |
| Dashboard | `streamlit run dashboard/app.py` |
| Tests | `python -m pytest tests -q` |
