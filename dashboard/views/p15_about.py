import streamlit as st
TITLE='About the Research'

def render(df):
    st.markdown("""
## Project title
**Artificial Intelligence-Native 6G Networks: Intelligent Resource Management,
Network Orchestration and Open Research Challenges**

## Research problem
6G must divide finite radio capacity among slices whose service targets conflict:
URLLC needs low latency, eMBB needs rate, mMTC is delay-tolerant. The open question this
project addresses is not only *can AI allocate resources*, but **how much room for
improvement actually exists** before any learned controller is credited with a gain.

## Research objectives
1. Build a capacity-constrained, slice-aware resource-allocation environment driven by a
   real public 5G trace.
2. Predict short-horizon per-user bandwidth demand with a temporal model, under a
   statistically valid evaluation protocol.
3. Compare traditional optimisation, heuristics and deep RL on identical conditions.
4. Quantify the **achievable headroom** with a per-step oracle bound.
5. Deliver a reproducible, demonstrable closed-loop system.

## Key contributions
1. **Oracle-bounded evaluation methodology.** Computing the per-step upper bound over the
   same action space turns "our DRL beats round-robin by 31%" into a testable statement.
   Here it shows a simple heuristic is within ~1% of optimal and that DQN and PPO did not beat the best heuristic on this trace.
2. **A corrected evaluation protocol for the forecaster.** The original chronological split
   over a single blocky day produced R² negative on both held-out splits, worse than naive
   persistence. A rotating blocked split with purge guard restores comparability (R² ≈ 0.95).
3. **A contended slice-scheduling formulation** with a documented separation between real
   measurements and modelling assumptions.
4. **Eleven defects found and fixed** in the original project, each with a regression test,
   including a *degenerate MDP* where every action returned identical reward.

## Algorithms implemented
| Family | Method |
|---|---|
| Traditional optimisation | exhaustive grid search over all fixed (weights × discipline) actions |
| Heuristics | round-robin, demand-proportional, channel-aware, PropFair / MaxC-I / Coverage / SmallestFirst |
| Supervised learning | TemporalTransformer demand forecaster |
| Deep RL | Double DQN, PPO |
| Bound | per-step oracle (privileged, not deployable) |

Genetic algorithms / PSO were deliberately **not** added: the action space is small and
discrete, so exhaustive search returns the exact optimum and metaheuristics could only
approximate it.

## Experimental setup
- Dataset: Zenodo DOI 10.5281/zenodo.21625252 (15,760 records, one day, 5 s granularity)
- Evaluation: 5 fixed evaluation seeds; DRL averaged over 3 training seeds with std reported
- Hardware: NVIDIA B200 (MIG) available; **measured to be no faster** than CPU for this workload

## Evaluation metrics
Throughput, mean and P95 latency, capacity utilisation, Jain fairness, SLA violation rate,
site power, energy efficiency (Mbps/W), demand satisfaction, unmet demand, capacity waste,
composite reward. Packet loss, CPU/memory allocation and spectral efficiency in b/s/Hz are
**not modelled** and are never reported.

## Research gap addressed
Published DRL resource-allocation work frequently reports gains against weak baselines
without establishing what was achievable. This project supplies the missing bound and, in
doing so, reports a negative result on its own proposed learning approach.

## Future work
Multi-day and multi-cell traces; per-user continuous allocation with a convex-optimisation
oracle; end-to-end coupling of forecaster and controller; validating the RIS/ISAC
abstractions against ns-3/5G-LENA before any physical-layer claim.
""")
