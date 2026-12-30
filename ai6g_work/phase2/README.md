# Phase 2: robustness of the simple-rule result and unrestricted allocation

Trace-driven simulation on the same augmented public 5G trace as Phase 1. Phase 1 code and results
(`../ai-native-6g-main`, `../extra`, `../paper_bw`) are read-only here; every Phase 2 output is under `phase2/`.
Run scripts with `python -I`, from any directory. Environment: Python 3.12.3, numpy 1.26.4, pandas 2.2.3,
scipy 1.15.3, torch 2.8.0a0 (NVIDIA build, CPU only).

| Folder / file | Purpose |
|---|---|
| `p2lib.py` | Shared setup, perturbation definitions, seeds (disjoint from Phase 1) |
| `A_rerun/`, `PART_A_REPORT.md` | Re-verification of Phase 1 (byte-identical reruns) |
| `B_robust/robust.py`, `robust_joint.py`, `robust_w.py` | Experiment 1: rules vs oracle under 54 + 24 + 12 conditions |
| `C_continuous/cont_gap.py` | Experiment 2: 112-action oracle vs unrestricted best-found bound, identical epochs |
| `C_continuous/learn_cont.py` | Experiment 3: continuous PPO, 8 training seeds, 400 and 1500 iterations |
| `analyze.py`, `analyze_joint.py`, `analyze_w.py`, `analyze_ppo.py` | Summaries and bootstrap / t intervals |
| `*_summary.csv` | Result tables used by the paper |
| `make_figs.py`, `paper/` | Figures, LaTeX source, bibliography, PDF |

Seeds: tuning 400-402, evaluation 300-309, continuous PPO training 500-507; analysis bootstrap RNG seeds fixed in the scripts.
Re-run example: `python -I B_robust/robust.py k1 base` (one cell, about a minute), then `python -I analyze.py`.

Scope: simulation only. The continuous bound is best-found and uses privileged information, not a deployable policy.

Note: scripts expect the Phase 1 tree at ../ai-native-6g-main (the original working layout); adjust ROOT in p2lib.py for this repository layout. A_rerun/ holds only the rerun logs; the copied repo was not committed.
