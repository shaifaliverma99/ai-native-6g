# Part A: re-verification of Phase 1

Rerun in `phase2/A_rerun/` (a copy of the Phase 1 code and outputs; Phase 1 folders untouched).
Environment: Python 3.12.3, numpy 1.26.4, pandas 2.2.3, scipy 1.15.3, torch 2.8.0a0+34c6371d24.nv25.08 (CPU), 224 cores.
Note: REPRODUCE.md says "torch 2.8.0"; the installed build is the NVIDIA 2.8.0a0 build. The environment is the existing one, not a fresh venv (no network install was done).

| Item | Paper / stored value | Rerun value | Match |
|---|---|---|---|
| Trace audit, headroom map, oracle check (12 files in `results/`) | stored CSV/JSON | regenerated | byte-identical |
| Rule tables, base and sla_heavy, cells real_0.0 and 1_0.0 | `ext_*.csv` | regenerated | byte-identical |
| Floor-only ablation, real_0.0 | `abl_real_0.0.csv` | regenerated | byte-identical |
| Tuned DQN, real_0.0, seeds 42/43/44 | 0.63433 / 0.63407 / 0.63438 | same to full float precision | exact |

## Not rerun yet (state plainly)
- Other cells and weight sets of the rule tables and ablation, PPO runs, remaining DQN seeds (45-57), held-out split (seeds 200-204), retune seeds 900-902, zip-mix results: Phase 1 files exist; not regenerated in this pass.
- Items named in the prompt that this paper does not contain (imitation results, forward-chaining folds, 960-slot Powell and Nelder-Mead statistics, 15 random reward weights): not applicable to this paper. If they belong to a different paper, send that paper and its files.

## Phase 1 verified status
- Verified by rerun: audit, map, oracle check, rule tables (4 of the table cells' sources), floor ablation (real_0.0), 3 of 16 DQN seeds in one cell.
- Corrected: none needed in the paper; REPRODUCE.md torch version wording is imprecise (left frozen).
- Unverified: everything in "Not rerun yet", plus the limit-(7) seed streams and the `load_summary.csv` split label.

## Weaknesses to fix in Phase 2, ranked by impact
1. One real trace; all findings are trace-driven simulation on a single dataset.
2. Simulator parameters are assumed (capacity 0.6 x demand, SNR clip, overbooking, SLA targets); only partly stress-tested.
3. The repaired rule and added rules are the authors' own design; no independent external baseline from the literature.
4. The oracle is restricted to 112 actions: headroom is relative to that set, not a global optimum.
5. Independent mixes (zip) carry no per-user demand, so only the mix generator was externally sourced.
6. PPO is tuned less than DQN; the comparison is fair in budget but not in search effort.
7. Headroom map and rule tables are single runs without intervals.
