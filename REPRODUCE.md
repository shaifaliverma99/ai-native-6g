# Reproducing the paper's numbers

Paper: "A Fair Test of Simple Rules and Learning for 6G Slice Scheduling" (`paper_bw/main.tex`).
All results are simulation results on one public, augmented 5G slicing dataset (Zenodo 10.5281/zenodo.21625252).

## Environment used
Python 3.12.3, numpy 1.26.4, pandas 2.2.3, scipy 1.15.3, torch 2.8.0 (all training runs use `device='cpu'`, one thread per job).
Unit tests: `cd ai-native-6g-main && python -m pytest -q` gave 135 passed, 3 skipped (log: `extra/audit_fix/pytest.log`; the dashboard tests need the dashboard libraries).

## Seeds (disjoint by role)
| Role | Seeds |
|---|---|
| Rule-variant selection and DQN/PPO tuning scores | 100, 101, 102 (6 episodes each) |
| Evaluation | 0-4 (10 paired episodes each) |
| Training seeds, main results | 42-57 (16 seeds) |
| Held-out evaluation | 200-204, with 8 training seeds (42-49) |
| DQN tuning runs | training seeds 1, 2 (original) and 900, 901, 902 (repeat) |

## Commands
Run from `ai-native-6g-main/` unless stated. Scripts in `extra/` find their own location; no path edits are needed.

- Trace audit, headroom map, oracle check: `python experiments/run_mux.py --stage audit map verify`
- One learner run (mode `tune` or `final`): `python -I extra/job2.py final <cell> reactive DQN <seed> <lr> <gamma>`
  - tuned DQN: lr 1e-4, gamma 0; default DQN: lr 1e-3, gamma 0.95; tuned PPO: lr 1e-3, ent 0.01
  - cells: `real_0.0`, `1_0.0`, `inf_0.0`, `1_0.9`, `regime95`
  - batch launchers: `extra/launch_final.sh`, `extra/launch_more.sh`
- Other rounding rules and reward-weight sensitivity: `python -I extra/audit_fix/ext_baselines.py <weightset> <cell>`
  - weight sets: `base`, `sla_heavy`, `thr_heavy`, `fair_heavy`, `no_energy_latency`
- Floor-only ablation (original rounding plus one-unit floor): `python -I extra/audit_fix/ablation.py <cell>`
- Tuned DQN under other reward weights: `python -I extra/audit_fix/job_w.py <weightset> <cell> <seed>` (seeds 42-49)
- Mixes taken from the independent dataset: `extra/zipmix/rules.py <n|bw>` and `extra/zipmix/dqn.py <n|bw> <seed>`

## Notes
- `extra/zipmix/zip_mix.csv` was derived from `slicing-simulations.zip` (7,984 `slices_N.json` files; about 7 GB unpacked, not stored here). It matches the dataset described in Farreras et al., Data in Brief 55, 110738 (2024); confirm the identity and the licence (reported as CC BY 4.0 in one catalogue and CC BY-NC 4.0 in another) before relying on it.
- Reported interval types: 95% t-intervals across the 16 training seeds; bootstrap over training seeds and evaluation-seed blocks for the held-out split. The headroom map and the rule tables are single runs and carry no interval.
- Result files used by the paper: `results/` (map, audit, oracle check), `extra/out*`, `extra/audit_fix/`, `extra/zipmix/`, `extra/curves16/`.
- Learner runs take minutes each on CPU; the full 16-seed grid was run with up to ~150 parallel single-thread jobs.
