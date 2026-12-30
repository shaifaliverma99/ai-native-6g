# Phase 2 final report

## Re-verified (Part A)
Audit, headroom map, oracle check, rule tables, floor ablation and three tuned-DQN runs reproduce Phase 1 byte for byte
(see `PART_A_REPORT.md`). Not rerun: other cells, PPO, DQN seeds 45-57, held-out split, retune seeds, zip mixes.
Phase 2's disjoint-seed base runs agree with Phase 1 headroom: kappa=1 original 10.5% (Phase 1: 10.3%), kappa=inf 28.0% (28.0%).

## Phase 1 vs Phase 2 (base setting, headroom to the 112-action oracle)
| Mix | Original rule P1 / P2 | Repaired rule P1 / P2 | New in Phase 2 |
|---|---|---|---|
| real order | 0.81 / 0.65 | 0.68 / 0.46 | 18 settings, intervals |
| kappa=1 | 10.3 / 10.5 | 0.75 / 0.79 | 17 changes, 3x3 grid, 4 reward weights |
| kappa=inf | 28.0 / 28.0 | 1.06 / 1.06 | hidden headroom 1.06%, up to 7.8% without borrowing |
Improved: stress-tested the main claim (holds in 78 + 12 conditions). Did not improve: continuous PPO is 0.045-0.119 reward
below the repaired rule (0/8 seeds beat it); the claim that the oracle is near-tight fails without borrowing.

## New results
Experiment 1: original rule 8.9-34.9% below oracle when slices compete; repaired rule at most 3.1%; repaired beats original
in all 54 + 27 (3x3, 24 new) + 12 conditions. Experiment 2: hidden headroom 0.1-1.2% normally, 2.5% (kappa=1) and 7.8% (kappa=inf)
with borrowing off. Experiment 3: continuous PPO far below the rules.

## Checks (Part C.4)
Seeds disjoint between tuning, evaluation and training; rule selection on tuning seeds only; bound contains all 112 actions so
hidden headroom >= 0 (minimum observed 0.0). PPO was not tuned (unfair against tuned rules), so its result is weak evidence.
The bound uses privileged information.

## [BLOCKED] / not done
- Second per-user trace: none available; needs a source from you.
- Demo/dashboard: not updated. The existing dashboard shows Phase 1 only; Phase 2 additions are not wired in.
- Word copy of the paper: not produced.
- Tuned continuous PPO, longer training, joint variation of all assumptions: not run.

## Slides outline
1. Question: do simple rules still match learners when assumptions change? 2. Setup (trace, mixes, oracle, rules).
3. Starvation example. 4. Robustness grid figure. 5. Combined changes and reward weights. 6. Is the oracle tight? (hidden headroom).
7. Continuous PPO result and why it is weak evidence. 8. Limits and next steps.

## Likely questions (honest answers)
1. Is this real-network evidence? No, trace-driven simulation on one augmented dataset.
2. Is the oracle optimal? No: it is the best of 112 actions; the unrestricted search beats it by 0.1-7.8%, and that search is itself only best-found.
3. Why did continuous PPO fail? Not established. It was untuned, trained at most 1,500 iterations, and still improving; we did not test longer runs.
4. Are the rules tuned fairly? Variants chosen on separate tuning seeds, but a small variant set; a better rule may exist.
5. Why trust 10 seeds? Intervals are coarse; paired comparisons and consistency over 90 conditions support the ordering, not exact sizes.
6. Does the rounding flaw matter on the real trace? Hardly: 0.2-1.5% gaps, intervals overlap at base.
7. Are the parameters realistic? They are assumptions, varied but not calibrated to an operator.
8. Why not compare DQN again? Out of scope for this study; discrete learners are not evaluated here.

## What you must verify
- Venue page size/limit/blind review (names, emails in the PDF); AI-use disclosure rules.
- Citation details: Koo et al. pages, Mnih and Schulman entries not re-checked; Farreras dataset not used here.
- Statement that code and result files accompany the final version: needs an actual repository or archive link.
- Dataset column description and licence of the Zenodo record.
- That the paper's claim "limited literature search" matches what you did; the novelty comparison rests on a small set of works.
