# Writing guide: A Fair Test of Simple Rules and Learning for 6G Slice Scheduling

How to use this: for each section, close the paper, read the "What the section must do" and "Facts you must be able to state", then write the section in your own words. Send me your draft and I will check it for accuracy, clarity and missing points. All numbers below come from the stored results and the current paper.

Rules for yourselves: write what you understand, keep every number exactly as listed, cite each reference once where you first use it, and add an AI-use statement in the acknowledgments if AI helped with any text.

---

## Abstract (150-200 words, no citations, spell out DQN and PPO)
**Must do:** say the problem, what you did, the main results, the main limit.
**Facts:**
- A simple demand-proportional rule is within 0.81% of the per-step oracle on the public trace.
- 98.9% of the trace's scheduling steps have only one active slice.
- With mixing, the original rule is 4.3% to 40.7% below the oracle; cause: it rounds small shares to zero.
- One-line repair: every active slice gets at least 1/6; gap at most 1.54% in all mixed conditions.
- A wider search beats the 112-action oracle by 0.9% to 1.4% on average.
- Tuned DQN (discount 0) beats the repaired rule by 0.4% to 0.8% in four of five conditions; PPO does not.
- All results are from simulation.
**Ask yourself:** can a reader tell the one-sentence answer to "is a simple rule enough?"

## I. Introduction
**Must do:** explain slicing and the scheduler's job, why DRL papers exist, why a good result on one trace may mislead, your three contributions, what you do NOT claim.
**Facts:** URLLC / eMBB / mMTC; the oracle tries all allowed actions and keeps the best; 0.81% on the stored trace; contributions = (1) trace audit, (2) controlled mixing that keeps users real, (3) gap map over six mixes and five loads with the cause traced to the rule; no new learning algorithm; novelty is "to our knowledge", search was limited.
**Citations here:** survey (Hurtado Sanchez et al.), Koo et al., the Zenodo dataset.

## II. Related Work
**Must do:** group earlier work by what it tells the reader, then say how your focus differs.
**Groups:** DRL for slicing (survey, Koo, DeepCog); learners you use (DQN, PPO); test-case choice (Smith-Miles); evaluation care (Henderson, Agarwal, Dulac-Arnold); learned systems elsewhere (Pensieve, Decima, the Puffer study); predict-then-optimize (Elmachtoub and Grigas, Wilder et al.).
**Must say honestly:** Table I "common practice" is your reading of papers you found, not a claim about every paper.

## III. Problem and Method
**Must do:** let a reader rebuild the setup.
**Facts:** one cell, 3 slices, epoch = 20 users, episode = 64 epochs; 112 actions = 28 weight vectors on a 1/6 grid x 4 disciplines; reward terms; no mobility, queues or interference; headroom H = 100(R_oracle / R_policy - 1); Dirichlet mix with kappa and persistence phi; 15 observation numbers; Jain's index; controllers: round-robin, original rule (weight 0 below 1/12 demand), repaired rule (at least 1/6 per active slice; written AFTER the failure), DQN, PPO.

## IV. Experimental Setup
**Facts:** 30 conditions = 6 mixes x 5 loads (0.5x to 3x); 5 evaluation seeds x 10 paired episodes; 95% bootstrap intervals; oracle runs on the same epochs (paired gaps); rule variants chosen on separate tuning seeds; blind mode with persistence phi; unit tests 135 passed / 3 skipped; one crashed oracle-check stage fixed (a number passed where a vector was needed).

## V. Results (one short paragraph per subsection)
1. **Audit:** 779 of 788 epochs single-slice, entropy 0.006.
2. **Headroom map:** original rule 0.81% real at 1x; 4.3% to 40.7% mixed; 4.6 / 10.3 / 28.0% at 1x for kappa 0.3 / 1 / inf.
3. **Cause:** SLA violations 56% (original) vs 27% (oracle) at kappa = inf; repaired within 3 points. Say you did not isolate causes one by one.
4. **Repair:** at most 1.54%, mean 0.84%; real trace 0.68% at 1x, 3.7% at 3x (unexplained).
5. **Load:** original peaks 40.7% at 3x; repaired 0.00% to 1.54%; your guess about why, marked as untested.
6. **Blind mode (Table V):** previous-demand rule loses 28.9 / 3.8 / 1.0 / 2.4% across phi; best fixed action only 2.2 / 0.3 / 0.1 / 0.5%; at kappa 10 all rules lose 2.5% or less.
7. **Learning:** default DQN below the repaired rule everywhere; PPO: 62 of 86 runs equal a single fixed action, none beat the repaired rule; tuned DQN gains +0.0028 to +0.0057 (0.4% to 0.8%), closes 53% to 87% of the gap; regime mix ties (-0.0002); the per-condition re-tuning changed no verdict.
8. **What the DQN learned:** gains only in epochs where demand exceeds capacity (38% to 66% of epochs); a two-setting rule closes 40% to 76% (DQN 53% to 87%); the rule was written after looking at the DQN, so it is explanatory, not an independent baseline.
9. **Oracle tightness:** real trace 0.0%; mixed: structured search 0.9% to 1.4% (up to 7.8%), targeted 2.0% to 3.1% (up to 9.7%); repaired rule 2.7% to 3.0% below the best allocation found; so every headroom number is a lower bound.

## VI. Discussion and Limitations
**Must do:** say what the results mean, what they do not show, and what could make you wrong.
**Limits to state (all true):** repair written after the failure; oracle is one-step, needs a model, knows only 112 actions; synthetic mix, simulation only; one cell, no queues/mobility/interference; small tuning grid; no supervised upper bound; one data set; limited literature search; the data set's source traces are not named.

## VII. Conclusion (about 120 words)
**Must do:** repeat the answer, not new results: the trace hides competition (98.9%); the original rule falls up to 40.7% below the oracle; the repair brings it to at most 1.54%; learning adds only 0.4% to 0.8%; the oracle itself is loose, so true gaps are larger.

---

## Self-check before sending me a draft
- Can I explain every number without looking at this sheet?
- Did I say "to our knowledge" and not "first"?
- Did I mark guesses as guesses (the load explanation, the phi = 0.99 rise)?
- Is each citation used once, at its first mention?
- Did I add the AI-use statement if AI helped with any text?
