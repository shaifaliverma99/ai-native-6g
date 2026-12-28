# Audit round 2: problems, decisions, change log, verification

Paper: `main.tex` (IEEEtran conference, A4, 10 pt, 6 pages with references). No reviewer comments were supplied, so there is no response letter.
Venue, deadline and review mode (single or double blind) were not supplied; see "Blocked".

## 1. Problems found (fresh scan of the current paper)

| ID | Problem | Location | Category | Severity | Evidence |
|---|---|---|---|---|---|
| P1 | Reward function and weights not defined; "need" undefined; observation vector not listed | Sec. III-D | Method clarity | Major | text said only "blends throughput, QoS..."; weights live in `src/sixg/env.py` |
| P2 | Causal claim "the cause is the rule" not isolated; text admitted it | Sec. V-C | Experimental design | Major | repair changes rounding and floor together |
| P3 | $\epsilon_t$ undefined in the mixing formula | Sec. III-C | Method clarity | Minor | |
| P4 | "(partial)" draft marker in a heading | Sec. V-G | Writing | Minor | |
| P5 | Table I headed "Common practice" with no survey behind it | Table I | Claims | Minor | search was limited, as the text says |
| P6 | Doherty et al. described as having "no data audit" | Sec. II | Claims / references | Minor | their traffic is synthetic (checked on arXiv 2502.12804); they audit no trace |
| P7 | "Every headroom number ... is a lower bound" covers conditions never tested | Sec. V-J, conclusion | Claims | Major | oracle check ran in 3 mixed conditions plus the real trace |
| P8 | "near-optimal only when repaired" stated without scope | Conclusion | Claims | Minor | simulator result only |
| P9 | "Code in the project repository" with no location, seeds or commands | Data and code | Reproducibility | Major | |
| P10 | Table V cell 19.6 (true 19.55) | Table V | Numbers | Minor | `ext_base_1_0.9.csv` |
| P11 | DQN gain "0.4% to 0.8%": on the 16-seed evaluation it is 0.37% to 0.75% | abstract, Sec. V-H, conclusion | Numbers | Minor | `out2/final_*` minus repaired-rule reward |
| P12 | SLA wording "within 4.2 points of the oracle in all 30 conditions" misleading: the 4.2 is where the repaired rule is *better* than the oracle | Sec. V-C | Claims | Minor | `mux_map_summary.csv`; worst case above the oracle is 3.8 |
| P13 | "within 0.0011 of the oracle" at 0.5x load; actual 0.0007 | Sec. V-H | Numbers | Minor | `load_summary.csv` |
| P14 | "all three rules lose 2.5% or less" is 2.55% for one rule | Sec. V-G | Numbers | Minor | `mux_info.csv` |
| P15 | "What the DQN learned" and the row-split test do not say which conditions they cover | Sec. V-I, V-H | Clarity | Minor | 3 conditions each |
| P16 | Abstract "findings hold under five reward weightings" stronger than the evidence | abstract | Claims | Minor | rules: yes; DQN: 15 of 16 pairs, one tie |
| P17 | "gain is zero" and "does not beat it" worded more strongly than the estimates | Sec. V-H, zip paragraph | Claims | Minor | +0.0001 with 4 of 8 seeds; -0.0003 with 0 of 8 seeds |
| P18 | Single-split classifier "side check" with no tuning: weak evidence, used page space | Sec. V-G | Experimental design / cut | Minor | "one split, no tuning" |
| P19 | Transitions such as "Now we turn to...", "Finally, we ask..." read as filler | several | Writing | Minor | |
| P20 | Table V and Word copy: extra column needed widths | Word file | Format | Minor | wrapped header |

Problems from round 1 (provenance wording, split labelling, reproduction sentence, Table VII seed count, intervals, regime parameters, extra baselines, weight sensitivity, Doherty citation, DOIs) were fixed earlier and re-verified below.

## 2. Decisions and change log

| ID | Before -> After | Option / why |
|---|---|---|
| P1 | prose list -> explicit formula $R=0.35T+0.25Q+0.15F+0.10E-0.10L-0.05W$ with each term defined; the 15 inputs listed; "need" defined as demand / mean spectral efficiency | (c) matched to `env.py`; each term checked against the code |
| P2 | "did not isolate" -> new run `audit_fix/ablation.py`: original rounding plus only the floor. Headroom 0.69 / 0.81 / 1.06 / 1.10 vs repaired 0.68 / 0.75 / 1.06 / 1.10 (max difference 0.055). New column in Table V | (b) feasible, large credibility gain |
| P3 | added "where $\epsilon_t$ is a fresh Dirichlet draw" | (c) |
| P4 | removed "(partial)" | (c) |
| P5 | "Common practice" -> "Typical of work we read" | (c) |
| P6 | "has no data audit" -> "uses synthetic traffic, so it does not audit a trace" | (c)/(e), checked on the arXiv abstract and HTML |
| P7, P8 | scoped to "in these conditions" / "in our simulator" | (c) |
| P9 | added repository location, branch, `REPRODUCE.md` (versions, seeds, commands) | (c)/(d) |
| P10-P14 | 19.5; 0.4% to 0.7%; SLA sentence split into 3.8 above / 4.2 below; 0.0007; "about 2.5%" | (a) numbers corrected to result files |
| P15, P16, P17 | conditions named; abstract says "the rule results hold"; "no detectable gain"; "falls slightly below" | (c) |
| P18 | classifier side check deleted | (f) low value, made room for P1 and P2 |
| P19 | transitions removed or simplified | (c) |
| P20 | Word table widths set | (c) |

Not fixed, with reasons:
- A second per-user trace: none public that I could obtain. The paper says so (limit 6). The independent dataset supplies slice mixes only.
- The repaired rule and the extra rules are still the authors' own (limit 1). A truly independent baseline needs outside work.
- Related-work gaps (recent slicing surveys): the candidates were not verified, so none were added.
- Koo et al. page numbers; Mnih and Schulman entries were not re-checked.
- Learner experiments under other weights cover four conditions, not all 30.

## 3. Verification

An independent read-only recomputation (separate agent, no retraining) traced the numbers in Secs. IV-VII, the abstract and the conclusion to result files. It found no wrong number. It reported the rounding and wording items P10-P17, all now fixed. Items it could not check from result files: limit (7) (training-seed streams), the one-line crash fix, and the exact split of `load_summary.csv`.
Unit tests: 135 passed, 3 skipped (`extra/audit_fix/pytest.log`), `tests/test_paper_docx.py` passes on the rebuilt paper.
Build: 6 pages, no undefined references, no overfull boxes. The Word copy is 7 pages (Word lays text out differently).

## 4. Remaining scan on the corrected paper

- Single dataset, simulated; the repaired rule is the authors'. Both stated as limits.
- The map and rule tables have no intervals (stated).
- The independent-dataset experiment tests mixes only; the dataset identity and licence still need the authors' check.
- Venue-specific rules unknown.

## 5. Readiness and mock review

Verdict: **Ready after minor fixes** (the items in the checklist below).

Strengths: a clear, checkable negative-result message; a trace audit; a fair, tuned learner comparison with disclosed seeds and intervals; an ablation that isolates the cause; all numbers traceable.
Weaknesses: one simulated setting and one trace; the authors wrote the repair and the strongest baselines; the DQN margin is small (0.4% to 0.7%) and its practical value is not shown; no radio-layer detail.
Questions a reviewer would ask: does the floor effect survive a second per-user trace? Would a standard weighted-fair scheduler used in practice behave like the repaired rule? What is the cost of the oracle gap in operator terms (SLA penalties)?
Score (the authors' own estimate, not a prediction): weak accept for a workshop or regional conference; borderline for a selective venue because of the single dataset.

## 6. Checklist for the authors before upload

1. Confirm the venue: page size (A4 or US Letter), page limit, and whether review is double blind. If blind, remove names, affiliations, emails and the repository URL.
2. Check whether the venue requires an AI-assistance disclosure.
3. Verify the `slicing-simulations.zip` identity against Farreras et al. (Data in Brief 55, 110738) and its licence (CC BY or CC BY-NC).
4. Check Koo et al. pages, and optionally add recent slicing surveys you have verified yourself.
5. Run the IEEE PDF eXpress check, if the venue uses it; fonts are already embedded.
6. Copyright form, registration and deadline.
