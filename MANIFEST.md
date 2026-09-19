# AI-Native 6G — archive contents

Artificial Intelligence-Native 6G Networks: Intelligent Resource Management,
Network Orchestration and Open Research Challenges.

## Start here

| If you want to… | Read / run |
|---|---|
| Understand what the project does | `README.md`, then `PROJECT_WORKFLOW.md` |
| See every result | `results/RESULTS.md` (Tables 0–7, generated from the CSVs) |
| Read the final report | `report/FINAL_REPORT.pdf` (9 pp) or `report/FINAL_REPORT.html` |
| Present at the viva | `presentation/AI_Native_6G_viva.pptx` (14 slides, speaker notes on every slide) |
| Submit a proposal | `proposal/AI_Native_6G_Research_Proposal.docx` (8 pp) / `.pdf` |
| Read the paper (conference) | `paper/main.pdf` (IEEE, 6 pp) · `paper/main.docx` · `paper/main_full.pdf` (9 pp) |
| Read the paper (journal scope) | `paper_journal/main.pdf` (IEEE journal, 8 pp, 16 sections, 26 refs) · `main.docx` |
| Run the dashboard | `./run_dashboard.sh` → http://localhost:8501 |
| Reproduce everything | `./run.sh` (dataset → training → experiments → figures → report → tests) |
| Check the audit | `FINAL_PROJECT_AUDIT.md` |
| Present it | dashboard page 14, or `presentation_assets/` + `screenshots/` |

## Layout

```
src/                  project code
  data.py             dataset loading (real Zenodo 5G trace)
  models.py           TemporalTransformer demand forecaster
  rl_env.py           ORIGINAL single-user env (kept for the Table 1 baseline)
  config.py           configs/*.yaml loader
  sixg/               the contended formulation
    slices.py         data-derived eMBB/URLLC/mMTC mapping + SLA targets
    env.py            capacity-constrained multi-slice simulator (112 actions)
    continuous.py     unrestricted per-user allocation + oracle bounds
    policies.py       heuristics, grid optimum, per-step oracle
    agents.py         Double DQN, PPO            agents_cont.py  continuous PPO
    tracking.py       experiment registry        viz.py          figure style
  ainative6g/         RIS / ISAC / semantic / federated proxies (labelled as such)

scripts/              original pipeline: download, audit, prepare, train, evaluate
experiments/          run_all.py, run_continuous.py, make_figures/diagrams/report,
                      make_baseline_results.py, reproduce_original_forecast.py,
                      make_screenshots.py
dashboard/            Streamlit control centre
  app.py              entrypoint (navigation only)
  backend/            wraps the real project code; capabilities.py = provenance registry
  components/         KPI cards, charts, topology view, controls
  views/              the 15 page modules  ** NOT "pages/" — reserved by Streamlit **
paper/                main.tex/.pdf/.docx, main_full.*, refs.bib, make_tables.py,
                      make_paper_figures.py, make_docx_src.py, build.sh
paper_journal/        16-section journal-scope paper with a scope-audit table marking
                      every requested technology as implemented / proxy / not implemented
report/               FINAL_REPORT.html + FINAL_REPORT.pdf (the project report)
presentation/         AI_Native_6G_viva.pptx + make_deck.py + qa_deck.py (14-slide viva deck)
proposal/             AI_Native_6G_Research_Proposal.docx/.pdf + make_proposal.py
tests/                124 tests (pytest)
results/              23 CSVs + RESULTS.md + experiment_summary.csv (provenance)
figures/              11 publication figures      screenshots/  15 dashboard captures
presentation_assets/  6 architecture/flow diagrams
data/                 raw (real Zenodo trace) + processed (blocked split)
models/               forecaster + DQN/PPO checkpoints
configs/              config.yaml, full_6g.yaml   (both are read by the code)
```

## Headline results

- A demand- and channel-aware heuristic is within **0.81%** of the per-step oracle;
  DQN (0.6135) and PPO (0.5546) score **below** it, though the same DQN beats
  round-robin by **31%**. The oracle bound is what makes that visible.
- Removing the action-space restriction entirely adds only **0.312%** over 960 slots;
  1.48M objective evaluations of an adversarial search improve on the best discrete
  allocation on 19% of slots by a mean of **0.166%**.
- The original chronological split made the forecaster score **R² = −0.245 / −1.376**,
  worse than persistence; a rotating blocked split restores **+0.953 / +0.938**.
- GPU measured **no faster** than CPU for this workload (28.5 s vs 28.3 s).

## Honesty notes

Demands, latencies and signal levels are real rows from the Zenodo trace
(DOI 10.5281/zenodo.21625252). Capacity, power, latency inflation and SLA targets are
modelling parameters defined in this work. Packet loss, CPU/memory allocation,
edge/cloud tiers, VNF placement, routing and spectral efficiency in b/s/Hz are **not
modelled** and are never reported as numbers. All results are simulation results, not
testbed measurements.

The paper's author block was inferred from the project account and is flagged
`VERIFY BEFORE SUBMISSION` in `paper/main.tex`; add co-authors before submitting.
