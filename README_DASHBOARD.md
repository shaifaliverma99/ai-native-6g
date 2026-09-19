# AI-NATIVE 6G NETWORK CONTROL CENTER — Dashboard Guide

**Intelligent Resource Management • Network Orchestration • AI-Driven Closed-Loop Optimization**

The dashboard is not a mock-up. Every page calls the project's real modules
(`src/sixg/env.py`, `src/sixg/policies.py`, `src/models.py`) through a thin backend in
`dashboard/backend/`. Quantities the project does not model are shown as
**UNAVAILABLE** with the reason, never filled with plausible numbers.

---

## 1. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-b200.txt -r requirements-dashboard.txt
```

## 2. Environment setup

Nothing else is required — the dashboard runs on CPU and uses the GPU only if one is
present and only for neural-network work. Optional environment variables:

| Variable | Effect |
|---|---|
| `PORT` | dashboard port (default 8501) |
| `PYTHON` | interpreter used by `run_dashboard.sh` |
| `SIXG_ALLOW_SYNTHETIC=1` | permit running on the synthetic extension; refused by default so synthetic rows can never be reported as the real trace |

## 3. Dataset setup

```bash
python scripts/download_datasets.py --dataset zenodo   # ~1.9 MB real 5G trace
python scripts/audit_dataset.py                        # schema + missing-value audit
```

`run_dashboard.sh` fetches the dataset automatically if it is absent.

## 4. Model setup

```bash
python scripts/prepare_data.py                                   # rotating blocked split
python scripts/train_forecaster.py --epochs 15 --batch-size 256  # ~12 s on GPU
```

Produces `models/forecaster.pt`. Optional RL checkpoints
(`models/dqn_*.pt`, `models/ppo_*.pt`) come from the `drl` experiment stage. The
dashboard **never trains on startup** — models and the dataset are loaded through
`@st.cache_resource`.

## 5. Running experiments

```bash
python experiments/run_all.py --stage all          # full programme (~45 min CPU)
python experiments/run_all.py --stage baselines ablation      # a subset
python experiments/make_figures.py                 # figures/
python experiments/make_report.py                  # results/RESULTS.md
python experiments/make_baseline_results.py        # BASELINE_RESULTS.json/.csv
```

Pages 9–12 read these tables. If a table is missing, the page says so and offers a
**RUN … STAGE** button rather than failing.

## 6. Starting the dashboard

```bash
./run_dashboard.sh
# or
streamlit run dashboard/app.py
```

Then open **http://localhost:8501**.

## 7. GPU configuration

The device is never hard-coded: `dashboard/backend/hardware.py` selects `cuda` when
`torch.cuda.is_available()` and reports GPU name, memory, CUDA version and compute
capability in the sidebar and on page 9.

**Measured on this project:** the GPU is *not* faster here — DQN training took 28.5 s on
an NVIDIA B200 (MIG) versus 28.3 s on CPU, and single-decision inference was 0.074 ms on
GPU versus 0.031 ms on CPU. The networks are small and the simulator is NumPy on CPU, so
the workload is deliberately **not** forced onto the GPU. See `results/gpu_benchmark.csv`.

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| "Dataset unavailable" on startup | `python scripts/download_datasets.py --dataset zenodo` |
| "Experiment has not been executed yet" | expected — press the RUN button on the page, or run the stage from the CLI |
| A page shows a traceback panel | only that page failed; the rest keeps working. The panel names the cause |
| `FileNotFoundError: only synthetic CSVs found` | the real trace is missing; re-download, or set `SIXG_ALLOW_SYNTHETIC=1` to proceed deliberately |
| Forecaster scatter plot missing | run `scripts/prepare_data.py` then `scripts/train_forecaster.py` |
| Port already in use | `PORT=8600 ./run_dashboard.sh` |
| Slow pages at 400 users | expected: cost grows with users; see page 11 for measured decision latency |
| `ModuleNotFoundError: streamlit` | `pip install -r requirements-dashboard.txt` |
| Sidebar lists `app`, `p01 executive`, … and clicking one shows a **blank page** | The page modules were in a folder named `pages/`, which Streamlit reserves for auto-discovered multipage navigation; it ran each module standalone and they render nothing on their own. Fixed by renaming to `dashboard/views/`. If you ever recreate a `dashboard/pages/` folder the blank pages come back — `tests/test_dashboard.py::test_no_reserved_pages_directory` guards it. |

## 9. Presentation instructions

For a 5–10 minute viva, use **page 14 · Presentation Demo**. It runs a fixed,
reproducible configuration (20 users, 1.5× load, seed 42) through eight steps:

1. Configure network → 2. Generate traffic → 3. Run baseline → 4. Run AI →
5. Optimize resources → 6. Orchestrate network → 7. Compare results → 8. Analyze performance

Each step executes real project code; the run is saved to
`results/dashboard_runs/<id>/` with `experiment_config.json`, `results.json` and
`results.csv`.

**Two things to say out loud, because examiners will ask:**

- On step 7, throughput and SLA improve markedly but **Jain fairness drops**. That is a
  genuine multi-objective trade-off — the channel-aware discipline favours users who
  convert capacity into throughput — not a bug.
- On step 8, the AI controller sits within ~1% of the **per-step oracle bound**. Because
  that bound was computed, the project can also state that **deep RL does not beat the
  heuristic** on this trace. Measured against round-robin alone, the same DQN would have
  looked like a +31% win. Quantifying achievable headroom before claiming a learning gain
  is the methodological contribution.

### Page map

| Page | Contents |
|---|---|
| 1 Executive Dashboard | network status, KPI cards, live telemetry, baseline vs AI |
| 2 Live 6G Simulation | controls + RUN BASELINE / AI / FULL / RESET, before-vs-after |
| 3 Resource Management | per-slice and per-user allocation, before/after AI, downloads |
| 4 Network Orchestration | slice registry, service admission, per-slice SLA status |
| 5 Network Topology | interactive logical topology from the real slot |
| 6 AI Controller | observed state, decision, objective weights, RL status |
| 7 AI Feedback Loop | nine-stage closed loop with the real values at each stage |
| 8 Performance Analysis | comparison table, panels, CDFs, time series |
| 9 AI / RL Training | DQN/PPO curves, forecaster accuracy, hardware benchmark |
| 10 Ablation Study | saved publication table + live ablation runner |
| 11 Robustness & Scalability | traffic regimes and 10–400 users |
| 12 Research Results | all tables, figures, ZIP bundle, limitations |
| 13 System Architecture | architecture and deployment diagrams |
| 14 Presentation Demo | the fixed 8-step viva sequence |
| 15 About the Research | problem, objectives, contributions, gap, future work |

## 9b. Directory layout (and one naming rule)

```
dashboard/
├── app.py          entrypoint: navigation + rendering only
├── backend/        all network logic, calls the real project modules
├── components/     KPI cards, charts, topology view, controls
└── views/          the 15 page modules (TITLE + render(df))
```

**`views/`, never `pages/`.** Streamlit treats a folder named `pages/` beside the
entrypoint as its own multipage router and executes each file standalone. These modules
only define `TITLE` and `render(df)`, so Streamlit rendered 15 empty pages next to the
app's real navigation. The name matters.

## 9c. Screenshots

```bash
python experiments/make_screenshots.py            # -> screenshots/page01..15_*.png
python experiments/make_screenshots.py --pages 1,14
```

Drives a headless Chromium against the running app and waits for Streamlit to settle
before each capture. Needs `python -m playwright install chromium` and the GTK/ATK
libraries (`libatk1.0-0t64 libatk-bridge2.0-0t64 libxcomposite1 libxdamage1 libxfixes3
libgbm1 libxkbcommon0 libasound2t64 libatspi2.0-0t64`), plus `fonts-noto-color-emoji`
for the title glyph.

## 10. Provenance labelling

Every value carries a badge:

| Badge | Meaning |
|---|---|
| REAL DATA | measured value from the Zenodo trace |
| SIMULATION | computed by `src/sixg/env.py` from a model defined in this work |
| EXPERIMENT | read from `results/*.csv` |
| HOST TELEMETRY | real measurement of this machine, not of the simulated network |
| UNAVAILABLE | not modelled by this project |

`dashboard/backend/capabilities.py` is the single source of truth. Anything unregistered
renders as `UNKNOWN`, so a metric cannot be added to a page without declaring where it
comes from.

**Not modelled, and therefore never shown as a number:** packet loss, CPU/memory
allocation, edge/cloud capacity tiers, VNF placement, routing, spectral efficiency in
b/s/Hz, mobility, interference, HARQ/coding, variable slice count, energy budget as a
constraint.
