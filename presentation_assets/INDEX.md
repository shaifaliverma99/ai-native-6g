# Presentation assets

Diagrams are drawn by `python experiments/make_diagrams.py`; performance graphs by
`python experiments/make_figures.py` (into `../figures/`). Both read only real results.

| # | Asset | File | Source |
|---|---|---|---|
| 1 | AI-native 6G architecture | `01_architecture.png` | make_diagrams.py |
| 2 | Resource-management flow | `02_resource_management_flow.png` | make_diagrams.py |
| 3 | Network-orchestration flow | `03_orchestration_flow.png` | make_diagrams.py |
| 4 | AI feedback loop | `04_feedback_loop.png` | make_diagrams.py |
| 5 | Network topology | `05_topology.png` | make_diagrams.py |
| 6 | Model architectures | `06_model_architecture.png` | make_diagrams.py |
| 7 | Performance graphs | `../figures/fig1..fig11*.png` | make_figures.py ← results/*.csv |
| 8 | Baseline comparison | `../figures/fig2,3,4,5,6*.png` | results/table3_baselines.csv |
| 9 | Before / after optimization | `../figures/fig8_baseline_vs_proposed.png` | results/table3_baselines.csv |
| 10 | Dashboard screenshots | `../screenshots/page01..page15_*.png` | experiments/make_screenshots.py |

## Dashboard screenshots

All 15 pages are captured in `../screenshots/` as full-page PNGs, taken from the running
app with a headless Chromium:

```bash
./run_dashboard.sh &                                  # start the app
python experiments/make_screenshots.py                # all 15 pages
python experiments/make_screenshots.py --pages 1,10   # just these
```

The script waits for Streamlit to finish its script run before capturing, so no page is
photographed mid-render. Requires `playwright` plus a browser
(`python -m playwright install chromium` and the GTK/ATK system libraries).

The pages are additionally verified by `tests/test_dashboard.py`, which executes every
page, clicks `RUN AI OPTIMIZATION` and `AUTO ORCHESTRATE`, steps through all 10
presentation slides, and asserts each page renders at least three real elements.
