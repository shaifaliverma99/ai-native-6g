#!/usr/bin/env bash
# Reproduce the whole project end to end. Run from the project root.
set -euo pipefail
cd "$(dirname "$0")"

echo "== 1/7 dataset =="
python3 scripts/download_datasets.py --dataset zenodo
python3 scripts/audit_dataset.py

echo "== 2/7 preprocessing (rotating blocked split) =="
python3 scripts/prepare_data.py

echo "== 3/7 demand forecaster =="
python3 scripts/train_forecaster.py --epochs 15 --batch-size 256

echo "== 4/7 original baseline (Table 1) =="
python3 scripts/train_dqn.py --episodes 300
python3 scripts/evaluate.py

echo "== 5/7 full experimental programme =="
python3 experiments/run_all.py --stage all

echo "== 6/7 figures, diagrams, report =="
python3 experiments/make_figures.py
python3 experiments/make_diagrams.py
python3 experiments/make_report.py

echo "== 7/7 tests =="
python3 -m pytest tests -q

echo
echo "Done. Results: results/RESULTS.md | Figures: figures/ | Dashboard: streamlit run deployment/app.py"
