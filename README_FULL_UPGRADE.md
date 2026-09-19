# AI-Native 6G — Full Upgrade

## Quick start on NVIDIA B200
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-b200.txt
python scripts/run_full_6g_framework.py
```

For the real-data core pipeline:
```bash
python scripts/download_datasets.py --dataset zenodo
python scripts/audit_dataset.py
python scripts/prepare_data.py
python scripts/train_forecaster.py --epochs 15 --batch-size 256
python scripts/train_dqn.py --episodes 300
python scripts/evaluate.py
```

Notebook:
`notebooks/AI_Native_6G_FULL_B200.ipynb`

## Upgrade modules
1. Temporal Transformer demand forecasting
2. DQN resource allocation
3. Network slicing
4. Multi-agent orchestration
5. Digital twin
6. RIS optimization proxy
7. ISAC abstraction
8. Semantic communication proxy
9. Federated learning utility
10. B200 GPU execution

The RIS/ISAC/semantic modules are intentionally labelled as abstractions. For publication-grade physical-layer claims, connect them to ns-3/5G-LENA, O-RAN or another validated simulator and report measured results.
