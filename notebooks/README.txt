Notebook option: convert the scripts into cells with:
python -m pip install -r requirements-b200.txt
%run scripts/download_datasets.py --dataset zenodo
%run scripts/audit_dataset.py
%run scripts/prepare_data.py
%run scripts/train_forecaster.py --epochs 15 --batch-size 256
%run scripts/train_dqn.py --episodes 300
%run scripts/evaluate.py
