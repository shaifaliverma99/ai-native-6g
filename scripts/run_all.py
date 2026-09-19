import os,pathlib as _pl; os.chdir(_pl.Path(__file__).resolve().parents[1])  # all relative paths are project-root relative
import subprocess,sys
steps=[[sys.executable,'scripts/download_datasets.py','--dataset','zenodo'],[sys.executable,'scripts/audit_dataset.py'],[sys.executable,'scripts/prepare_data.py'],[sys.executable,'scripts/train_forecaster.py'],[sys.executable,'scripts/train_dqn.py'],[sys.executable,'scripts/evaluate.py']]
for s in steps: subprocess.run(s,check=True)
print('PIPELINE COMPLETE')
