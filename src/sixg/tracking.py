"""Experiment registry. Every run appends one row to results/experiment_summary.csv
with its id, algorithm, full config, seed, metrics, checkpoint and git commit, so any
number in the report can be traced back to the run that produced it."""
import csv, json, subprocess, time, pathlib, uuid
import pandas as pd

SUMMARY=pathlib.Path('results/experiment_summary.csv')

def git_commit():
    try: return subprocess.run(['git','rev-parse','--short','HEAD'],capture_output=True,text=True,timeout=10).stdout.strip() or 'n/a'
    except Exception: return 'n/a'

def log(algorithm,config,metrics,seed=None,checkpoint='',stage='',notes=''):
    """Append one run to results/experiment_summary.csv.

    Appends with csv.DictWriter rather than pd.concat: concatenating a one-row frame
    whose optional columns (e.g. `seed` for heuristics) are all-NA raises a pandas
    FutureWarning about dtype inference and is slated to change behaviour. Appending
    also avoids rewriting the whole file on every run.
    """
    row={'experiment_id':uuid.uuid4().hex[:10],'timestamp':time.strftime('%Y-%m-%dT%H:%M:%S'),
         'stage':stage,'algorithm':algorithm,'seed':seed,'checkpoint':checkpoint,
         'git_commit':git_commit(),'config':json.dumps(config,sort_keys=True),'notes':notes,
         **{k:v for k,v in metrics.items()}}
    SUMMARY.parent.mkdir(parents=True,exist_ok=True)
    existed=SUMMARY.exists()
    old_cols=list(pd.read_csv(SUMMARY,nrows=0).columns) if existed else []
    cols=list(dict.fromkeys(old_cols+list(row)))
    if existed and cols!=old_cols:
        # a new metric appeared: widen the existing file once, then append as usual
        pd.read_csv(SUMMARY).reindex(columns=cols).to_csv(SUMMARY,index=False)
    with open(SUMMARY,'a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore')
        if not existed: w.writeheader()
        w.writerow({c:row.get(c,'') for c in cols})
    return row['experiment_id']
