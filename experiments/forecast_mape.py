"""Percentage-error metrics for the demand forecaster (MAPE, sMAPE, WAPE).

Loads models/forecaster.pt (the checkpoint behind results/forecast_metrics.csv) and recomputes
predictions on the held-out splits; writes results/forecast_mape.csv. MAPE divides by the true
demand, so near-zero demand rows dominate it; we therefore report MAPE only above a demand
floor (and how many rows that drops), plus sMAPE and WAPE, which do not blow up.
    python experiments/forecast_mape.py
"""
import sys, pathlib, joblib, numpy as np, pandas as pd, torch
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'scripts'))
import os; os.chdir(ROOT)
from src.models import TemporalTransformer
from src.config import get as cfg
from train_forecaster import W, predict
from torch.utils.data import DataLoader
F = cfg('forecast'); meta = joblib.load('data/processed/preprocess.joblib'); cols = meta['cols']; scale = meta['target_scale']; mean = meta['target_mean']
ck = torch.load('models/forecaster.pt', map_location='cpu')
m = TemporalTransformer(len(cols), d_model=F.get('d_model', 128), nhead=F.get('nhead', 8), layers=F.get('layers', 3), dropout=F.get('dropout', .15), positional=True)
m.load_state_dict(ck['state']); m.eval()
ti = cols.index('required'); FLOORS_MBPS = [1, 10, 100]; rows = []
for name in ('val', 'test'):
    ds = W(pd.read_csv(f'data/processed/{name}.csv'), cols, F.get('window', 12)); dl = DataLoader(ds, 512)
    y, p = predict(m, dl, torch.device('cpu')); base = ds.x[:, -1, ti].numpy()
    ym, pm, bm = y*scale+mean, p*scale+mean, base*scale+mean   # un-standardise to Mbps
    for model, pr in (('transformer', pm), ('persistence', bm)):
        r = {'split': name, 'model': model, 'n': len(ym),
             'wape_pct': 100*np.abs(ym-pr).sum()/np.abs(ym).sum(),
             'smape_pct': 100*np.mean(2*np.abs(ym-pr)/np.maximum(np.abs(ym)+np.abs(pr), 1e-9))}
        for fl in FLOORS_MBPS:
            k = ym >= fl; r[f'mape_pct_floor{fl}'] = 100*np.mean(np.abs(ym[k]-pr[k])/ym[k]); r[f'rows_kept_floor{fl}_pct'] = 100*k.mean()
        r['mape_pct_all'] = 100*np.mean(np.abs(ym-pr)/np.maximum(np.abs(ym), 1e-9))
        r['median_ape_pct'] = 100*np.median(np.abs(ym-pr)/np.maximum(np.abs(ym), 1e-9)); rows.append(r)
    print(name, 'demand Mbps quantiles 1/5/25/50/75/99%:', np.percentile(ym, [1, 5, 25, 50, 75, 99]).round(1))
out = pd.DataFrame(rows); out.to_csv('results/forecast_mape.csv', index=False); pd.set_option('display.width', 250); print(out.round(2).T)
