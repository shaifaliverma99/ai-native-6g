import os,pathlib as _pl; os.chdir(_pl.Path(__file__).resolve().parents[1])  # all relative paths are project-root relative
import argparse, pathlib, sys, joblib, numpy as np, pandas as pd, torch
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from src.models import TemporalTransformer
from src.config import get as cfg

class W(Dataset):
 """Windows built strictly inside one contiguous block, so no sample mixes
 rows that prepare_data.py assigned to different splits."""
 def __init__(self,df,cols,w=12):
  xs=[];ys=[]
  for _,g in df.groupby('block',sort=True):
   a=g[cols].values.astype('float32'); y=g['required'].values.astype('float32')
   for i in range(w,len(a)): xs.append(a[i-w:i]);ys.append(y[i])
  self.x=torch.tensor(np.asarray(xs));self.y=torch.tensor(np.asarray(ys))
 def __len__(self): return len(self.y)
 def __getitem__(self,i): return self.x[i],self.y[i]

def predict(m,dl,dev):
 m.eval();pred=[];yy=[]
 with torch.no_grad():
  for x,y in dl: pred.extend(m(x.to(dev)).float().cpu().numpy());yy.extend(y.numpy())
 return np.asarray(yy),np.asarray(pred)

def score(y,p,scale):
 mae=mean_absolute_error(y,p); rmse=float(np.sqrt(mean_squared_error(y,p)))
 # MAE/RMSE are reported in Mbps too; R2 is scale-invariant.
 return {'mae':float(mae),'rmse':rmse,'r2':float(r2_score(y,p)),
         'mae_mbps':float(mae*scale),'rmse_mbps':rmse*scale}

def main():
 F=cfg('forecast')            # defaults come from configs/config.yaml
 p=argparse.ArgumentParser()
 p.add_argument('--epochs',type=int,default=F.get('epochs',15))
 p.add_argument('--batch-size',type=int,default=F.get('batch_size',256))
 p.add_argument('--window',type=int,default=F.get('window',12))
 p.add_argument('--no-positional',action='store_true',help='ablate the positional encoding')
 p.add_argument('--tag',default='',help='suffix for the metrics/checkpoint filenames')
 a=p.parse_args()
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('device',dev,torch.cuda.get_device_name(0) if dev.type=='cuda' else '')
 meta=joblib.load('data/processed/preprocess.joblib'); cols=meta['cols']; scale=meta['target_scale']
 tr,va,te=[pd.read_csv(f'data/processed/{n}.csv') for n in ['train','val','test']]
 ds=[W(x,cols,a.window) for x in [tr,va,te]]; print('windows train/val/test',[len(x) for x in ds])
 dl=[DataLoader(x,a.batch_size,shuffle=i==0,num_workers=4,pin_memory=dev.type=='cuda') for i,x in enumerate(ds)]
 m=TemporalTransformer(len(cols),d_model=F.get('d_model',128),nhead=F.get('nhead',8),layers=F.get('layers',3),dropout=F.get('dropout',.15),positional=not a.no_positional).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=F.get('lr',5e-4),weight_decay=1e-4); loss=torch.nn.HuberLoss(); best=float('inf')
 pathlib.Path('models').mkdir(exist_ok=True)
 for ep in range(a.epochs):
  m.train()
  for x,y in dl[0]:
   x,y=x.to(dev,non_blocking=True),y.to(dev,non_blocking=True);opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16,enabled=dev.type=='cuda'): z=m(x); l=loss(z,y)
   l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  y,pr=predict(m,dl[1],dev); s=score(y,pr,scale)
  print(f"epoch {ep+1:3d}  val mae {s['mae']:.4f}  rmse {s['rmse']:.4f}  r2 {s['r2']:+.4f}")
  if s['mae']<best: best=s['mae']; torch.save({'state':m.state_dict(),'cols':cols,'epoch':ep+1},f'models/forecaster{a.tag}.pt')

 # Report the selected checkpoint against naive persistence on both held-out splits.
 m.load_state_dict(torch.load(f'models/forecaster{a.tag}.pt',map_location=dev)['state'])
 ti=cols.index('required'); rows=[]
 for name,d,loader in [('val',ds[1],dl[1]),('test',ds[2],dl[2])]:
  y,pr=predict(m,loader,dev)
  rows.append({'split':name,'model':'transformer',**score(y,pr,scale)})
  base=d.x[:,-1,ti].numpy()   # last observed demand in the window
  rows.append({'split':name,'model':'persistence',**score(d.y.numpy(),base,scale)})
 out=pd.DataFrame(rows); pathlib.Path('results').mkdir(exist_ok=True); out.to_csv(f'results/forecast_metrics{a.tag}.csv',index=False)
 out['positional']=not a.no_positional
 print();print(out.to_string(index=False))
if __name__=='__main__':main()
