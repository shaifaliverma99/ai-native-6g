import os,pathlib as _pl; os.chdir(_pl.Path(__file__).resolve().parents[1])  # all relative paths are project-root relative
import pathlib,sys,pandas as pd,torch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]));from src.data import load_primary
from src.rl_env import ResourceEnv
from scripts.train_dqn import Q

def run(env,policy):
 s=env.reset();tot=lat=eff=0;n=0
 while True:
  a=policy(s);s,r,d,info=env.step(a);tot+=r;lat+=info['latency']
  # demand of the row just consumed; clamping the DENOMINATOR at 1 Mbps (as before)
  # scored sub-1-Mbps users against 1 instead of their real demand.
  req=float(env.a[min(env.i-1,len(env.a)-1),0])
  eff+=min(info['alloc'],req)/max(req,1e-9) if req>0 else 1.0
  n+=1
  if d:return tot/n,lat/n,eff/n

def main():
 df=load_primary();
 base=run(ResourceEnv(df),lambda s:2); heur=run(ResourceEnv(df),lambda s:3)
 q=Q();q.load_state_dict(torch.load('models/dqn.pt',map_location='cpu'));learn=run(ResourceEnv(df),lambda s:int(q(torch.tensor(s).float().unsqueeze(0)).argmax(1)))
 out=pd.DataFrame([['Static',*base],['Heuristic',*heur],['DQN',*learn]],columns=['method','reward','latency','efficiency']);pathlib.Path('results').mkdir(exist_ok=True);out.to_csv('results/baseline_comparison.csv',index=False);print(out)
 out.to_json('results/experiment_report.json',orient='records',indent=2)
if __name__=='__main__':main()
