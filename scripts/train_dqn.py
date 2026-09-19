import os,pathlib as _pl; os.chdir(_pl.Path(__file__).resolve().parents[1])  # all relative paths are project-root relative
import argparse,pathlib,sys,random,collections,numpy as np,torch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]));from src.data import load_primary
from src.config import get as cfg
from src.rl_env import ResourceEnv
class Q(torch.nn.Module):
 def __init__(self): super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(3,128),torch.nn.ReLU(),torch.nn.Linear(128,128),torch.nn.ReLU(),torch.nn.Linear(128,6))
 def forward(self,x):return self.net(x)
def main():
 R=cfg('rl'); SEED=cfg(None).get('seed',42)   # defaults from configs/config.yaml
 p=argparse.ArgumentParser();p.add_argument('--episodes',type=int,default=R.get('episodes',300));a=p.parse_args()
 random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');df=load_primary()
 env=ResourceEnv(df,random_start=True,horizon=R.get('max_steps',100),seed=SEED)
 q=Q().to(dev);t=Q().to(dev);t.load_state_dict(q.state_dict())
 opt=torch.optim.AdamW(q.parameters(),lr=R.get('lr',5e-4));buf=collections.deque(maxlen=R.get('replay_size',50000))
 gamma=R.get('gamma',.97);eps=R.get('epsilon_start',1.);BS=R.get('batch_size',512)
 EPS_END=R.get('epsilon_end',.05);EPS_DECAY=R.get('epsilon_decay',.995);STEPS=R.get('max_steps',100)
 def train():
  if len(buf)<BS:return
  b=random.sample(buf,BS);s,a,r,n,d=map(np.array,zip(*b));s=torch.tensor(s,dtype=torch.float32,device=dev);n=torch.tensor(n,dtype=torch.float32,device=dev);a=torch.tensor(a,dtype=torch.long,device=dev);r=torch.tensor(r,dtype=torch.float32,device=dev);d=torch.tensor(d,dtype=torch.float32,device=dev)
  pred=q(s).gather(1,a[:,None]).squeeze(); nxt=t(n).max(1).values.detach(); loss=torch.nn.functional.smooth_l1_loss(pred,r+gamma*(1-d)*nxt);opt.zero_grad();loss.backward();opt.step()
 for ep in range(a.episodes):
  s=env.reset();total=0
  for _ in range(STEPS):
   if random.random()<eps: act=random.randrange(6)
   else:
    with torch.no_grad(): act=int(q(torch.tensor(s,device=dev).unsqueeze(0)).argmax(1))
   ns,r,d,_=env.step(act);buf.append((s,act,r,ns,d));s=ns;total+=r;train()
   if d:break
  eps=max(EPS_END,eps*EPS_DECAY)
  if (ep+1)%10==0:t.load_state_dict(q.state_dict());print(ep+1,total,eps)
 pathlib.Path('models').mkdir(exist_ok=True);torch.save(q.state_dict(),'models/dqn.pt')
if __name__=='__main__':main()
