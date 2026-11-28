"""DQN and PPO agents for slice allocation.

Both operate on the 15-dim observation and the discrete (weights x discipline) action
space of SixGSliceEnv. Networks are small, so the simulator -- pure NumPy on CPU -- is
the bottleneck; `--device` is exposed so the CPU/GPU trade-off can be measured instead
of assumed (see results/gpu_benchmark.csv).
"""
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from collections import deque

torch.set_num_threads(min(8,torch.get_num_threads()))   # 224-core host: avoid oversubscription

def mlp(i,o,h=128):
    return nn.Sequential(nn.Linear(i,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,o))

def set_seed(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# ---------------------------------------------------------------- DQN
class DQNAgent:
    name='DQN'
    def __init__(self,obs,acts,device='cpu',lr=1e-3,gamma=0.95,seed=42):
        set_seed(seed); self.dev=torch.device(device); self.acts=acts; self.gamma=gamma
        self.q=mlp(obs,acts).to(self.dev); self.t=mlp(obs,acts).to(self.dev)
        self.t.load_state_dict(self.q.state_dict())
        self.opt=torch.optim.Adam(self.q.parameters(),lr=lr)
        self.buf=deque(maxlen=100_000); self.rng=np.random.default_rng(seed)

    def act(self,o,eps=0.0):
        if self.rng.random()<eps: return int(self.rng.integers(0,self.acts))
        with torch.no_grad():
            return int(self.q(torch.as_tensor(o,device=self.dev).float().unsqueeze(0)).argmax(1))

    def learn(self,bs=256):
        if len(self.buf)<bs: return None
        idx=self.rng.integers(0,len(self.buf),bs)
        s,a,r,n,d=zip(*[self.buf[i] for i in idx])
        s=torch.as_tensor(np.array(s),device=self.dev).float(); n=torch.as_tensor(np.array(n),device=self.dev).float()
        a=torch.as_tensor(np.array(a),device=self.dev).long(); r=torch.as_tensor(np.array(r),device=self.dev).float()
        d=torch.as_tensor(np.array(d),device=self.dev).float()
        q=self.q(s).gather(1,a[:,None]).squeeze(1)
        with torch.no_grad():                      # double DQN target
            na=self.q(n).argmax(1,keepdim=True)
            tq=r+self.gamma*(1-d)*self.t(n).gather(1,na).squeeze(1)
        loss=F.smooth_l1_loss(q,tq)
        self.opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(),10); self.opt.step()
        return float(loss.detach())

    def policy(self):
        return lambda o,env: self.act(o,0.0)

def train_dqn(env,episodes=300,device='cpu',eps0=1.0,eps1=0.05,seed=42,target_every=200,log=None,lr=1e-3,gamma=0.95):
    ag=DQNAgent(env.obs_dim,env.n_actions,device=device,lr=lr,gamma=gamma,seed=seed)
    env.rng=np.random.default_rng(seed)
    hist=[]; gstep=0; t0=time.time()
    decay=(eps1/eps0)**(1/max(1,episodes*0.7))
    eps=eps0
    for ep in range(episodes):
        o=env.reset(); R=0.0; n=0; acc={}
        while True:
            a=ag.act(o,eps); o2,r,done,info=env.step(a)
            ag.buf.append((o,a,r,o2,float(done))); ag.learn(); gstep+=1
            if gstep%target_every==0: ag.t.load_state_dict(ag.q.state_dict())
            for k in ('throughput_mbps','sla_violation_rate','latency_ms','fairness','utilization','energy_eff_mbps_per_w'):
                acc[k]=acc.get(k,0.0)+info[k]
            o=o2; R+=r; n+=1
            if done: break
        eps=max(eps1,eps*decay)
        hist.append({'episode':ep+1,'reward':R/n,'epsilon':eps,**{k:v/n for k,v in acc.items()}})
        if log and (ep+1)%log==0: print(f'  DQN ep {ep+1:4d} reward {R/n:.4f} eps {eps:.3f}')
    return ag,hist,time.time()-t0

# ---------------------------------------------------------------- PPO
class ActorCritic(nn.Module):
    def __init__(self,obs,acts,h=128):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(obs,h),nn.Tanh(),nn.Linear(h,h),nn.Tanh())
        self.pi=nn.Linear(h,acts); self.v=nn.Linear(h,1)
    def forward(self,x):
        z=self.body(x); return self.pi(z), self.v(z).squeeze(-1)

class PPOAgent:
    name='PPO'
    def __init__(self,obs,acts,device='cpu',lr=3e-4,seed=42):
        set_seed(seed); self.dev=torch.device(device)
        self.net=ActorCritic(obs,acts).to(self.dev)
        self.opt=torch.optim.Adam(self.net.parameters(),lr=lr)
    def act(self,o,greedy=False):
        with torch.no_grad():
            lg,v=self.net(torch.as_tensor(o,device=self.dev).float().unsqueeze(0))
            if greedy: return int(lg.argmax(1)),0.0,float(v)
            dist=torch.distributions.Categorical(logits=lg); a=dist.sample()
            return int(a),float(dist.log_prob(a)),float(v)
    def policy(self):
        return lambda o,env: self.act(o,greedy=True)[0]

def train_ppo(env,iterations=60,horizon=512,device='cpu',seed=42,clip=0.2,epochs=4,
              gamma=0.95,lam=0.95,ent=0.01,log=None,lr=3e-4):
    ag=PPOAgent(env.obs_dim,env.n_actions,device=device,lr=lr,seed=seed)
    env.rng=np.random.default_rng(seed); o=env.reset()
    hist=[]; t0=time.time()
    for it in range(iterations):
        S,A,LP,V,R,D=[],[],[],[],[],[]; eps_r=[]; cur=0.0; n=0; acc={}
        for _ in range(horizon):
            a,lp,v=ag.act(o); o2,r,done,info=env.step(a)
            S.append(o);A.append(a);LP.append(lp);V.append(v);R.append(r);D.append(float(done))
            for k in ('throughput_mbps','sla_violation_rate','latency_ms','fairness','utilization','energy_eff_mbps_per_w'):
                acc[k]=acc.get(k,0.0)+info[k]
            cur+=r; n+=1; o=env.reset() if done else o2
            if done: eps_r.append(cur/n); cur=0.0; n=0
        with torch.no_grad():
            _,lastv=ag.net(torch.as_tensor(o,device=ag.dev).float().unsqueeze(0)); lastv=float(lastv)
        adv=np.zeros(len(R),dtype=np.float32); gae=0.0
        for i in reversed(range(len(R))):
            nv=lastv if i==len(R)-1 else V[i+1]
            delta=R[i]+gamma*(1-D[i])*nv-V[i]
            gae=delta+gamma*lam*(1-D[i])*gae; adv[i]=gae
        ret=adv+np.array(V,dtype=np.float32)
        adv=(adv-adv.mean())/(adv.std()+1e-8)
        s=torch.as_tensor(np.array(S),device=ag.dev).float(); a=torch.as_tensor(A,device=ag.dev).long()
        lp0=torch.as_tensor(LP,device=ag.dev).float(); ad=torch.as_tensor(adv,device=ag.dev)
        rt=torch.as_tensor(ret,device=ag.dev).float()
        for _ in range(epochs):
            lg,v=ag.net(s); dist=torch.distributions.Categorical(logits=lg)
            ratio=(dist.log_prob(a)-lp0).exp()
            pl=-torch.min(ratio*ad,ratio.clamp(1-clip,1+clip)*ad).mean()
            loss=pl+0.5*F.mse_loss(v,rt)-ent*dist.entropy().mean()
            ag.opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(ag.net.parameters(),1.0); ag.opt.step()
        hist.append({'iteration':it+1,'reward':float(np.mean(eps_r)) if eps_r else float(np.mean(R)),
                     **{k:v/horizon for k,v in acc.items()}})
        if log and (it+1)%log==0: print(f'  PPO it {it+1:3d} reward {hist[-1]["reward"]:.4f}')
    return ag,hist,time.time()-t0
