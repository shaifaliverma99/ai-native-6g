"""PPO for per-user continuous allocation.

The policy is PERMUTATION-EQUIVARIANT: a shared MLP scores each user from its own
features, the scores become Dirichlet concentrations over the K users, and a sample from
that Dirichlet is the capacity share vector. Consequences that matter here:
  * one network works for ANY number of users (the discrete agent was tied to K),
  * the Dirichlet is the natural distribution on the simplex, so the sum-capacity
    constraint is satisfied by construction rather than by clipping,
  * the critic mean-pools user embeddings, so the value function is K-invariant too.
"""
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(min(8,torch.get_num_threads()))   # 224-core host: avoid oversubscription

def set_seed(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

class UserScorer(nn.Module):
    def __init__(self,feat,h=64):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(feat,h),nn.Tanh(),nn.Linear(h,h),nn.Tanh())
        self.score=nn.Linear(h,1)       # per-user logit -> Dirichlet concentration
        self.value=nn.Linear(h,1)       # pooled -> state value
    def forward(self,x):
        """x: (B,K,F) -> concentration (B,K), value (B,)"""
        z=self.trunk(x)
        alpha=F.softplus(self.score(z)).squeeze(-1)+1e-2
        v=self.value(z.mean(dim=1)).squeeze(-1)
        return alpha,v

class ContPPOAgent:
    name='PPO-continuous'
    def __init__(self,feat,device='cpu',lr=3e-4,seed=42):
        set_seed(seed); self.dev=torch.device(device)
        self.net=UserScorer(feat).to(self.dev)
        self.opt=torch.optim.Adam(self.net.parameters(),lr=lr)

    def act(self,obs,greedy=False):
        x=torch.as_tensor(np.asarray(obs),dtype=torch.float32,device=self.dev).unsqueeze(0)
        with torch.no_grad():
            a,v=self.net(x)
            if greedy:
                w=(a/a.sum(-1,keepdim=True)).squeeze(0).cpu().numpy()
                return w,0.0,float(v)
            dist=torch.distributions.Dirichlet(a)
            s=dist.sample()
            return s.squeeze(0).cpu().numpy(),float(dist.log_prob(s)),float(v)

    def policy(self):
        return lambda o,env: self.act(o,greedy=True)[0]

def train_cont_ppo(env,iterations=200,horizon=256,device='cpu',seed=42,clip=0.2,epochs=4,
                   gamma=0.95,lam=0.95,ent=1e-3,log=None):
    ag=ContPPOAgent(env.FEATURES,device=device,seed=seed)
    env.rng=np.random.default_rng(seed); o=env.reset()
    hist=[]; t0=time.time()
    for it in range(iterations):
        S,A,LP,V,R,D=[],[],[],[],[],[]; eps=[]; cur=0.0; n=0; acc={}
        for _ in range(horizon):
            w,lp,v=ag.act(o)
            o2,r,done,info=env.step(w)
            S.append(np.asarray(o)); A.append(w); LP.append(lp); V.append(v); R.append(r); D.append(float(done))
            for k in ('throughput_mbps','sla_violation_rate','latency_ms','fairness',
                      'utilization','energy_eff_mbps_per_w'):
                acc[k]=acc.get(k,0.0)+info[k]
            cur+=r; n+=1
            o=env.reset() if done else o2
            if done: eps.append(cur/n); cur=0.0; n=0
        with torch.no_grad():
            _,lastv=ag.net(torch.as_tensor(np.asarray(o),dtype=torch.float32,device=ag.dev).unsqueeze(0))
            lastv=float(lastv)
        adv=np.zeros(len(R),dtype=np.float32); gae=0.0
        for i in reversed(range(len(R))):
            nv=lastv if i==len(R)-1 else V[i+1]
            delta=R[i]+gamma*(1-D[i])*nv-V[i]
            gae=delta+gamma*lam*(1-D[i])*gae; adv[i]=gae
        ret=adv+np.array(V,dtype=np.float32)
        adv=(adv-adv.mean())/(adv.std()+1e-8)
        s=torch.as_tensor(np.asarray(S),dtype=torch.float32,device=ag.dev)
        a=torch.as_tensor(np.asarray(A),dtype=torch.float32,device=ag.dev)
        a=torch.clamp(a,1e-6,1.0); a=a/a.sum(-1,keepdim=True)     # Dirichlet support
        lp0=torch.as_tensor(LP,dtype=torch.float32,device=ag.dev)
        ad=torch.as_tensor(adv,device=ag.dev)
        rt=torch.as_tensor(ret,dtype=torch.float32,device=ag.dev)
        for _ in range(epochs):
            alpha,v=ag.net(s)
            dist=torch.distributions.Dirichlet(alpha)
            ratio=(dist.log_prob(a)-lp0).exp()
            pl=-torch.min(ratio*ad,ratio.clamp(1-clip,1+clip)*ad).mean()
            loss=pl+0.5*F.mse_loss(v,rt)-ent*dist.entropy().mean()
            ag.opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(ag.net.parameters(),1.0); ag.opt.step()
        hist.append({'iteration':it+1,'reward':float(np.mean(eps)) if eps else float(np.mean(R)),
                     **{k:v_/horizon for k,v_ in acc.items()}})
        if log and (it+1)%log==0: print(f'  contPPO it {it+1:4d} reward {hist[-1]["reward"]:.4f}',flush=True)
    return ag,hist,time.time()-t0
