"""Draw the architecture / flow diagrams into presentation_assets/.
These are diagrams of what the code actually does; box labels name real modules."""
import sys, pathlib
ROOT=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import os; os.chdir(ROOT)
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from src.sixg.viz import style, SERIES, INK, INK2, GRID

style(); A=pathlib.Path('presentation_assets'); A.mkdir(exist_ok=True)

def canvas(w=12,h=7.5):
    fig,ax=plt.subplots(figsize=(w,h)); ax.set_xlim(0,100); ax.set_ylim(0,100)
    ax.axis('off'); ax.grid(False); return fig,ax

def box(ax,x,y,w,h,text,color=SERIES[0],fs=10,fc=None,bold=True):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.6,rounding_size=2',
                 linewidth=1.6,edgecolor=color,facecolor=fc or '#ffffff',zorder=2))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,color=INK,zorder=3,
            fontweight='bold' if bold else 'normal',linespacing=1.45)

def arrow(ax,x1,y1,x2,y2,color=INK2,style='-|>',lw=1.5,rad=0.0):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle=style,mutation_scale=14,
                 linewidth=lw,color=color,zorder=1,
                 connectionstyle=f'arc3,rad={rad}'))

def title(ax,t,sub=''):
    ax.text(50,97,t,ha='center',fontsize=15,fontweight='bold',color=INK)
    if sub: ax.text(50,92.5,sub,ha='center',fontsize=10,color=INK2)

# 1 architecture
def arch():
    fig,ax=canvas()
    title(ax,'AI-Native 6G Resource Intelligence Framework','boxes name the modules that implement each layer')
    box(ax,30,82,40,7,'6G APPLICATIONS\neMBB / URLLC / mMTC traffic (Zenodo 5G trace)',SERIES[3],10)
    box(ax,25,66,50,9,'INTELLIGENT AI CONTROL LAYER',SERIES[0],11,'#eef5fd')
    box(ax,12,50,23,9,'Resource Management\nsrc/sixg/policies.py\ndemand + channel aware',SERIES[0],8.6)
    box(ax,38,50,23,9,'Slice Orchestration\nsrc/sixg/env.py\nweights x discipline',SERIES[2],8.6)
    box(ax,64,50,23,9,'Learned Control\nsrc/sixg/agents.py\nDQN / PPO',SERIES[1],8.6)
    box(ax,20,34,60,9,'6G NETWORK LAYER (simulated)   src/sixg/env.py\ncapacity constraint | SNR-based efficiency | latency & power models',INK2,9.5,'#f6f6f4')
    for x,t in [(14,'RAN\n(users, SNR)'),(41,'Edge\n(slice queues)'),(68,'Cloud\n(orchestrator)')]:
        box(ax,x,20,18,8,t,INK2,9,'#ffffff',bold=False)
    box(ax,28,5,44,8,'NETWORK METRICS  throughput / latency / SLA /\nenergy / fairness / utilization',SERIES[2],9.5,'#eefaf5')
    arrow(ax,50,82,50,75); arrow(ax,50,66,50,59.5)
    for x in (23.5,49.5,75.5): arrow(ax,50,66,x,59.2,rad=0.06)
    for x in (23.5,49.5,75.5): arrow(ax,x,50,50,43.3,rad=-0.06)
    arrow(ax,50,34,50,28); arrow(ax,50,20,50,13)
    arrow(ax,28,9,4,9,rad=0); arrow(ax,4,9,4,70.5,rad=0); arrow(ax,4,70.5,25,70.5)
    ax.text(6.4,32,'AI FEEDBACK LOOP',rotation=90,va='center',fontsize=9,fontweight='bold',color=SERIES[1])
    fig.savefig(A/'01_architecture.png',dpi=220); plt.close(fig); print('  01_architecture.png')

# 2 resource-management flow
def rm_flow():
    fig,ax=canvas(12,6.5)
    title(ax,'Intelligent Resource Management Flow')
    steps=[('Read slot\nK users from trace',SERIES[0]),('Estimate channel\ne_k = log2(1+SNR)/ref',SERIES[0]),
           ('Compute need\nb_need = d_k / e_k',SERIES[2]),('Split capacity\nby slice weights w',SERIES[2]),
           ('Intra-slice discipline\nPropFair / MaxCI / ...',SERIES[1]),('Bounded overbooking\n<= 1.5x own share',SERIES[1]),
           ('Measure\nthr / lat / SLA / energy',SERIES[3])]
    x=2.5
    for i,(t,c) in enumerate(steps):
        box(ax,x,42,11.8,17,t,c,8.6)
        if i<len(steps)-1: arrow(ax,x+11.8,50.5,x+13.4,50.5)
        x+=13.4
    box(ax,30,14,40,12,'Constraint:  sum_k b_k <= C      and      b_slice <= overbook x w_slice x C',INK2,9.5,'#f6f6f4')
    arrow(ax,50,42,50,26)
    fig.savefig(A/'02_resource_management_flow.png',dpi=220); plt.close(fig); print('  02_resource_management_flow.png')

# 3 orchestration flow
def orch_flow():
    fig,ax=canvas(11,7)
    title(ax,'AI Network Orchestration Flow')
    box(ax,33,84,34,9,'Observe slice state\ndemand share, SNR, prior unmet',SERIES[0],9.5)
    box(ax,33,66,34,9,'Select capacity split w\n+ intra-slice discipline',SERIES[2],9.5)
    for i,(n,c) in enumerate(zip(['eMBB\n50 ms / 80% rate','URLLC\n10 ms / 95% rate','mMTC\n200 ms / 50% rate'],SERIES)):
        box(ax,4+i*33,45,28,10,n,c,9.5)
        arrow(ax,50,66,18+i*33,55.3,rad=0.05)
    box(ax,30,26,40,10,'Evaluate per-slice SLA compliance\nand re-plan next epoch',SERIES[1],9.5)
    for i in range(3): arrow(ax,18+i*33,45,50,36.3,rad=-0.05)
    arrow(ax,30,31,8,31); arrow(ax,8,31,8,88.5); arrow(ax,8,88.5,33,88.5)
    ax.text(9.5,60,'closed loop',rotation=90,va='center',fontsize=9,fontweight='bold',color=SERIES[1])
    fig.savefig(A/'03_orchestration_flow.png',dpi=220); plt.close(fig); print('  03_orchestration_flow.png')

# 4 feedback loop
def loop():
    fig,ax=canvas(9,8.6)
    title(ax,'AI-Native Closed-Loop Control')
    import numpy as np
    steps=['Network state','Data collection','AI prediction /\ndecision','Resource\nallocation',
           'Network\nperformance','Feedback','Model update']
    n=len(steps); R=33
    for i,s in enumerate(steps):
        th=np.pi/2-2*np.pi*i/n
        x,y=50+R*np.cos(th),52+R*np.sin(th)*0.92
        box(ax,x-11,y-6,22,12,s,SERIES[i%4],9)
    for i in range(n):
        t1=np.pi/2-2*np.pi*i/n; t2=np.pi/2-2*np.pi*(i+1)/n
        x1,y1=50+R*0.74*np.cos(t1),52+R*0.74*np.sin(t1)*0.92
        x2,y2=50+R*0.74*np.cos(t2),52+R*0.74*np.sin(t2)*0.92
        arrow(ax,x1,y1,x2,y2,color=INK2,rad=-0.22)
    box(ax,36,45,28,13,'AI CONTROLLER\nsrc/sixg/policies.py\nsrc/sixg/agents.py',INK2,9,'#f6f6f4')
    fig.savefig(A/'04_feedback_loop.png',dpi=220); plt.close(fig); print('  04_feedback_loop.png')

# 5 topology
def topo():
    fig,ax=canvas(11,6.8)
    title(ax,'Network Topology (as simulated)','one cell, finite capacity C, three slices, K concurrent users')
    box(ax,38,82,24,9,'CORE / CLOUD\norchestrator',INK2,10)
    for i,(n,x) in enumerate(zip(['EDGE  eMBB','EDGE  URLLC','EDGE  mMTC'],[6,38,70])):
        box(ax,x,55,24,9,n,SERIES[i],9.5)
        arrow(ax,50,82,x+12,64.3,rad=0.05)
        for j in range(5):
            ux=x+2.6+j*4.6
            ax.plot([x+12,ux],[55,32],color=GRID,lw=1,zorder=0)
            ax.add_patch(plt.Circle((ux,30),1.7,color=SERIES[i],zorder=3))
        ax.text(x+12,22,'UEs',ha='center',fontsize=9,color=INK2)
    box(ax,26,6,48,9,'Shared cell capacity C  (default 0.6 x mean offered demand)',SERIES[2],9.5,'#eefaf5')
    fig.savefig(A/'05_topology.png',dpi=220); plt.close(fig); print('  05_topology.png')

# 6 model architecture
def models():
    fig,ax=canvas(12,6.2)
    title(ax,'Model Architectures')
    ax.text(25,84,'Demand forecaster  (src/models.py)',ha='center',fontsize=11,fontweight='bold',color=SERIES[0])
    for i,(t,y) in enumerate([('window of 12 slots x 20 features',68),('Linear -> d_model 128',56),
                              ('TransformerEncoder x3, 8 heads, GELU',44),('LayerNorm + MLP head',32),
                              ('next-slot demand (Mbps)',20)]):
        box(ax,5,y,40,9,t,SERIES[0],9)
        if y>20: arrow(ax,25,y,25,y-3.2)
    ax.text(75,84,'Control agents  (src/sixg/agents.py)',ha='center',fontsize=11,fontweight='bold',color=SERIES[1])
    for i,(t,y) in enumerate([('observation, 15 dims',68),('MLP 128-128',56),
                              ('DQN: Q(s,a) over 112 actions\nPPO: policy + value heads',42),
                              ('action = slice weights x discipline',26)]):
        box(ax,55,y,40,11 if i==2 else 9,t,SERIES[1],9)
        if y>26: arrow(ax,75,y,75,y-3.2)
    fig.savefig(A/'06_model_architecture.png',dpi=220); plt.close(fig); print('  06_model_architecture.png')

if __name__=='__main__':
    for f in [arch,rm_flow,orch_flow,loop,topo,models]:
        try: f()
        except Exception as e: print('  FAILED',f.__name__,type(e).__name__,e)
