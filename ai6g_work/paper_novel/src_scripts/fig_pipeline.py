import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
P='/workspace/shaifali/ai6g_work/paper_novel/latex/figures/'
fig,ax=plt.subplots(figsize=(7.4,2.3)); ax.set_xlim(0,100); ax.set_ylim(0,28); ax.axis('off')
def box(x,y,w,h,t,fc='#f3f6fb',ec='#257de0',fs=6.3):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1.2',fc=fc,ec=ec,lw=1.2)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color='#222')
def arr(x1,y1,x2,y2,c='#444',st='-|>',ls='-'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle=st,mutation_scale=9,color=c,lw=1.1,ls=ls))
box(1,10,15,9,'Dataset rows\n15,760 records\n(3 classes)')
box(21,10,17,9,'Mix generator\nDirichlet($\\kappa$),\npersistence $\\varphi$,\nregimes')
box(43,10,15,9,'Epoch\n$K{=}20$ users\n(demand, SNR)')
box(63,15,17,9,'Controller\nheuristics · DQN · PPO',ec='#f47230')
box(63,3,17,8,'Oracle: best of\n112 actions',ec='#222')
box(85,10,14,9,'Allocator\n+ reward',fs=6.3)
arr(16.3,14.5,20.7,14.5); arr(38.3,14.5,42.7,14.5); arr(58.3,16.5,62.7,19); arr(58.3,12.5,62.7,8); arr(80.3,19,84.7,16.5); arr(80.3,7,84.7,12.5,c='#222',ls='--')
ax.text(81.2,24.3,'action: 28 weight vectors × 4 disciplines',fontsize=6.6,ha='center',color='#555')
ax.text(50,0.2,'observation (15-dim) → controller;   reward feedback → learners',fontsize=6.6,ha='center',color='#555')
fig.savefig(P+'fig_pipeline.png',dpi=300,bbox_inches='tight')
