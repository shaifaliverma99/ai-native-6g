import math
import torch
from torch import nn

class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding.

    BUGFIX: the encoder previously received no positional signal, so self-attention
    treated the input window as an unordered bag of timesteps -- permuting the context
    changed the prediction by ~2e-7 (float noise). A model named "temporal" could not
    distinguish lag 1 from lag 11. Registered non-persistently so checkpoints saved
    before this fix still load.
    """
    def __init__(self,d_model,max_len=512):
        super().__init__()
        pe=torch.zeros(max_len,d_model)
        pos=torch.arange(max_len,dtype=torch.float).unsqueeze(1)
        div=torch.exp(torch.arange(0,d_model,2,dtype=torch.float)*(-math.log(10000.0)/d_model))
        pe[:,0::2]=torch.sin(pos*div); pe[:,1::2]=torch.cos(pos*div)
        self.register_buffer('pe',pe.unsqueeze(0),persistent=False)
    def forward(self,x): return x+self.pe[:,:x.size(1)]

class TemporalTransformer(nn.Module):
    def __init__(self,in_dim,d_model=128,nhead=8,layers=3,dropout=.15,positional=True):
        super().__init__(); self.proj=nn.Linear(in_dim,d_model)
        self.pos=PositionalEncoding(d_model) if positional else nn.Identity()
        enc=nn.TransformerEncoderLayer(d_model,nhead,dim_feedforward=d_model*4,dropout=dropout,batch_first=True,activation='gelu')
        self.enc=nn.TransformerEncoder(enc,layers); self.norm=nn.LayerNorm(d_model)
        self.head=nn.Sequential(nn.Linear(d_model,d_model),nn.GELU(),nn.Dropout(dropout),nn.Linear(d_model,1))
    def forward(self,x): return self.head(self.norm(self.enc(self.pos(self.proj(x)))[:,-1])).squeeze(-1)
