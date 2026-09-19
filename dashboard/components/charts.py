"""Plotly chart builders.

Palette is the project's validated categorical palette, used in slot order. Charts
never use two y-axes: multi-measure comparisons are separate panels or normalised.
Single-measure category charts are ONE series (one hue, direct labels, no legend).
"""
import numpy as np, pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

S=['#2a78d6','#eb6834','#1baf7a','#eda100']
INK='#0b0b0b'; INK2='#52514e'; SURF='#fcfcfb'; GRID='#e3e2df'

def _lay(fig,h=340,ylab='',xlab='',legend=True,title=None):
    fig.update_layout(height=h,paper_bgcolor=SURF,plot_bgcolor=SURF,
                      font=dict(color=INK,size=12),margin=dict(l=8,r=8,t=44 if title else 28,b=8),
                      showlegend=legend,legend=dict(orientation='h',y=1.12,x=0),
                      yaxis_title=ylab,xaxis_title=xlab,title=title,hovermode='x unified')
    fig.update_xaxes(gridcolor=GRID,zeroline=False); fig.update_yaxes(gridcolor=GRID,zeroline=False)
    return fig

def ranking(labels,values,xlab='',fmt='{:,.2f}',highlight=None,h=None):
    """Horizontal single-series ranking with direct value labels."""
    cols=[S[0]]*len(values)
    if highlight:
        for i,l in enumerate(labels):
            if any(k.lower() in str(l).lower() for k in highlight): cols[i]=S[1]
    f=go.Figure(go.Bar(x=values,y=[str(l) for l in labels],orientation='h',marker_color=cols,
                       text=[fmt.format(v) for v in values],textposition='outside',
                       hovertemplate='%{y}: %{x:,.4f}<extra></extra>'))
    f.update_yaxes(autorange='reversed')
    return _lay(f,h or max(240,40*len(values)+90),'',xlab,legend=False)

def before_after(categories,before,after,before_label='Before',after_label='After AI',
                 ylab='',h=340,third=None,third_label='Oracle bound'):
    f=go.Figure()
    f.add_trace(go.Bar(x=categories,y=before,name=before_label,marker_color=S[0]))
    f.add_trace(go.Bar(x=categories,y=after,name=after_label,marker_color=S[2]))
    if third is not None:
        f.add_trace(go.Bar(x=categories,y=third,name=third_label,marker_color=S[1]))
    f.update_layout(barmode='group')
    return _lay(f,h,ylab)

def series(df,x,ys,ylab='',xlab='',h=320,names=None):
    f=go.Figure()
    for i,y in enumerate(ys):
        f.add_trace(go.Scatter(x=df[x],y=df[y],mode='lines',name=(names or ys)[i],
                               line=dict(color=S[i%len(S)],width=2)))
    return _lay(f,h,ylab,xlab,legend=len(ys)>1)

def cdf(named_values,xlab='',h=330):
    f=go.Figure()
    for i,(name,vals) in enumerate(named_values.items()):
        v=np.sort(np.asarray(vals,dtype=float)); y=np.arange(1,len(v)+1)/len(v)
        f.add_trace(go.Scatter(x=v,y=y,mode='lines',name=name,line=dict(color=S[i%len(S)],width=2)))
    return _lay(f,h,'P(X <= x)',xlab)

def stacked_allocation(users,ylab='Mbps',h=360):
    """Per-user demand vs allocated vs served, grouped (not stacked: they overlap)."""
    f=go.Figure()
    for i,(col,name) in enumerate([('demand_mbps','demand'),('allocated_mbps','allocated'),('served_mbps','served')]):
        f.add_trace(go.Bar(x=users['user'].astype(str),y=users[col],name=name,marker_color=S[i]))
    f.update_layout(barmode='group')
    return _lay(f,h,ylab,'user')

def slice_shares(per_slice,h=330):
    d=pd.DataFrame(per_slice)
    f=go.Figure()
    for i,(col,name) in enumerate([('demand_mbps','demand'),('assigned_mbps','assigned capacity'),('served_mbps','served')]):
        if col in d: f.add_trace(go.Bar(x=d['slice'],y=d[col],name=name,marker_color=S[i]))
    f.update_layout(barmode='group')
    return _lay(f,h,'Mbps','slice')

def panels(specs,h=300):
    """One panel per measure -- the alternative to a dual-axis chart."""
    n=len(specs)
    f=make_subplots(rows=1,cols=n,subplot_titles=[s['title'] for s in specs])
    for i,s in enumerate(specs,1):
        f.add_trace(go.Bar(x=s['x'],y=s['y'],marker_color=s.get('colors',S[0]),showlegend=False),row=1,col=i)
    f.update_layout(height=h,paper_bgcolor=SURF,plot_bgcolor=SURF,font=dict(color=INK,size=11),
                    margin=dict(l=8,r=8,t=48,b=8))
    f.update_xaxes(gridcolor=GRID); f.update_yaxes(gridcolor=GRID)
    return f

def scatter_pred(df,h=340):
    f=go.Figure()
    f.add_trace(go.Scatter(x=df.actual_mbps,y=df.predicted_mbps,mode='markers',
                           marker=dict(size=6,color=S[0],opacity=.6),name='prediction',
                           hovertemplate='actual %{x:,.0f}<br>predicted %{y:,.0f}<extra></extra>'))
    lo=float(min(df.actual_mbps.min(),df.predicted_mbps.min())); hi=float(max(df.actual_mbps.max(),df.predicted_mbps.max()))
    f.add_trace(go.Scatter(x=[lo,hi],y=[lo,hi],mode='lines',name='perfect',
                           line=dict(color=INK2,dash='dash',width=1.5)))
    return _lay(f,h,'predicted (Mbps)','actual (Mbps)')
