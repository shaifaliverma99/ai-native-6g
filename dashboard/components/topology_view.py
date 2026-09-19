"""Interactive topology rendering from backend/topology.build()."""
import plotly.graph_objects as go
from src.sixg.slices import SLICES

S=['#2a78d6','#eb6834','#1baf7a']; INK='#0b0b0b'; INK2='#52514e'; SURF='#fcfcfb'; GRID='#e3e2df'

def render(topo,h=520):
    nodes={n['id']:n for n in topo['nodes']}
    f=go.Figure()
    for a,b,wt in topo['edges']:
        na,nb=nodes[a],nodes[b]
        f.add_trace(go.Scatter(x=[na['x'],nb['x']],y=[na['y'],nb['y']],mode='lines',
                               line=dict(color=GRID,width=max(0.6,min(5.0,1+3*float(wt>0)))),
                               hoverinfo='skip',showlegend=False))
    core=[n for n in topo['nodes'] if n['kind']=='core']
    f.add_trace(go.Scatter(x=[n['x'] for n in core],y=[n['y'] for n in core],mode='markers+text',
                           marker=dict(size=34,color=INK2,symbol='square'),
                           text=[n['label'] for n in core],textposition='top center',
                           hovertext=[n['hover'] for n in core],hoverinfo='text',showlegend=False))
    for i,s in enumerate(SLICES):
        sl=[n for n in topo['nodes'] if n['kind']=='slice' and n['id']==s]
        f.add_trace(go.Scatter(x=[n['x'] for n in sl],y=[n['y'] for n in sl],mode='markers+text',
                               marker=dict(size=26,color=S[i],symbol='diamond'),
                               text=[n['label'] for n in sl],textposition='top center',
                               hovertext=[n['hover'] for n in sl],hoverinfo='text',showlegend=False))
        ue=[n for n in topo['nodes'] if n['kind']=='ue' and n.get('slice')==s]
        if ue:
            mx=max(n['size'] for n in ue) or 1
            f.add_trace(go.Scatter(x=[n['x'] for n in ue],y=[n['y'] for n in ue],mode='markers',
                                   marker=dict(size=[6+16*(n['size']/mx) for n in ue],color=S[i],opacity=.85),
                                   hovertext=[n['hover'] for n in ue],hoverinfo='text',name=f'UEs {s}'))
    f.update_xaxes(visible=False); f.update_yaxes(visible=False)
    f.update_layout(height=h,paper_bgcolor=SURF,plot_bgcolor=SURF,font=dict(color=INK,size=12),
                    margin=dict(l=8,r=8,t=8,b=8),
                    legend=dict(orientation='h',y=-0.02,x=0))
    return f
