"""Network controls. Controls for quantities the project does not model are rendered
as disabled with the reason, so the UI never implies a capability that is absent."""
import streamlit as st
from dashboard.backend.capabilities import explain

MODELLED_HELP={
 'users':'Concurrent users per decision epoch (trace rows drawn per slot).',
 'load':'Multiplies the real demands from the trace.',
 'capacity_ratio':'Cell capacity as a multiple of mean offered demand.',
 'overbook':'How much of another slice\'s unused capacity a slice may borrow.',
 'steps':'Decision epochs per episode.',
 'episodes':'Episodes averaged per evaluation.',
 'seed':'Random seed controlling episode start positions.',
 'observable':'reactive = current demand visible; blind = must commit before traffic arrives.',
}

def network_controls(key='ctl',inline=False,show_advanced=True):
    box=st.container() if inline else st.sidebar
    with box:
        st.markdown('**Network configuration**')
        c=st.columns(3) if inline else [st,st,st]
        users=c[0].slider('Number of users',10,400,20,10,key=f'{key}_u',help=MODELLED_HELP['users'])
        load=c[1].slider('Traffic load factor',0.5,3.0,1.0,0.1,key=f'{key}_l',help=MODELLED_HELP['load'])
        cap=c[2].slider('Capacity ratio (C / mean demand)',0.2,1.5,0.6,0.05,key=f'{key}_c',
                        help=MODELLED_HELP['capacity_ratio'])
        cfg=dict(users=users,load_factor=load,capacity_ratio=cap)
        if show_advanced:
            with st.expander('Advanced',expanded=False):
                cfg['overbook']=st.slider('Slice overbooking limit',1.0,2.5,1.5,0.1,key=f'{key}_o',
                                          help=MODELLED_HELP['overbook'])
                cfg['steps']=st.slider('Decision epochs per episode',8,128,64,8,key=f'{key}_s',
                                       help=MODELLED_HELP['steps'])
                cfg['observable']=st.selectbox('Observability',['reactive','blind'],key=f'{key}_ob',
                                               help=MODELLED_HELP['observable'])
                cfg['channel_aware']=st.checkbox('Channel-aware (SNR affects efficiency)',True,key=f'{key}_ch')
        st.caption('Network slices: **3 (eMBB / URLLC / mMTC)** — fixed by the data-derived '
                   'Application_Type mapping, not a free parameter.')
        with st.expander('Controls requested but not modelled',expanded=False):
            for m in ['cpu_allocation','memory_allocation','edge_capacity','cloud_capacity','energy_budget','n_slices_variable']:
                st.markdown(f"- **{m}** — {explain(m)}")
    return cfg

def episodes_seed(key='es',inline=True,default_ep=6):
    box=st.container() if inline else st.sidebar
    with box:
        c=st.columns(2)
        ep=c[0].slider('Evaluation episodes',1,20,default_ep,1,key=f'{key}_ep',
                       help=MODELLED_HELP['episodes'])
        sd=c[1].number_input('Seed',0,9999,0,1,key=f'{key}_sd',help=MODELLED_HELP['seed'])
    return int(ep),int(sd)
