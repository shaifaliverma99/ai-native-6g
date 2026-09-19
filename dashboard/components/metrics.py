"""KPI cards and provenance badges.

Every metric rendered carries a provenance badge, and a metric that the project does
not model renders as an explicit UNAVAILABLE card with the reason -- never a number.
"""
import streamlit as st
from dashboard.backend.capabilities import BADGE, provenance, explain, is_available

def badge(level,inline=True):
    text,colour=BADGE.get(level,('UNKNOWN','#52514e'))
    style=(f"background:{colour};color:#fff;padding:1px 7px;border-radius:9px;"
           f"font-size:0.63rem;font-weight:700;letter-spacing:.3px;white-space:nowrap;")
    return f"<span style='{style}'>{text}</span>" if inline else text

def kpi(col,label,value,unit='',metric=None,fmt='{:,.2f}',help_text=None):
    """One KPI card. If `metric` is not modelled, renders UNAVAILABLE instead."""
    lvl=provenance(metric) if metric else 'SIM'
    if metric and not is_available(metric):
        col.markdown(
            f"<div style='border:1px solid #e3e2df;border-radius:10px;padding:10px 12px;background:#fcfcfb'>"
            f"<div style='font-size:.72rem;color:#52514e;text-transform:uppercase;letter-spacing:.4px'>{label}</div>"
            f"<div style='font-size:1.25rem;font-weight:700;color:#e34948;margin:2px 0 4px'>UNAVAILABLE</div>"
            f"{badge('UNAVAILABLE')}</div>",unsafe_allow_html=True)
        col.caption(explain(metric))
        return
    v=fmt.format(value) if isinstance(value,(int,float)) else str(value)
    col.markdown(
        f"<div style='border:1px solid #e3e2df;border-radius:10px;padding:10px 12px;background:#fcfcfb'>"
        f"<div style='font-size:.72rem;color:#52514e;text-transform:uppercase;letter-spacing:.4px'>{label}</div>"
        f"<div style='font-size:1.45rem;font-weight:700;color:#0b0b0b;margin:2px 0 4px'>{v}"
        f"<span style='font-size:.8rem;font-weight:600;color:#52514e'> {unit}</span></div>"
        f"{badge(lvl)}</div>",unsafe_allow_html=True)
    if help_text: col.caption(help_text)

def kpi_row(specs,per_row=5):
    """specs: list of dicts(label,value,unit,metric,fmt,help_text)."""
    for i in range(0,len(specs),per_row):
        chunk=specs[i:i+per_row]; cols=st.columns(len(chunk))
        for c,s in zip(cols,chunk):
            kpi(c,s.get('label',''),s.get('value'),s.get('unit',''),s.get('metric'),
                s.get('fmt','{:,.2f}'),s.get('help_text'))

def status(col,label,state,ok='ONLINE',bad='OFFLINE'):
    good=bool(state); colour='#1baf7a' if good else '#e34948'
    col.markdown(f"<div style='border:1px solid #e3e2df;border-radius:10px;padding:10px 12px;background:#fcfcfb'>"
                 f"<div style='font-size:.72rem;color:#52514e;text-transform:uppercase;letter-spacing:.4px'>{label}</div>"
                 f"<div style='font-size:1.2rem;font-weight:700;color:{colour}'>{ok if good else bad}</div></div>",
                 unsafe_allow_html=True)

def unavailable_section(metrics,title='Requested but not modelled'):
    """Explicit list of quantities the dashboard refuses to fabricate."""
    with st.expander(f'⚠  {title} ({len(metrics)})',expanded=False):
        st.caption('These appear in the dashboard specification but are not implemented by '
                   'this project. They are listed here rather than filled with invented values.')
        for m in metrics:
            st.markdown(f"- **{m}** — {badge('UNAVAILABLE')} {explain(m)}",unsafe_allow_html=True)

def provenance_legend():
    with st.expander('Provenance legend',expanded=False):
        for lvl,(txt,_) in BADGE.items():
            meaning={'REAL':'measured value from the Zenodo 5G trace',
                     'SIM':'computed by src/sixg/env.py from a model defined in this work',
                     'EXPERIMENT':'read from results/*.csv produced by experiments/run_all.py',
                     'HOST':'real measurement of this machine, not of the simulated network',
                     'UNAVAILABLE':'not modelled by this project'}[lvl]
            st.markdown(f"{badge(lvl)} &nbsp; {meaning}",unsafe_allow_html=True)
