"""Data-driven mapping from the dataset's Application_Type to 6G slice classes.

The Zenodo trace encodes Application_Type as integers 0..10 with no published
legend, so the slice assignment below is derived from each type's OWN measured
statistics rather than assumed. Thresholds and the resulting table are printed by
`python -m src.sixg.slices` so the mapping is auditable, not hand-waved.

Rule (applied in order):
  URLLC : mean latency <= 20 ms          -> latency-critical traffic
  eMBB  : mean demand  >= 1500 Mbps      -> high-rate traffic
  mMTC  : everything else                -> low-rate / delay-tolerant remainder
"""

SLICES=['eMBB','URLLC','mMTC']
URLLC_LAT_MS=20.0
EMBB_DEMAND_MBPS=1500.0

# Per-slice service targets. These are DESIGN TARGETS defined in this work, chosen to
# be order-of-magnitude consistent with common 5G/6G service classes. They are NOT
# measurements from the dataset and NOT a claim of 3GPP compliance.
SLA={'eMBB': {'latency_ms': 50.0, 'min_rate_frac': 0.80},
     'URLLC':{'latency_ms': 10.0, 'min_rate_frac': 0.95},
     'mMTC': {'latency_ms': 200.0,'min_rate_frac': 0.50}}

def classify(df):
    """Return {app_id: slice_name} derived from per-app statistics of `df`."""
    g=df.groupby('app').agg(req=('required','mean'),lat=('latency','mean'))
    out={}
    for app,row in g.iterrows():
        if row.lat<=URLLC_LAT_MS: out[app]='URLLC'
        elif row.req>=EMBB_DEMAND_MBPS: out[app]='eMBB'
        else: out[app]='mMTC'
    return out

def table(df):
    g=df.groupby('app').agg(users=('required','size'),demand_mbps=('required','mean'),
                            latency_ms=('latency','mean'),signal_dbm=('signal','mean'))
    m=classify(df); g['slice']=[m[a] for a in g.index]
    return g.round(2)

if __name__=='__main__':
    import sys, pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
    from src.data import load_primary
    df=load_primary(); t=table(df)
    print(t.to_string())
    print(); print(t.groupby('slice').agg(apps=('users','size'),users=('users','sum'),
                                          demand_mbps=('demand_mbps','mean'),latency_ms=('latency_ms','mean')).round(2).to_string())
