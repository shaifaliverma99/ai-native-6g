"""Single source of truth for WHAT THIS PROJECT ACTUALLY MODELS.

Every dashboard page renders quantities through this registry, so anything the
simulator does not implement is shown as UNAVAILABLE with the reason instead of being
invented. Adding a metric to a page without registering it here will surface as
UNKNOWN rather than as a plausible-looking number.

Provenance levels
  REAL       measured value from the Zenodo 5G trace (demand / latency / signal)
  SIM        computed by src/sixg/env.py from a model defined in this work
  EXPERIMENT read from results/*.csv produced by experiments/run_all.py
  HOST       real measurement of this machine (CPU/RAM/GPU), not of the network
  UNAVAILABLE not modelled -- reason given
"""
REAL, SIM, EXPERIMENT, HOST, UNAVAILABLE = 'REAL', 'SIM', 'EXPERIMENT', 'HOST', 'UNAVAILABLE'

BADGE = {REAL:('REAL DATA','#1baf7a'), SIM:('SIMULATION','#2a78d6'),
         EXPERIMENT:('EXPERIMENT','#4a3aa7'), HOST:('HOST TELEMETRY','#eda100'),
         UNAVAILABLE:('UNAVAILABLE','#e34948')}

# --- what the simulator computes -------------------------------------------------
MODELLED = {
 'throughput_mbps':      (SIM, 'Sum of served rates, min(demand, allocated x spectral efficiency)'),
 'latency_ms':           (SIM, 'l_k x (1 + ALPHA x unmet_k/d_k); baseline l_k is REAL trace latency'),
 'p95_latency_ms':       (SIM, '95th percentile of the per-user modelled latency'),
 'utilization':          (SIM, 'Allocated capacity / cell capacity C'),
 'fairness':             (SIM, "Jain index over per-user satisfaction served_k/d_k"),
 'sla_violation_rate':   (SIM, 'Fraction of users breaching their slice latency or min-rate target'),
 'energy_w':             (SIM, 'P_static + BETA x allocated Mbps (linear power model)'),
 'energy_eff_mbps_per_w':(SIM, 'Throughput / power'),
 'satisfaction':         (SIM, 'Mean served/demand across users'),
 'unmet_mbps':           (SIM, 'Demand not served'),
 'waste':                (SIM, 'Unused capacity while demand is still unmet'),
 'reward':               (SIM, 'Composite multi-objective reward, see src/sixg/env.py'),
 'demand_mbps':          (REAL,'Required_Bandwidth rows of the Zenodo trace (scaled by load factor)'),
 'signal_dbm':           (REAL,'Signal_Strength rows of the Zenodo trace'),
 'slice':                (REAL,'Derived from Application_Type statistics (src/sixg/slices.py)'),
 'bandwidth_alloc_mbps': (SIM, 'Per-user capacity assigned by the scheduler'),
 'slice_weights':        (SIM, 'The orchestration decision: per-slice capacity shares'),
 'discipline':           (SIM, 'Intra-slice scheduling discipline chosen by the controller'),
}

# --- what this project does NOT model; never fabricate these ----------------------
NOT_MODELLED = {
 'packet_loss':      'No packet-level model: the simulator allocates rates, it does not transmit packets or queue them.',
 'cpu_allocation':   'No compute model. The scheduler allocates radio capacity (Mbps) only.',
 'memory_allocation':'No compute model.',
 'edge_capacity':    'Single-cell model with no edge/cloud tiers; "edge" appears only as a logical grouping per slice.',
 'cloud_capacity':   'Single-cell model with no edge/cloud tiers.',
 'vnf_placement':    'No virtual network functions or service chains are implemented.',
 'routing':          'No routing or path selection is implemented.',
 'spectral_efficiency_bps_hz':'Capacity is expressed in Mbps, not Hz; SNR yields only a RELATIVE efficiency factor.',
 'mobility':         'No mobility model; users are trace rows, not moving entities.',
 'interference':     'Single cell, so no inter-cell interference.',
 'harq_coding':      'No HARQ, coding or retransmission model.',
 'n_slices_variable':'Slice count is fixed at 3 by the data-derived Application_Type mapping.',
 'energy_budget':    'Energy is an output of the power model, not an enforced constraint.',
 'gpu_utilization_network':'The simulator is NumPy on CPU; GPU is used only for neural-network training.',
}

def provenance(metric):
    if metric in MODELLED: return MODELLED[metric][0]
    if metric in NOT_MODELLED: return UNAVAILABLE
    return 'UNKNOWN'

def explain(metric):
    if metric in MODELLED: return MODELLED[metric][1]
    if metric in NOT_MODELLED: return NOT_MODELLED[metric]
    return 'Not registered in backend/capabilities.py'

def is_available(metric): return metric in MODELLED
