
"""Run the complete AI-Native 6G conceptual/research prototype without external datasets."""
import os, sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)                       # all relative paths are project-root relative
sys.path.insert(0, str(ROOT))        # for `src.*`   -- this was missing
sys.path.insert(0, str(ROOT/"src"))  # for `ainative6g.*`

from ainative6g.components import DigitalTwin6G, RISEnvironment, SemanticCommunicator, ISACSimulator, MultiAgentOrchestrator
from ainative6g.federated import fedavg
from src.config import get as cfg

def jsonable(o):
    """NumPy arrays / scalars are not JSON serializable; convert recursively."""
    if isinstance(o, dict): return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, np.generic): return o.item()
    return o

def main():
    C = cfg(None,'full_6g.yaml')                 # configs/full_6g.yaml
    rng = np.random.default_rng(C.get('seed',42))
    n_users = C.get('system',{}).get('users',20)
    demand = rng.uniform(1, 10, n_users)
    budget = float(demand.sum())                 # both policies get the SAME total budget
    allocation = np.full(n_users, budget/n_users)  # baseline: equal split

    twin = DigitalTwin6G(seed=42)
    baseline = twin.simulate(demand, allocation)

    agents = MultiAgentOrchestrator()
    orchestration = agents.act(demand, budget)   # orchestrated: proportional to demand
    smart_alloc = orchestration["allocation"]
    ai_result = twin.simulate(demand, smart_alloc)

    ris = RISEnvironment(elements=32)
    phases, ris_gain = ris.optimize(rng.uniform(0, 2*np.pi, n_users))

    semantic = SemanticCommunicator()
    features = rng.normal(size=(n_users, 64))
    idx, encoded = semantic.encode(features, keep_ratio=.25)

    isac = ISACSimulator().run(rng.uniform(0, 20, n_users))

    # Small federated-learning aggregation sanity test
    federated = fedavg([
        [np.array([1., 2.]), np.array([3.])],
        [np.array([3., 4.]), np.array([5.])]
    ], [10, 20])

    # Report the change on every metric instead of asserting success, so a regression
    # on any one of them is visible rather than hidden behind a status string.
    delta = {k: (None if not baseline[k] else round(100*(ai_result[k]-baseline[k])/baseline[k], 2))
             for k in baseline}
    improved = ai_result["served"] >= baseline["served"] and ai_result["unmet"] <= baseline["unmet"]

    out = {
        "total_budget": budget,
        "baseline": baseline,
        "ai_orchestrated": ai_result,
        "change_pct": delta,
        "orchestration_improved_service": bool(improved),
        "orchestration": orchestration,
        "ris_gain_proxy": ris_gain,
        "semantic_raw_features": int(features.shape[-1]),
        "semantic_kept_features": int(encoded.shape[-1]),
        "isac": isac,
        "federated_average_example": [x.tolist() for x in federated],
        "status": "COMPLETED",
        "note": ("Equal-split vs demand-proportional allocation of the same budget. "
                 "Energy may rise because the twin's power model is quadratic in "
                 "allocation, so uneven allocation costs more power -- a trade-off, "
                 "not a free win. RIS/ISAC/semantic values are proxies, not physical "
                 "measurements.")
    }
    results = ROOT/"results"
    results.mkdir(exist_ok=True)
    out = jsonable(out)
    (results/"full_framework_demo.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
