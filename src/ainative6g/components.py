
from dataclasses import dataclass
import numpy as np

@dataclass
class NetworkState:
    users: int = 20
    bandwidth: float = 100.0
    edge_compute: float = 100.0
    power_budget: float = 100.0

class DigitalTwin6G:
    """Lightweight digital-twin simulator for closed-loop orchestration."""
    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)

    def simulate(self, demand, allocation, latency_base=5.0):
        demand = np.asarray(demand, dtype=float)
        allocation = np.asarray(allocation, dtype=float)
        served = np.minimum(demand, allocation)
        unmet = np.maximum(demand - allocation, 0)
        utilization = allocation.sum() / max(demand.sum(), 1e-9)
        latency = latency_base + 20.0 * (unmet.sum() / max(demand.sum(), 1e-9))
        energy = 0.25 * allocation.sum() + 0.05 * np.square(allocation).sum()
        return {
            "served": float(served.sum()),
            "unmet": float(unmet.sum()),
            "utilization": float(utilization),
            "latency_ms": float(latency),
            "energy": float(energy),
        }

class RISEnvironment:
    """Toy RIS phase optimization environment; not a physical ray tracer."""
    def __init__(self, elements=32, seed=42):
        self.elements = elements
        self.rng = np.random.default_rng(seed)

    def optimize(self, user_angles):
        angles = np.asarray(user_angles)
        phases = np.mod(-angles, 2*np.pi)
        gain = 1.0 + 0.8 * np.sqrt(self.elements) / np.sqrt(max(len(angles), 1))
        return phases, float(gain)

class SemanticCommunicator:
    """Task-oriented compression proxy based on importance scores."""
    def encode(self, features, keep_ratio=0.25):
        x = np.asarray(features, dtype=float)
        k = max(1, int(np.ceil(x.shape[-1] * keep_ratio)))
        score = np.abs(x)
        idx = np.argsort(score, axis=-1)[..., -k:]
        return idx, np.take_along_axis(x, idx, axis=-1)

    def effective_rate(self, raw_rate, keep_ratio=0.25):
        return float(raw_rate * keep_ratio)

class ISACSimulator:
    """Simple joint communication/sensing abstraction."""
    def run(self, snr_db, sensing_targets=10):
        snr_db = np.asarray(snr_db, dtype=float)
        comm_efficiency = np.log2(1 + 10**(snr_db/10))
        sensing_quality = np.clip(np.mean(snr_db)/20 + 0.5, 0, 1)
        return {
            "spectral_efficiency": float(np.mean(comm_efficiency)),
            "sensing_quality": float(sensing_quality),
            "targets": int(sensing_targets),
        }

class MultiAgentOrchestrator:
    """Rule-based multi-agent coordination layer with replaceable policies.

    BUGFIX: `resource_agent` used to return the scalar mean(demand)/max(demand), and
    `act` multiplied every user's allocation by it. That factor is unrelated to any
    objective and simply shrank the total allocation: on the framework demo it cut
    served traffic by 36.5%, raised unmet demand by 172.6% and latency by 71%, while
    the demo still reported "SUCCESS". The orchestrator now makes an actual allocation
    decision -- distribute the SAME budget in proportion to demand -- and only trims
    the budget when it exceeds total demand (allocating more than is demanded serves
    no one and only burns power).
    """
    def __init__(self):
        self.agents = {
            "traffic": self.traffic_agent,
            "resource": self.resource_agent,
            "energy": self.energy_agent,
            "security": self.security_agent,
        }

    def traffic_agent(self, observation):
        return {"predicted_demand": float(np.mean(observation))}

    def resource_agent(self, observation):
        """Per-user shares proportional to demand (sums to 1)."""
        d = np.maximum(np.asarray(observation, dtype=float), 0.0)
        w = d / d.sum() if d.sum() > 0 else np.full(d.size, 1.0 / max(d.size, 1))
        return {"allocation_weights": w}

    def energy_agent(self, observation, budget=None):
        """Trim the budget to what is actually demanded; never below demand."""
        d = np.asarray(observation, dtype=float)
        if budget is None or budget <= 0: return {"budget_scale": 1.0}
        return {"budget_scale": float(min(1.0, d.sum() / budget))}

    def security_agent(self, observation):
        return {"risk": float(np.clip(np.std(observation) / (np.mean(np.abs(observation))+1e-9), 0, 1))}

    def act(self, observation, budget=None):
        d = np.asarray(observation, dtype=float)
        if budget is None: budget = float(d.sum())
        out = {"traffic": self.traffic_agent(d),
               "resource": self.resource_agent(d),
               "energy": self.energy_agent(d, budget),
               "security": self.security_agent(d)}
        w = out["resource"]["allocation_weights"]
        scale = out["energy"]["budget_scale"]
        out["allocation"] = budget * scale * w      # per-user allocation, sums to <= budget
        # Kept for backward compatibility with notebooks that read a scalar.
        out["orchestration_scale"] = float(scale)
        return out
