
import numpy as np

def fedavg(weights_list, sample_counts=None):
    """Federated averaging utility. Returns averaged NumPy parameter arrays."""
    if not weights_list:
        raise ValueError("weights_list cannot be empty")
    if sample_counts is None:
        sample_counts = [1] * len(weights_list)
    total = float(sum(sample_counts))
    result = []
    for params in zip(*weights_list):
        acc = np.zeros_like(params[0], dtype=float)
        for p, n in zip(params, sample_counts):
            acc += np.asarray(p) * (n / total)
        result.append(acc)
    return result
