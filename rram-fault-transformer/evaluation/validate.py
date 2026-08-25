"""Integration with the TCAS-II fault-tolerance framework.

This is the KEY result for the paper: does training the fault-tolerance
algorithm against realistic (model-generated) fault distributions change
accuracy retention / training time / RRAM writes compared to random fault
injection?

We don't have the TCAS-II codebase in this repo, so this module defines a
thin adapter protocol (`FaultToleranceFramework`) — implement it once
against the lab's actual significant-classification + remapping +
transfer-learning pipeline, and everything below (comparison sweep,
result table) works unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np


@dataclass
class RunResult:
    accuracy_retention: float  # fraction of original (fault-free) accuracy retained
    training_time_seconds: float
    num_rram_writes: int


class FaultToleranceFramework(Protocol):
    """Adapter to the lab's TCAS-II fault-tolerant framework.

    Implement this against the actual pipeline (significant-weight
    classification -> remapping -> transfer learning) and pass an instance
    to `run_comparison` below.
    """

    def run(self, fault_map: np.ndarray) -> RunResult:
        """Run the full fault-tolerance pipeline against a crossbar with
        the given fault distribution and return the measured results."""
        ...


def run_comparison(
    framework: FaultToleranceFramework,
    random_fault_maps: Sequence[np.ndarray],
    realistic_fault_maps: Sequence[np.ndarray],
) -> dict[str, dict[str, float]]:
    """Run the TCAS-II framework against each fault map in both sets and
    aggregate accuracy retention / training time / RRAM writes.

    Returns {'random': {...}, 'realistic': {...}} with mean +/- std for
    each metric, so the two conditions can be compared directly.
    """

    def _aggregate(maps: Sequence[np.ndarray]) -> dict[str, float]:
        results = [framework.run(m) for m in maps]
        accs = np.array([r.accuracy_retention for r in results])
        times = np.array([r.training_time_seconds for r in results])
        writes = np.array([r.num_rram_writes for r in results])
        return {
            "accuracy_retention_mean": float(accs.mean()),
            "accuracy_retention_std": float(accs.std()),
            "training_time_mean": float(times.mean()),
            "training_time_std": float(times.std()),
            "rram_writes_mean": float(writes.mean()),
            "rram_writes_std": float(writes.std()),
            "n": len(results),
        }

    return {
        "random": _aggregate(random_fault_maps),
        "realistic": _aggregate(realistic_fault_maps),
    }
