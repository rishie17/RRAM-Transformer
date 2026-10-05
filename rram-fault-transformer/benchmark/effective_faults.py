"""Strengthen A4 — what fraction of injected faults change a stored weight?

Measured in the pilot's own setting: the pilot's unmitigated MNIST network
(retrained with the pilot's seed; the floor arm reproduces bit-for-bit), its
differential pair, its tiling, its per-repeat draws (seed 1000 + r, one bank
permutation per condition in sweep order), over all 9 generator banks per rate.

A fault "changes a stored weight" when the conductance it forces differs from
the conductance the healthy cell would hold. Counted per array cell, so a fault
on the negative array of a weight that is positive (cell at Gmin) counts as
inert if it forces Gmin.

python -m benchmark.effective_faults
"""

from __future__ import annotations

import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from benchmark.inject import apply_faults
from benchmark.pilot import CLUSTERINGS, draw_plane
from benchmark.run_night1 import MLP, mnist, train
from paper.numbers import get, put

REPEATS = 12
NAMES = config.FAULT_TYPES[1:]


def changed(w, plane):
    """Per-cell: fault present and forced conductance != healthy conductance."""
    healthy = apply_faults(w, np.zeros_like(plane))
    return np.abs(apply_faults(w, plane) - healthy) > 1e-7 * max(np.ptp(w), 1e-12)


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y, Xt, yt = mnist(dev)
    torch.manual_seed(0)
    base = MLP().to(dev)
    clean = train(base, X, y, Xt, yt, 8) * 100
    want = get("pilot.clean_accuracy")
    assert abs(clean - want) < 1e-6, f"network differs from the pilot's ({clean} vs {want})"
    Ws = [base.fc1.weight.detach().cpu().numpy(), base.fc2.weight.detach().cpu().numpy()]
    with open("benchmark/banks/banks.pkl", "rb") as f:
        banks = pickle.load(f)

    out = {}
    for dr in (0.05, 0.1):
        n_fault = np.zeros(len(config.FAULT_TYPES))
        n_eff = np.zeros(len(config.FAULT_TYPES))
        keys = [f"gen_dr{dr}_cl{c}" for c in CLUSTERINGS]
        for r in range(REPEATS):
            rng = np.random.default_rng(1000 + r)
            for k in keys:
                bank = banks[k]
                order = rng.permutation(len(bank))  # same draw sequence as the pilot
                cur = 0
                for W in Ws:
                    for arr in (np.clip(W, 0, None), np.clip(-W, 0, None)):
                        plane, cur = draw_plane(W.shape, bank, order, cur)
                        ch = changed(arr, plane)
                        n_fault += np.bincount(plane.ravel(), minlength=len(n_fault))
                        n_eff += np.bincount(plane[ch].ravel(), minlength=len(n_eff))
        n_fault[0] = n_eff[0] = 0
        per = {nm: {"share_of_faults": float(n_fault[i] / n_fault.sum()),
                    "effective_fraction": float(n_eff[i] / n_fault[i]) if n_fault[i] else None}
               for i, nm in enumerate(config.FAULT_TYPES) if i}
        out[f"dr{dr}"] = {"overall": float(n_eff.sum() / n_fault.sum()),
                          "n_faults": int(n_fault.sum()), "per_class": per}
        print(f"\ndr {dr}: overall effective fraction {out[f'dr{dr}']['overall']:.4f} "
              f"over {int(n_fault.sum()):,} injected faults")
        for nm, v in per.items():
            print(f"  {nm:9s} share {v['share_of_faults']:.4f}  effective {v['effective_fraction']:.4f}")
    put("effective_faults.pilot_banks", out, network="pilot unmitigated MLP (seed 0, 8 epochs)",
        repeats=REPEATS, conditions=list(CLUSTERINGS),
        definition="fault cell whose forced conductance differs from its healthy conductance; "
                   "both arrays of the differential pair, both layers")


if __name__ == "__main__":
    main()
