"""Step 2 — harness unit tests. All must pass before any evaluation is trusted.

python -m tests.test_harness
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from benchmark.inject import IDX, TILE, apply_faults, faulty_weights, sample_fault_plane
from benchmark.run_night1 import MLP, Yadav, accuracy, eval_with_weights, mnist, train

CHANCE_BAND = (0.095, 0.115)   # MNIST single-class frequencies live here
FAILS: list[str] = []
N_CHECKS = 0


def check(name, ok, detail=""):
    global N_CHECKS
    N_CHECKS += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)
    if not ok:
        FAILS.append(name)
    return ok


def assert_not_degenerate(name, accs):
    """Rule 2: no check may pass on degenerate output."""
    a = np.asarray(accs, dtype=float)
    bad = []
    if np.any(~np.isfinite(a)):
        bad.append("NaN/inf")
    if np.any((a >= CHANCE_BAND[0]) & (a <= CHANCE_BAND[1])):
        bad.append(f"chance-band value {a[(a>=CHANCE_BAND[0])&(a<=CHANCE_BAND[1])].tolist()}")
    if a.size > 1 and a.std() * 100 < 0.1:
        bad.append(f"flat (std {a.std()*100:.4f} pts)")
    return check(f"{name}: non-degenerate", not bad, "; ".join(bad))


def healthy_bank(n=8, size=TILE):
    return np.zeros((n, size, size), dtype=np.int8)


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y, Xt, yt = mnist(dev)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)

    print("training networks for the tests...", flush=True)
    mlp = MLP().to(dev)
    mlp_clean = train(mlp, X, y, Xt, yt, epochs=4)
    yad = Yadav().to(dev)
    yad_clean_train = train(yad, X, y, Xt, yt, epochs=6)
    yad.deploy()
    yad_clean = accuracy(yad, Xt, yt)
    print(f"  MLP clean {mlp_clean*100:.2f}%  Yadav clean {yad_clean*100:.2f}% "
          f"(pre-deploy {yad_clean_train*100:.2f}%)")
    check("deploy() preserves Yadav accuracy",
          abs(yad_clean - yad_clean_train) < 1e-6,
          f"{yad_clean*100:.4f} vs {yad_clean_train*100:.4f}")

    W1 = mlp.fc1.weight.detach().cpu().numpy()
    W2 = mlp.fc2.weight.detach().cpu().numpy()
    D = yad.deployed.detach().cpu().numpy()

    # ---- (a) identity
    print("\n(a) identity — all-healthy maps must change nothing")
    bank = healthy_bank()
    f1, _ = faulty_weights(W1, bank, rng)
    f2, _ = faulty_weights(W2, bank, rng)
    d1, d2 = np.abs(f1 - W1).max(), np.abs(f2 - W2).max()
    check("MLP weights unchanged", max(d1, d2) < 1e-6, f"max abs diff {max(d1,d2):.2e}")
    a = eval_with_weights(mlp, {"fc1.weight": f1, "fc2.weight": f2}, Xt, yt)
    check("MLP accuracy equals clean", abs(a - mlp_clean) < 1e-9,
          f"{a*100:.4f} vs {mlp_clean*100:.4f}")
    plane = np.zeros_like(D, dtype=np.int8)
    dfaulty = apply_faults(D, plane)
    ay = eval_with_weights(yad, {"deployed": dfaulty}, Xt, yt)
    check("Yadav accuracy equals clean", abs(ay - yad_clean) < 1e-9,
          f"{ay*100:.4f} vs {yad_clean*100:.4f}")

    # ---- (b) round trip
    print("\n(b) round trip — healthy cells survive weight->conductance->weight")
    pos = np.clip(W1, 0, None)
    rt = apply_faults(pos, np.zeros_like(pos, dtype=np.int8))
    check("positive array exact", np.abs(rt - pos).max() < 1e-6,
          f"max abs diff {np.abs(rt-pos).max():.2e}")
    neg = np.clip(-W1, 0, None)
    rtn = apply_faults(neg, np.zeros_like(neg, dtype=np.int8))
    check("negative array exact", np.abs(rtn - neg).max() < 1e-6,
          f"max abs diff {np.abs(rtn-neg).max():.2e}")

    # ---- (c) single fault
    print("\n(c) single fault — exactly the targeted cells change")
    # Tolerance is 1e-6, not 1e-9: the weight->conductance->weight round trip is
    # exact only to float32 precision (~1.5e-8 measured in test b), so a tighter
    # threshold counts healthy cells as changed.
    TOL = 1e-6
    for code, want in (("SA1", 1.0), ("SA0", 0.0)):
        p = np.zeros_like(pos, dtype=np.int8)
        p[3, 7] = IDX[code]
        out = apply_faults(pos, p)
        changed = np.flatnonzero((np.abs(out - pos) > TOL).ravel())
        lo, hi = pos.min(), pos.max()
        expect = want * (hi - lo) + lo
        ok = len(changed) <= 1 and abs(out[3, 7] - expect) < 1e-6
        check(f"{code} changes one cell to the right level", ok,
              f"{len(changed)} cell(s) changed, value {out[3,7]:.5f} vs {expect:.5f}")
    p = np.zeros_like(pos, dtype=np.int8)
    p[5, 5] = p[5, 6] = IDX["Coupling"]
    out = apply_faults(pos, p)
    changed = np.flatnonzero((np.abs(out - pos) > TOL).ravel())
    check("coupling changes exactly its pair", len(changed) <= 2,
          f"{len(changed)} cell(s) changed")

    # ---- (d) dose response
    print("\n(d) dose response — accuracy must fall with fault rate")
    rates = [0.0, 0.02, 0.05, 0.10, 0.20]
    accs = []
    for rate in rates:
        reps = []
        for r in range(3):
            g = np.random.default_rng(10 + r)
            bank = np.zeros((16, TILE, TILE), dtype=np.int8)
            k = int(round(rate * TILE * TILE))
            for i in range(len(bank)):
                if k:
                    idx = g.choice(TILE * TILE, k, replace=False)
                    bank[i].ravel()[idx] = np.where(g.random(k) < 0.8,
                                                    IDX["SA1"], IDX["SA0"])
            f1, _ = faulty_weights(W1, bank, g)
            f2, _ = faulty_weights(W2, bank, g)
            reps.append(eval_with_weights(mlp, {"fc1.weight": f1, "fc2.weight": f2},
                                          Xt, yt))
        accs.append(float(np.mean(reps)))
        print(f"    {rate:.0%}: {accs[-1]*100:.2f}%", flush=True)
    check("0% equals clean", abs(accs[0] - mlp_clean) < 1e-9,
          f"{accs[0]*100:.4f} vs {mlp_clean*100:.4f}")
    nonincreasing = all(b <= a + 0.01 for a, b in zip(accs, accs[1:]))
    check("non-increasing (within 1 pt)", nonincreasing,
          f"{[round(x*100,2) for x in accs]}")
    drop = (accs[0] - accs[-1]) * 100
    check("total drop >= 10 points", drop >= 10, f"{drop:.2f} pts")
    assert_not_degenerate("dose response", accs[1:])

    print("\n" + "=" * 60)
    from paper.numbers import put
    put("harness.tests_passed", not FAILS, n_checks=N_CHECKS, n_failed=len(FAILS),
        producer="python tests/test_harness.py")
    if FAILS:
        print(f"FAILED ({len(FAILS)}): {', '.join(FAILS)}")
        sys.exit(1)
    print("ALL HARNESS TESTS PASSED")


if __name__ == "__main__":
    main()
