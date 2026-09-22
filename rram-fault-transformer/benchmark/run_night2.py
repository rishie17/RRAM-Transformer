"""Night 2 — Step 4 validation gate against Yadav's published numbers.

python -m benchmark.run_night2
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.inject import IDX, apply_faults
from benchmark.run_night1 import Yadav, accuracy, eval_with_weights, mnist, train

REPORT = "benchmark/NIGHT2_REPORT.md"
HIS_FLOOR = {0.05: 84.65, 0.10: 69.59, 0.15: 53.15, 0.20: 42.84}
HIS_REC = {0.05: 99.5, 0.10: 98.6, 0.15: 96.0, 0.20: 95.1}
CHANCE_BAND = (9.5, 11.5)


def say(*lines):
    text = "\n".join(str(l) for l in lines)
    print(text, flush=True)
    with open(REPORT, "a") as f:
        f.write(text + "\n")


def uniform_plane(shape, rate, sa1_ratio, rng):
    plane = np.zeros(shape, dtype=np.int8)
    k = int(round(rate * plane.size))
    idx = rng.choice(plane.size, k, replace=False)
    plane.ravel()[idx] = np.where(rng.random(k) < sa1_ratio, IDX["SA1"], IDX["SA0"])
    return plane


def remap(D, plane):
    """Yadav Alg 1+2: rows wanting high conductance go where faults force high."""
    hi = D.mean(1)                                   # share of LRS cells per row
    s1 = (plane == IDX["SA1"]).mean(1) - (plane == IDX["SA0"]).mean(1)
    perm = np.empty(len(hi), dtype=int)
    perm[np.argsort(-hi)] = np.argsort(-s1)
    return apply_faults(D[perm], plane)[np.argsort(perm)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    say(f"\n## Step 4 — validation gate, {time.strftime('%Y-%m-%d %H:%M')} "
        f"(commit {commit[:10]}, seed 0, repeats {args.repeats})\n")

    X, y, Xt, yt = mnist(dev)
    torch.manual_seed(0)
    yad = Yadav().to(dev)
    train(yad, X, y, Xt, yt, args.epochs)
    yad.deploy()
    clean = accuracy(yad, Xt, yt)
    D = yad.deployed.detach().cpu().numpy()
    say(f"Yadav 784x10 binary, clean accuracy **{clean*100:.2f}%** "
        f"(he reports 90.65%); {D.mean()*100:.1f}% of cells at R_LRS (he says ~60%)")
    say(f"Faults are injected into the DEPLOYED binary conductance array. The "
        f"Night 1 gate injected into `fc.weight` after clipping it non-negative, "
        f"which left 68.5% of each row at zero, put the per-row 40% quantile at "
        f"0.0, and binarised every cell to 1 — all ten classes then scored the "
        f"same pixel sum and the net answered 0 for everything (9.80%).\n")

    say("| fault rate | floor | his Table 4 | Δ | recovery | his Fig 8 | Δ |",
        "|---|---|---|---|---|---|---|")
    rng = np.random.default_rng(0)
    floors, recs = [], []
    for rate in (0.05, 0.10, 0.15, 0.20):
        fl, rc = [], []
        for _ in range(args.repeats):
            plane = uniform_plane(D.shape, rate, 0.8, rng)
            a_f = eval_with_weights(yad, {"deployed": apply_faults(D, plane)}, Xt, yt)
            a_r = eval_with_weights(yad, {"deployed": remap(D, plane)}, Xt, yt)
            fl.append(a_f * 100)
            rc.append(100 * (a_r - a_f) / max(clean - a_f, 1e-6))
        f_m, r_m = float(np.mean(fl)), float(np.mean(rc))
        floors.append(f_m)
        recs.append(r_m)
        say(f"| {rate:.0%} | {f_m:.2f}% ± {np.std(fl):.2f} | {HIS_FLOOR[rate]:.2f}% | "
            f"{f_m-HIS_FLOOR[rate]:+.2f} | {r_m:.1f}% ± {np.std(rc):.1f} | "
            f"{HIS_REC[rate]:.1f}% | {r_m-HIS_REC[rate]:+.1f} |")

    checks = []
    fl_close = all(abs(f - HIS_FLOOR[r]) <= 10
                   for f, r in zip(floors, (0.05, 0.10, 0.15, 0.20)))
    fl_decl = all(b < a for a, b in zip(floors, floors[1:]))
    rc_close = all(abs(r - HIS_REC[k]) <= 5
                   for r, k in zip(recs, (0.05, 0.10, 0.15, 0.20)))
    rc_decl = all(b <= a + 1e-9 for a, b in zip(recs, recs[1:]))
    degenerate = any(CHANCE_BAND[0] <= f <= CHANCE_BAND[1] for f in floors) \
        or float(np.std(floors)) < 0.1 or not np.all(np.isfinite(floors))
    checks.append(("floor within ±10 pts of Table 4", fl_close,
                   f"{[round(f,2) for f in floors]}"))
    checks.append(("floor strictly declining", fl_decl, f"{[round(f,2) for f in floors]}"))
    checks.append(("recovery within ±5 pts of Fig 8", rc_close,
                   f"{[round(r,1) for r in recs]}"))
    checks.append(("recovery declining", rc_decl, f"{[round(r,1) for r in recs]}"))
    checks.append(("non-degenerate (rule 2)", not degenerate,
                   f"floor std {np.std(floors):.2f} pts"))

    say("")
    for name, ok, detail in checks:
        say(f"- **{'PASS' if ok else 'FAIL'}** {name} — {detail}")
    gate = all(ok for _, ok, _ in checks)
    say(f"\n**GATE: {'PASS' if gate else 'FAIL'}**")
    if not gate:
        say("Per spec: exclude the Yadav scheme from the pilot, run the other "
            "schemes, report the numbers, do not tune toward his values.")
    with open("benchmark/gate_result.txt", "w") as f:
        f.write("PASS" if gate else "FAIL")


if __name__ == "__main__":
    main()
