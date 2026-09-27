"""Phase B — why do our floors diverge from Yadav's as fault rate rises? (CPU only)

A constant 56% no-op rate cannot produce a gap that grows with rate. This runs
our harness in Yadav's exact configuration (single array, no differential pair)
and measures the effective fault rate per nominal rate in both configs.

python -m benchmark.phase_b
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.inject import IDX, apply_faults, faulty_weights
from benchmark.run_night1 import MLP, Yadav, accuracy, eval_with_weights, mnist, train
from benchmark.run_night2 import remap, uniform_plane
from paper.numbers import put

REPORT = "sprint/PHASEB_REPORT.md"
HIS_FLOOR = {0.05: 84.65, 0.10: 69.59, 0.15: 53.15, 0.20: 42.84}
RATES = (0.05, 0.10, 0.15, 0.20)
SINGLE, DIFF, REAL = "#3b7dd8", "#c8553d", "#6b7280"


def say(*lines):
    text = "\n".join(str(l) for l in lines)
    print(text, flush=True)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "a") as f:
        f.write(text + "\n")


def effective_rate(before, after, plane):
    """Fraction of injected faults that actually change an effective weight."""
    injected = int((plane != 0).sum())
    if injected == 0:
        return float("nan")
    return float((np.abs(after - before) > 1e-6).sum() / injected)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    dev = torch.device("cpu")          # Phase B is CPU-only; the GPU runs seeds
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()[:10]
    say(f"\n# Phase B — validation gate cause\n",
        f"{time.strftime('%Y-%m-%d %H:%M')} · commit {commit} · seed {args.seed} · "
        f"{args.repeats} repeats · device CPU\n")

    X, y, Xt, yt = mnist(dev)
    torch.manual_seed(args.seed)
    yad = Yadav().to(dev)
    train(yad, X, y, Xt, yt, args.epochs)
    yad.deploy()
    y_clean = accuracy(yad, Xt, yt)
    D = yad.deployed.detach().cpu().numpy()
    lrs = float((D == 1).mean())

    mlp = MLP().to(dev)
    m_clean = train(mlp, X, y, Xt, yt, args.epochs)
    W1 = mlp.fc1.weight.detach().cpu().numpy()
    W2 = mlp.fc2.weight.detach().cpu().numpy()

    say("## B3 — LRS fraction",
        f"- Our Yadav network: **{lrs*100:.1f}%** of cells at LRS (he reports ~60%)",
        f"- Clean accuracy: **{y_clean*100:.2f}%** (he reports 90.65%)",
        f"- MLP clean accuracy: **{m_clean*100:.2f}%**\n")

    # ---- B1: single array, no differential pair (Yadav's exact config)
    say("## B1 — single array vs differential pair\n")
    say("| rate | single-array floor | our diff-pair floor | Yadav Table 4 | "
        "single Δ | diff Δ |", "|---|---|---|---|---|---|")
    rng = np.random.default_rng(args.seed)
    single_floors, diff_floors, single_rec = [], [], []
    eff_single, eff_diff = [], []
    for rate in RATES:
        s_acc, d_acc, s_rec, s_eff, d_eff = [], [], [], [], []
        for _ in range(args.repeats):
            # (a) Yadav config: one array, faults straight into the deployed matrix
            plane = uniform_plane(D.shape, rate, 0.8, rng)
            Df = apply_faults(D, plane)
            s_acc.append(eval_with_weights(yad, {"deployed": Df}, Xt, yt) * 100)
            s_eff.append(effective_rate(D, Df, plane))
            a_r = eval_with_weights(yad, {"deployed": remap(D, plane)}, Xt, yt)
            s_rec.append(100 * (a_r - s_acc[-1] / 100) / max(y_clean - s_acc[-1] / 100, 1e-6))
            # (b) our config: MLP, differential pair, tiled bank at the same rate
            bank = np.zeros((16, 32, 32), dtype=np.int8)
            k = int(round(rate * 32 * 32))
            for i in range(len(bank)):
                idx = rng.choice(32 * 32, k, replace=False)
                bank[i].ravel()[idx] = np.where(rng.random(k) < 0.8,
                                                IDX["SA1"], IDX["SA0"])
            f1, (fp1, _) = faulty_weights(W1, bank, rng)
            f2, _ = faulty_weights(W2, bank, rng)
            d_acc.append(eval_with_weights(
                mlp, {"fc1.weight": f1, "fc2.weight": f2}, Xt, yt) * 100)
            d_eff.append(effective_rate(W1, f1, fp1))
        single_floors.append(float(np.mean(s_acc)))
        diff_floors.append(float(np.mean(d_acc)))
        single_rec.append(float(np.mean(s_rec)))
        eff_single.append(float(np.mean(s_eff)))
        eff_diff.append(float(np.mean(d_eff)))
        say(f"| {rate:.0%} | {single_floors[-1]:.2f}% | {diff_floors[-1]:.2f}% | "
            f"{HIS_FLOOR[rate]:.2f}% | {single_floors[-1]-HIS_FLOOR[rate]:+.2f} | "
            f"{diff_floors[-1]-HIS_FLOOR[rate]:+.2f} |")

    # ---- B2: effective fault rate
    say("\n## B2 — effective fault rate (fraction of injected faults that change a weight)\n")
    say("| rate | single array | differential pair |", "|---|---|---|")
    for r, s, d in zip(RATES, eff_single, eff_diff):
        say(f"| {r:.0%} | {s:.3f} | {d:.3f} |")
    s_drift = max(eff_single) - min(eff_single)
    d_drift = max(eff_diff) - min(eff_diff)
    say(f"\nDrift across rates: single **{s_drift:.3f}**, diff-pair **{d_drift:.3f}**. "
        f"Predicted constant is 0.56 for the single array.")

    # ---- diagnosis, checked against its prediction (rule 3)
    say("\n## Diagnosis\n")
    single_gap = [s - HIS_FLOOR[r] for s, r in zip(single_floors, RATES)]
    diff_gap = [d - HIS_FLOOR[r] for d, r in zip(diff_floors, RATES)]
    say(f"- single-array gap vs Yadav: {[round(g,2) for g in single_gap]}")
    say(f"- diff-pair gap vs Yadav:    {[round(g,2) for g in diff_gap]}")
    single_matches = all(abs(g) <= 10 for g in single_gap)
    say(f"\n**If differential-pair compensation were the cause**, the single-array "
        f"floors would track Yadav's within ±10 points while the diff-pair floors "
        f"diverge. Single-array within ±10 at every rate: "
        f"**{'YES' if single_matches else 'NO'}**.")
    if not single_matches:
        say(f"\nSo differential-pair compensation is **not** the whole story — the "
            f"single-array config diverges too. The remaining candidate is the "
            f"no-op effect being rate-dependent in a way a constant 0.56 hides: "
            f"see the drift figures above.")

    degenerate = (any(9.5 <= f <= 11.5 for f in single_floors + diff_floors)
                  or float(np.std(single_floors)) < 0.1)
    say(f"\nDegenerate-output guard (rule 2): "
        f"**{'FAIL — values at chance or flat' if degenerate else 'PASS'}** "
        f"(single floors std {np.std(single_floors):.2f} pts)")

    put("phaseb.floor_single_array", single_floors, rates=list(RATES))
    put("phaseb.floor_diff_pair", diff_floors, rates=list(RATES))
    put("phaseb.effective_rate_single", eff_single, rates=list(RATES))
    put("phaseb.effective_rate_diff", eff_diff, rates=list(RATES))
    put("phaseb.lrs_fraction", lrs, his=0.60)
    put("phaseb.yadav_clean_acc", y_clean * 100, his=90.65)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.array(RATES) * 100
    ax[0].plot(x, single_floors, "o-", color=SINGLE, lw=2, label="single array (his config)")
    ax[0].plot(x, diff_floors, "o-", color=DIFF, lw=2, label="differential pair (ours)")
    ax[0].plot(x, [HIS_FLOOR[r] for r in RATES], "s--", color=REAL, lw=2, label="Yadav Table 4")
    ax[0].set_xlabel("nominal fault rate (%)"); ax[0].set_ylabel("floor accuracy (%)")
    ax[0].set_title("Floor accuracy", fontweight="bold")
    ax[1].plot(x, x, "--", color=REAL, lw=1.2, label="nominal = effective")
    ax[1].plot(x, np.array(eff_single) * x, "o-", color=SINGLE, lw=2, label="single array")
    ax[1].plot(x, np.array(eff_diff) * x, "o-", color=DIFF, lw=2, label="differential pair")
    ax[1].set_xlabel("nominal fault rate (%)"); ax[1].set_ylabel("effective fault rate (%)")
    ax[1].set_title("Nominal vs effective", fontweight="bold")
    for a in ax:
        a.legend(frameon=False, fontsize=8); a.grid(color="#eceff2"); a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    os.makedirs("paper/figures", exist_ok=True)
    fig.savefig("paper/figures/fig_nominal_vs_effective.png", dpi=150, bbox_inches="tight")
    say(f"\nWrote `paper/figures/fig_nominal_vs_effective.png`")


if __name__ == "__main__":
    main()
