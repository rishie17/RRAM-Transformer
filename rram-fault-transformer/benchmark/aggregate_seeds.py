"""Job 2a — aggregate seed runs into mean ± std with error bars.

python -m benchmark.aggregate_seeds
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import pickle
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from itertools import combinations

from paper.numbers import put
from scripts.compare_arms import (NONE, coupling_adjacency, evaluate, load,
                                  type_distribution)
from scripts.finetune_rram import morans_i

REPORT = "sprint/DAY_5_2026-09-27.md"
# One-sided direction, fixed before seeing the n=3/3 data: the hypothesis is
# "pretrained is better". Higher-is-better metrics are tested as-is; lower-is-
# better as -x; target-seeking ones as -|x - target| (slope 1.0, SA1:SA0 at
# Chen DATE 2017's 9.04/1.75).
BETTER = {"defect_rate_error": lambda x: -x, "coupling_adjacency": lambda x: x,
          "clustering_corr": lambda x: x, "clustering_slope": lambda x: -abs(x - 1.0),
          "fault_type_tv": lambda x: -x, "sa1_sa0": lambda x: -abs(x - 9.04 / 1.75),
          "epochs_to_stop": lambda x: -x}
ASKS = [0.0, 0.1, 0.2, 0.3, 0.4]
PRE, SCR = "#3b7dd8", "#c8553d"
MIN_EPOCHS = 10  # fewer than this means a crash or a kill, not convergence


def say(*lines):
    text = "\n".join(str(l) for l in lines)
    print(text, flush=True)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "a") as f:
        f.write(text + "\n")


def epochs_to_stop(ckpt_dir):
    path = os.path.join(ckpt_dir, "metrics.csv")
    with open(path) as f:
        return sum(1 for _ in csv.reader(f)) - 1


def metrics_for(ckpt, dev, size, real_dist, reps, eval_seed=None):
    model = load(ckpt, dev)
    if eval_seed is not None:  # same sampling stream for every checkpoint
        torch.manual_seed(eval_seed)
    base = [0.14, 0.0, 0.23, 0.15, 0.0, 0.34, 0.19]
    rows = np.array([[*base[:1], a, *base[2:]] for a in ASKS], dtype=np.float32)
    v = evaluate(model, dev, size, rows, ASKS, reps)
    del model
    torch.cuda.empty_cache()
    return {
        "defect_rate_error": float(np.mean(np.abs(np.array(v["defect"]) - 0.14))),
        "coupling_adjacency": float(np.nanmean(v["coupling_adj"])),
        "clustering_corr": float(np.corrcoef(ASKS, v["moran"])[0, 1]),
        "clustering_slope": float(np.polyfit(ASKS, v["moran"], 1)[0]),
        "fault_type_tv": float(0.5 * np.abs(type_distribution(v["maps"]) - real_dist).sum()),
        "sa1_sa0": float((v["maps"] == config.FAULT_TYPE_TO_IDX["SA1"]).sum()
                         / max((v["maps"] == config.FAULT_TYPE_TO_IDX["SA0"]).sum(), 1)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data_generated/rram_finetune_v2.pkl")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--pre-glob", default="checkpoints/seed_pre_[0-9]/best.pt")
    p.add_argument("--scr-glob", default="checkpoints/seed_scr_[0-9]/best.pt")
    p.add_argument("--eval-seed", type=int, default=None)
    p.add_argument("--key", default="seeds", help="NUMBERS.json key prefix")
    p.add_argument("--fig", default="paper/figures/fig_seeds.png")
    p.add_argument("--report", default="sprint/DAY_5_2026-09-27.md")
    args = p.parse_args()
    globals()["REPORT"] = args.report

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()[:10]
    with open(args.data, "rb") as f:
        cache = pickle.load(f)
    size = cache["meta"]["size"]
    real = cache["val"]["tokens"].reshape(-1, size, size).astype(np.int64)
    real_dist = type_distribution(real)

    arms = {}
    # [0-9] not *: seed_scr_* would also match seed_scrlr_* and mix the arms.
    for tag, pattern in (("pretrained", args.pre_glob), ("scratch", args.scr_glob)):
        # Excluding by directory name alone missed a 3-epoch stub left behind
        # by a killed retry, whose probe was 0.697 against ~0.13 for converged
        # runs. Averaging that in would have corrupted the arm.
        ckpts = []
        for c in sorted(glob.glob(pattern)):
            n = epochs_to_stop(os.path.dirname(c))
            if n < MIN_EPOCHS:
                print(f"  SKIP {c}: {n} epochs, did not converge", flush=True)
                continue
            ckpts.append(c)
        arms[tag] = ckpts
    say(f"\n## Job 2a — seed aggregation\n",
        f"{time.strftime('%Y-%m-%d %H:%M')} · commit {commit} · {args.reps} "
        f"samples per clustering level\n")
    say(f"**n = {len(arms['pretrained'])} pretrained, {len(arms['scratch'])} "
        f"scratch.**\n")

    results, epochs = {}, {}
    for tag, ckpts in arms.items():
        rows = []
        for c in ckpts:
            print(f"  evaluating {c}", flush=True)
            rows.append(metrics_for(c, dev, size, real_dist, args.reps, args.eval_seed))
        results[tag] = rows
        epochs[tag] = [epochs_to_stop(os.path.dirname(c)) for c in ckpts]

    keys = list(results["pretrained"][0].keys())
    say("### Per-seed values (reviewer asked for these, not just mean +/- s.d.)\n")
    for tag in ("pretrained", "scratch"):
        say(f"**{tag}** (n={len(results[tag])})")
        say("| metric | " + " | ".join(f"seed {i+1}" for i in range(len(results[tag]))) + " |")
        say("|---|" + "---|" * len(results[tag]))
        for k in keys:
            say(f"| {k} | " + " | ".join(f"{r[k]:.4f}" for r in results[tag]) + " |")
        say("")
    say("| metric | pretrained (n=%d) | scratch (n=%d) |"
        % (len(arms["pretrained"]), len(arms["scratch"])), "|---|---|---|")
    table = {}
    for k in keys:
        pr = np.array([r[k] for r in results["pretrained"]])
        sc = np.array([r[k] for r in results["scratch"]])
        table[k] = {"pretrained_mean": float(pr.mean()), "pretrained_std": float(pr.std(ddof=1)),
                    "scratch_mean": float(sc.mean()),
                    "scratch_std": float(sc.std(ddof=1)) if len(sc) > 1 else float("nan")}
        say(f"| {k} | {pr.mean():.4f} ± {pr.std(ddof=1):.4f} | "
            f"{sc.mean():.4f} ± {(sc.std(ddof=1) if len(sc)>1 else float('nan')):.4f} |")

    pe, se = np.array(epochs["pretrained"]), np.array(epochs["scratch"])
    say(f"| epochs_to_stop | {pe.mean():.1f} ± {pe.std(ddof=1):.1f} | "
        f"{se.mean():.1f} ± {(se.std(ddof=1) if len(se)>1 else float('nan')):.1f} |")
    say(f"\nRaw stopping epochs: pretrained {pe.tolist()}, scratch {se.tolist()}")

    # ---- does "pretrained converges faster" survive?
    p_lo, p_hi = pe.mean() - pe.std(ddof=1), pe.mean() + pe.std(ddof=1)
    s_sd = se.std(ddof=1) if len(se) > 1 else 0.0
    s_lo, s_hi = se.mean() - s_sd, se.mean() + s_sd
    overlap = not (p_hi < s_lo or s_hi < p_lo)
    say(f"\n### Does 'pretrained converges faster' survive?\n")
    say(f"- pretrained {pe.mean():.1f} ± {pe.std(ddof=1):.1f} "
        f"(range {p_lo:.1f}–{p_hi:.1f})")
    say(f"- scratch {se.mean():.1f} ± {s_sd:.1f} (range {s_lo:.1f}–{s_hi:.1f})")
    say(f"\n**{'DROP THE CLAIM' if overlap else 'claim survives'}** — "
        f"±1 s.d. intervals {'overlap' if overlap else 'are disjoint'}.")
    if overlap:
        say("Reporting the means alone would misrepresent a spread this wide. "
            "The convergence-speed claim does not appear in the paper.")

    # ---- which metric gaps survive error bars?
    # Exact permutation test, replacing the ad-hoc "gap > 2x s.d." screen.
    # With n=3 vs n=3 there are C(6,3)=20 splits, so the smallest achievable
    # one-sided p is 1/20 = 0.05 -- reachable, where n=3/2 capped it at 0.10.
    say(f"\n### Exact permutation test (all splits, one-sided)\n")
    n_splits = len(list(combinations(range(len(pe) + len(se)), len(pe))))
    say(f"n = {len(arms['pretrained'])} pretrained vs {len(arms['scratch'])} scratch "
        f"-> **{n_splits} splits**, minimum achievable one-sided "
        f"p = 1/{n_splits} = **{1/n_splits:.3f}**.\n")
    say("| metric | pretrained | scratch | better arm | exact p, one-sided | p<=0.05 |",
        "|---|---|---|---|---|---|")
    survivors = []
    per_seed = {t: {k: [r[k] for r in results[t]] for k in keys} for t in results}
    per_seed["pretrained"]["epochs_to_stop"] = pe.tolist()
    per_seed["scratch"]["epochs_to_stop"] = se.tolist()
    table["epochs_to_stop"] = {"pretrained_mean": float(pe.mean()), "pretrained_std": float(pe.std(ddof=1)),
                               "scratch_mean": float(se.mean()), "scratch_std": float(se.std(ddof=1))}
    for k in keys + ["epochs_to_stop"]:
        f = BETTER[k]
        pr = np.array([f(x) for x in per_seed["pretrained"][k]])
        sc = np.array([f(x) for x in per_seed["scratch"][k]])
        pool = np.concatenate([pr, sc])
        idx = range(len(pool))
        obs = pr.mean() - sc.mean()
        one = two = 0
        for combo in combinations(idx, len(pr)):
            d = pool[list(combo)].mean() - pool[[i for i in idx if i not in combo]].mean()
            one += d >= obs - 1e-12
            two += abs(d) >= abs(obs) - 1e-12
        pval, p2 = one / n_splits, two / n_splits
        ok = pval <= 0.05
        survivors.append((k, ok))
        t = table[k]
        say(f"| {k} | {t['pretrained_mean']:.4f} | {t['scratch_mean']:.4f} | "
            f"{'pre' if obs > 0 else 'scratch' if obs < 0 else 'tie'} | "
            f"**{pval:.3f}** (two-sided {p2:.3f}) | {'**yes**' if ok else 'no'} |")
        t["exact_p"], t["exact_p_two_sided"] = float(pval), float(p2)
    # Holm step-down across the metrics tested (pre-registered for E5)
    order = sorted(table, key=lambda k: table[k]["exact_p"])
    m, run = len(order), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * table[k]["exact_p"]))
        table[k]["holm_p"] = run
    say("\n| metric | exact p | Holm-adjusted p | Holm <= 0.05 |", "|---|---|---|---|")
    for k in table:
        say(f"| {k} | {table[k]['exact_p']:.4f} | {table[k]['holm_p']:.4f} | "
            f"{'**yes**' if table[k]['holm_p'] <= 0.05 else 'no'} |")
    say(f"\nOne-sided p = fraction of the {n_splits} splits whose 'pretrained better' "
        f"gap is at least the observed one. Direction fixed in advance (see BETTER).")

    put(f"{args.key}.table", table, n_pretrained=len(pe), n_scratch=len(se), per_seed=per_seed,
        test=f"exact permutation, one-sided (pretrained better), all {n_splits} splits, Holm",
        reps=args.reps, eval_seed=args.eval_seed, pre_glob=args.pre_glob, scr_glob=args.scr_glob)
    put(f"{args.key}.gaps_holm_le_0.05", [k for k in table if table[k]["holm_p"] <= 0.05])
    put(f"{args.key}.epochs_pretrained", pe.tolist())
    put(f"{args.key}.epochs_scratch", se.tolist())
    put(f"{args.key}.convergence_claim_survives", not overlap)
    put(f"{args.key}.gaps_p_le_0.05", [k for k, ok in survivors if ok])

    # ---- figure with error bars
    show = keys + ["epochs_to_stop"]
    fig, axes = plt.subplots(1, len(show), figsize=(7.2, 2.4))
    for ax, k in zip(axes, show):
        t = table[k]
        m = [t["pretrained_mean"], t["scratch_mean"]]
        e = [t["pretrained_std"], 0.0 if np.isnan(t["scratch_std"]) else t["scratch_std"]]
        ax.bar([0, 1], m, yerr=e, capsize=4, color=[PRE, SCR], width=0.6,
               error_kw={"lw": 1, "ecolor": "#22262b"})
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["pre", "scratch"], fontsize=7)
        ax.set_title(f"{k.replace('_', ' ')}\np={t['exact_p']:.2f}", fontsize=7, fontweight="bold")
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", color="#eceff2", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"Pretrained vs scratch, mean ± s.d. "
                 f"(n={len(pe)} / {len(se)})", fontsize=9, fontweight="bold")
    fig.tight_layout()
    os.makedirs("paper/figures", exist_ok=True)
    fig.savefig(args.fig, dpi=300, bbox_inches="tight")
    say(f"\nWrote `{args.fig}`")


if __name__ == "__main__":
    main()
