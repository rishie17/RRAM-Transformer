"""The pilot — does spatial clustering change how fault-tolerance schemes perform?

Paired design: within a repeat the network instance, the tile positions and the
seed are fixed, so the only thing that differs across conditions is the bank.
That pairing is what lets a 0.40-vs-0.00 difference be read as an effect of
clustering rather than of run-to-run noise.

python -m benchmark.pilot --repeats 10
"""

from __future__ import annotations

import argparse
import json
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
from benchmark.inject import IDX, TILE, apply_faults, tile_grid
from benchmark.sampling import morans_i
from benchmark.run_night1 import MLP, accuracy, eval_with_weights, mnist, train
from paper.numbers import put

REPORT = "sprint/PILOT_REPORT.md"
CLUSTERINGS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
FLOOR, FA, REF = "#3b7dd8", "#c8553d", "#6b7280"
NONE = IDX["none"]


def say(*lines):
    text = "\n".join(str(l) for l in lines)
    print(text, flush=True)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "a") as f:
        f.write(text + "\n")


def draw_plane(shape, bank, order, cursor):
    """Tile a weight matrix, drawing maps WITHOUT replacement within one draw.

    `order` is a fixed permutation of the bank and `cursor` the position in it,
    so the same tile slots get the same bank indices across conditions — the
    pairing.
    """
    rows, cols = shape
    nr, nc = tile_grid(rows, cols)
    plane = np.zeros((nr * TILE, nc * TILE), dtype=np.int8)
    k = cursor
    for i in range(nr):
        for j in range(nc):
            plane[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE] = \
                bank[order[k % len(order)]]
            k += 1
    return plane[:rows, :cols], k


def faulty_pair(W, bank, order, cursor):
    """Differential pair: positive and negative arrays, independent maps."""
    pos, neg = np.clip(W, 0, None), np.clip(-W, 0, None)
    fp, cursor = draw_plane(W.shape, bank, order, cursor)
    fn, cursor = draw_plane(W.shape, bank, order, cursor)
    return apply_faults(pos, fp) - apply_faults(neg, fn), fp, cursor


def bank_moran(bank, n=100):
    return float(np.nanmean([morans_i(m != NONE) for m in bank[:n]]))


def bootstrap_slope(x, ys, n_boot=2000, seed=0):
    """Slope of accuracy vs produced Moran's I, resampling REPEATS not points."""
    rng = np.random.default_rng(seed)
    ys = np.asarray(ys)                      # (repeats, conditions)
    slopes = []
    for _ in range(n_boot):
        idx = rng.integers(0, ys.shape[0], ys.shape[0])
        slopes.append(np.polyfit(x, ys[idx].mean(0), 1)[0])
    s = np.polyfit(x, ys.mean(0), 1)[0]
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    return float(s), float(lo), float(hi)


def bootstrap_paired(diffs, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(diffs)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--banks", default="benchmark/banks/banks.pkl")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--defect-rate", type=float, default=0.10)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--fa-epochs", type=int, default=4)
    # --tag keeps a run's report, raw arrays and NUMBERS keys separate, so a
    # second rate or dataset cannot overwrite the first (pilot.* stays dr 0.05).
    p.add_argument("--tag", default="")
    # Extra banks run AFTER the clustering sweep inside the same per-repeat RNG,
    # so the sweep's results are unchanged and each extra is paired by repeat.
    p.add_argument("--extra", nargs="*", default=[])
    args = p.parse_args()
    global REPORT
    if args.tag:
        REPORT = f"sprint/PILOT_REPORT_{args.tag}.md"
    key = f"pilot_{args.tag}" if args.tag else "pilot"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()[:10]
    with open(args.banks, "rb") as f:
        banks = pickle.load(f)
    dr = args.defect_rate
    keys = [f"gen_dr{dr}_cl{c}" for c in CLUSTERINGS]
    keys = [k for k in keys if k in banks]
    say(f"\n# Pilot — does clustering change scheme performance?\n",
        f"{time.strftime('%Y-%m-%d %H:%M')} · commit {commit} · defect rate {dr} · "
        f"{args.repeats} repeats · paired design · device {dev}\n")
    say(f"Banks: {len(keys)} clustering levels, "
        f"{len(banks[keys[0]])} maps each. Schemes: **floor** (no mitigation) and "
        f"**fault-aware training**. The Yadav grouping remap is excluded — our "
        f"harness never reproduced his published floors and that gate was closed "
        f"unresolved.\n")

    X, y, Xt, yt = mnist(dev)
    produced_I = [bank_moran(banks[k]) for k in keys]
    say("| requested clustering | " + " | ".join(f"{c:.2f}" for c in CLUSTERINGS) + " |")
    say("|---|" + "---|" * len(CLUSTERINGS))
    say("| produced Moran's I | " + " | ".join(f"{v:.3f}" for v in produced_I) + " |\n")

    # ---- fault-aware network: trained ONCE on i.i.d. faults at this rate,
    # then evaluated on every bank. That is the scheme's real use -- hardened
    # in advance against an assumed distribution, not retrained per condition.
    torch.manual_seed(0)
    base = MLP().to(dev)
    clean = train(base, X, y, Xt, yt, args.epochs)
    say(f"Clean MLP accuracy **{clean*100:.2f}%**")

    iid = banks[f"iid_dr{dr}"]

    def fault_aware_train(model, epochs, lr=1e-3, bs=128):
        """Noisy-forward training: faults are applied for the forward pass, then
        the clean weights are restored before the optimiser step.

        Writing the faulty weights in permanently — which an inject-only hook
        does — destroys the network instead of hardening it; it trained to
        chance accuracy that way.
        """
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        g = np.random.default_rng(0)
        n = len(X)
        for _ in range(epochs):
            perm = torch.randperm(n, device=X.device)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                opt.zero_grad(set_to_none=True)
                clean_w = {}
                with torch.no_grad():
                    for nm in ("fc1", "fc2"):
                        p_ = getattr(model, nm).weight
                        clean_w[nm] = p_.detach().clone()
                        o = g.permutation(len(iid))
                        fw, _, _ = faulty_pair(p_.detach().cpu().numpy(), iid, o, 0)
                        p_.copy_(torch.as_tensor(fw, dtype=torch.float32, device=dev))
                loss = torch.nn.functional.cross_entropy(model(X[idx]), y[idx])
                loss.backward()
                with torch.no_grad():
                    for nm in ("fc1", "fc2"):
                        getattr(model, nm).weight.copy_(clean_w[nm])
                opt.step()
        return accuracy(model, Xt, yt)

    torch.manual_seed(0)
    fa = MLP().to(dev)
    fa.load_state_dict(base.state_dict())
    fa_clean = fault_aware_train(fa, args.fa_epochs)
    if 9.5 <= fa_clean * 100 <= 11.5:
        say(f"\n**ABORT — fault-aware network trained to chance "
            f"({fa_clean*100:.2f}%).** Degenerate; not reporting downstream.")
        sys.exit(1)
    say(f"Fault-aware network clean accuracy **{fa_clean*100:.2f}%** "
        f"(trained with i.i.d. fault injection at rate {dr})\n")

    W1 = base.fc1.weight.detach().cpu().numpy()
    W2 = base.fc2.weight.detach().cpu().numpy()
    F1 = fa.fc1.weight.detach().cpu().numpy()
    F2 = fa.fc2.weight.detach().cpu().numpy()

    res = {"floor": np.zeros((args.repeats, len(keys))),
           "fault_aware": np.zeros((args.repeats, len(keys)))}
    ext = {s_: np.zeros((args.repeats, len(args.extra))) for s_ in res}
    for r in range(args.repeats):
        rng = np.random.default_rng(1000 + r)      # fixed per repeat
        for ci, k in enumerate(keys + args.extra):
            out = res if ci < len(keys) else ext
            ci = ci if ci < len(keys) else ci - len(keys)
            bank = banks[k]
            order = rng.permutation(len(bank))     # same slots across conditions
            f1, _, cur = faulty_pair(W1, bank, order, 0)
            f2, _, _ = faulty_pair(W2, bank, order, cur)
            out["floor"][r, ci] = eval_with_weights(
                base, {"fc1.weight": f1, "fc2.weight": f2}, Xt, yt) * 100
            g1, _, cur = faulty_pair(F1, bank, order, 0)
            g2, _, _ = faulty_pair(F2, bank, order, cur)
            out["fault_aware"][r, ci] = eval_with_weights(
                fa, {"fc1.weight": g1, "fc2.weight": g2}, Xt, yt) * 100
        print(f"  repeat {r+1}/{args.repeats}", flush=True)

    # ---- reference banks
    refs = {}
    for name in (f"iid_dr{dr}", f"sim_dr{dr}"):
        vals = []
        for r in range(args.repeats):
            rng = np.random.default_rng(2000 + r)
            o = rng.permutation(len(banks[name]))
            f1, _, cur = faulty_pair(W1, banks[name], o, 0)
            f2, _, _ = faulty_pair(W2, banks[name], o, cur)
            vals.append(eval_with_weights(
                base, {"fc1.weight": f1, "fc2.weight": f2}, Xt, yt) * 100)
        refs[name] = (float(np.mean(vals)), float(np.std(vals, ddof=1)))

    say("## Accuracy after faults (mean ± s.d. over repeats)\n")
    say("| clustering | produced I | floor | fault-aware |", "|---|---|---|---|")
    flagged = []
    for ci, (c, mi) in enumerate(zip(CLUSTERINGS, produced_I)):
        f_m, f_s = res["floor"][:, ci].mean(), res["floor"][:, ci].std(ddof=1)
        a_m, a_s = res["fault_aware"][:, ci].mean(), res["fault_aware"][:, ci].std(ddof=1)
        if clean * 100 - f_m < 2:
            flagged.append(c)
        say(f"| {c:.2f} | {mi:.3f} | {f_m:.2f} ± {f_s:.2f} | {a_m:.2f} ± {a_s:.2f} |")
    for name, (m, s) in refs.items():
        say(f"| *{name}* | — | {m:.2f} ± {s:.2f} | — |")
    if flagged:
        say(f"\n**Flagged:** clean − faulty < 2 points at clustering {flagged} — "
            f"recovery is unstable there and should not be read.")

    say("\n## Statistics\n")
    say("| scheme | slope (acc per unit Moran's I) | 95% CI | excludes 0? |",
        "|---|---|---|---|")
    stats_out = {}
    for scheme, ys in res.items():
        s, lo, hi = bootstrap_slope(produced_I, ys)
        excl = (lo > 0) or (hi < 0)
        stats_out[scheme] = {"slope": s, "ci": [lo, hi], "excludes_zero": bool(excl)}
        say(f"| {scheme} | {s:+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
            f"**{'YES' if excl else 'no'}** |")

    say("\n| scheme | paired Δ (clustering 0.40 − 0.00) | 95% CI | excludes 0? |",
        "|---|---|---|---|")
    for scheme, ys in res.items():
        d, lo, hi = bootstrap_paired(ys[:, -1] - ys[:, 0])
        excl = (lo > 0) or (hi < 0)
        stats_out[scheme]["paired_diff"] = d
        stats_out[scheme]["paired_ci"] = [lo, hi]
        stats_out[scheme]["paired_excludes_zero"] = bool(excl)
        say(f"| {scheme} | {d:+.2f} pts | [{lo:+.2f}, {hi:+.2f}] | "
            f"**{'YES' if excl else 'no'}** |")

    # ---- difference of differences: does clustering hurt the two schemes by
    # different amounts? If so, evaluating a scheme only on i.i.d. faults
    # misstates its value, which is the practical case for the generator.
    d_floor = res["floor"][:, -1] - res["floor"][:, 0]
    d_fa = res["fault_aware"][:, -1] - res["fault_aware"][:, 0]
    dod, dod_lo, dod_hi = bootstrap_paired(d_floor - d_fa)
    # Absolute points are not directly comparable across schemes: the floor sits
    # near 60% and the fault-aware arm near 88%, so the same point loss is a
    # different share of what each had to lose. The relative form divides by the
    # accuracy each retained at zero clustering.
    r_floor = d_floor / res["floor"][:, 0] * 100
    r_fa = d_fa / res["fault_aware"][:, 0] * 100
    rdod, rdod_lo, rdod_hi = bootstrap_paired(r_floor - r_fa)
    say("\n## Difference of differences — does clustering hurt the schemes unequally?\n")
    say("| form | floor Δ | fault-aware Δ | difference | 95% CI | excludes 0? |",
        "|---|---|---|---|---|---|")
    say(f"| absolute (pts) | {d_floor.mean():+.2f} | {d_fa.mean():+.2f} | "
        f"{dod:+.2f} | [{dod_lo:+.2f}, {dod_hi:+.2f}] | "
        f"**{'YES' if (dod_lo > 0 or dod_hi < 0) else 'no'}** |")
    say(f"| relative (% of its own) | {r_floor.mean():+.2f}% | {r_fa.mean():+.2f}% | "
        f"{rdod:+.2f} | [{rdod_lo:+.2f}, {rdod_hi:+.2f}] | "
        f"**{'YES' if (rdod_lo > 0 or rdod_hi < 0) else 'no'}** |")
    dod_sig = (dod_lo > 0 or dod_hi < 0) and (rdod_lo > 0 or rdod_hi < 0)
    say(f"\n**{'Both forms significant' if dod_sig else 'Not significant in both forms'}.** "
        f"{'Clustering hurts the unmitigated network more than the hardened one, so a '
           'scheme evaluated only on i.i.d. faults would have its benefit understated.'
           if dod_sig else 'The claim that clustering changes the ranking between schemes '
           'is not supported; report only the within-scheme effects.'}")
    stats_out["difference_of_differences"] = {
        "absolute": dod, "absolute_ci": [dod_lo, dod_hi],
        "relative": rdod, "relative_ci": [rdod_lo, rdod_hi],
        "significant_both_forms": bool(dod_sig)}
    # Keyed by defect rate: a fixed filename meant the 0.05 run silently
    # overwrote the 0.10 arrays, leaving that run unverifiable from raw data.
    raw = f"benchmark/pilot_raw_{args.tag}.npz" if args.tag else f"benchmark/pilot_raw_dr{dr}.npz"
    assert not os.path.exists(raw), f"{raw} exists; refusing to overwrite raw data"
    np.savez(raw, floor=res["floor"], fault_aware=res["fault_aware"],
             produced_I=np.array(produced_I), clean=clean * 100, fa_clean=fa_clean * 100,
             **{f"extra_{s_}": v for s_, v in ext.items()},
             extra_names=np.array(args.extra),
             extra_I=np.array([bank_moran(banks[e]) for e in args.extra]))
    say(f"\nRaw per-repeat arrays: `{raw}`")

    # ---- extra banks vs the sweep's first condition, paired by repeat
    if args.extra:
        say("\n## Extra banks vs clustering 0.00 (paired by repeat)\n")
        say("| bank | produced I | scheme | bank acc [95% CI] | clustering-0.00 acc [95% CI] "
            "| paired Δ (bank − 0.00) [95% CI] | excludes 0? |", "|---|---|---|---|---|---|---|")
        stats_out["extra"] = {}
        for ei, e in enumerate(args.extra):
            eI = bank_moran(banks[e])
            stats_out["extra"][e] = {"produced_I": eI}
            for scheme in res:
                a = bootstrap_paired(ext[scheme][:, ei])
                b = bootstrap_paired(res[scheme][:, 0])
                d = bootstrap_paired(ext[scheme][:, ei] - res[scheme][:, 0])
                excl = d[1] > 0 or d[2] < 0
                stats_out["extra"][e][scheme] = {"acc": list(a), "acc_cl0": list(b),
                                                 "paired_diff": list(d), "excludes_zero": bool(excl)}
                say(f"| {e} | {eI:.3f} | {scheme} | {a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}] | "
                    f"{b[0]:.2f} [{b[1]:.2f}, {b[2]:.2f}] | {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}] | "
                    f"**{'YES' if excl else 'no'}** |")

    any_effect = any(v.get("excludes_zero") or v.get("paired_excludes_zero")
                     for v in stats_out.values() if isinstance(v, dict))
    say(f"\n## Verdict\n")
    if any_effect:
        say("**Clustering changes scheme performance at this defect rate.** At "
            "least one CI excludes zero; read the direction off the slope sign.")
    else:
        say("**Null result.** No CI excludes zero: at this defect rate, spatial "
            "clustering does not measurably change how these schemes perform. "
            "This is a valid outcome and is reported as one — the paper's claim "
            "stays controllability-first.")

    # Checked for EVERY scheme, not just the floor: the first run passed this
    # guard while the fault-aware arm sat at 9-11%, because only floor was tested.
    bad = []
    for scheme, ys in res.items():
        m = ys.mean(0)
        if any(9.5 <= v <= 11.5 for v in m):
            bad.append(f"{scheme}: chance-band value")
        if m.std() < 0.1:
            bad.append(f"{scheme}: flat (std {m.std():.4f})")
        if not np.all(np.isfinite(m)):
            bad.append(f"{scheme}: non-finite")
    say(f"\nDegenerate-output guard (all schemes): "
        f"**{'FAIL — ' + '; '.join(bad) if bad else 'PASS'}**")
    for scheme, ys in res.items():
        m = ys.mean(0)
        say(f"- {scheme}: std {m.std():.3f} pts, range {m.min():.2f}–{m.max():.2f}")
    if bad:
        say("\nA degenerate arm invalidates its statistics above. Not reporting "
            "a verdict from it.")

    put(f"{key}.clean_accuracy", clean * 100)
    put(f"{key}.fault_aware_clean_accuracy", fa_clean * 100)
    put(f"{key}.produced_morans", produced_I, requested=list(CLUSTERINGS))
    put(f"{key}.floor_mean", res["floor"].mean(0).tolist(),
        std=res["floor"].std(0, ddof=1).tolist())
    put(f"{key}.fault_aware_mean", res["fault_aware"].mean(0).tolist(),
        std=res["fault_aware"].std(0, ddof=1).tolist())
    put(f"{key}.stats", stats_out, repeats=args.repeats, defect_rate=dr,
        dataset=os.environ.get("RRAM_MNIST_DIR", "~/.cache/mnist"), raw=raw)
    put(f"{key}.reference_banks", {k: v for k, v in refs.items()})
    put(f"{key}.any_effect", bool(any_effect))
    if args.tag:
        return  # fig_pilot.png is superseded; tagged runs leave it alone

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for scheme, color, mk in (("floor", FLOOR, "o"), ("fault_aware", FA, "^")):
        m = res[scheme].mean(0)
        s = res[scheme].std(0, ddof=1)
        ax.plot(produced_I, m, mk + "-", color=color, lw=1.8, ms=4,
                label=scheme.replace("_", "-"))
        ax.fill_between(produced_I, m - s, m + s, color=color, alpha=0.18, lw=0)
    ax.set_xlabel("produced Moran's $I$", fontsize=8)
    ax.set_ylabel("accuracy after faults (%)", fontsize=8)
    ax.set_title(f"Defect rate {dr}, {args.repeats} paired repeats",
                 fontsize=9, fontweight="bold")
    ax.legend(frameon=False, fontsize=7)
    ax.tick_params(labelsize=8)
    ax.grid(color="#eceff2", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    os.makedirs("paper/figures", exist_ok=True)
    fig.savefig("paper/figures/fig_pilot.png", dpi=300, bbox_inches="tight")
    say(f"\nWrote `paper/figures/fig_pilot.png`")


if __name__ == "__main__":
    main()
