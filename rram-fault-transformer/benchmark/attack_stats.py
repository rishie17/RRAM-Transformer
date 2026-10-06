"""Statistics for X1-X4, exactly as pre-registered in paper/attack/PREREG.md.

X1 (seed 0): Delta_perm(0.40) = orig - perm at the last level, paired bootstrap over repeats
   (pilot.bootstrap_paired, 2000, seed 0); secondary slope per 0.1 I of mean(orig_c - perm_c)
   on produced I (pilot.bootstrap_slope).
X2: hierarchical bootstrap, 10,000 resamples, seed 0: networks (5) with replacement, then repeats
   (12) within each drawn network; stats on pooled rows: (a) Delta(0.40-0.00), (b) Delta_perm(0.40),
   (c) OLS slope per 0.1 I of pooled per-level means. Between-network s.d. of per-network estimates.
X3: per (bank, network) Delta(0.40-0.00) = mean over repeats; two-level bootstrap banks (3) then
   networks (5), 10,000, seed 0; bank-to-bank s.d. of network-mean Delta. Original bank from X2.
X4: per network slope_FA-clustered - slope_FA-iid (per 0.1 I), hierarchical bootstrap with networks
   and repeats resampled jointly for both arms. Secondary Delta(0.40-0.00) per arm, clean accuracy.

python -m benchmark.attack_stats            # print only
python -m benchmark.attack_stats --write    # final run: write NUMBERS keys
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.pilot import bootstrap_paired, bootstrap_slope
from paper.numbers import put

RAW = "benchmark/attack_raw"
SEEDS = range(5)
B = 10_000
SCHEMES = ("floor", "fa")


def load(tag):
    p = f"{RAW}/{tag}.npz"
    return np.load(p) if os.path.exists(p) else None


def slope01(x, Y):
    """OLS slope per 0.1 I of each row of Y (..., L) on fixed x (L,)."""
    xc = x - x.mean()
    return 0.1 * ((Y - Y.mean(-1, keepdims=True)) * xc).sum(-1) / (xc ** 2).sum()


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def hier(data, stat, seed=0):
    """data: (nets, reps, ...) -> point estimate, CI, between-network s.d."""
    rng = np.random.default_rng(seed)
    n, r = data.shape[:2]
    ni = rng.integers(0, n, (B, n))
    ri = rng.integers(0, r, (B, n, r))
    boot = stat(data[ni[:, :, None], ri].reshape(B, n * r, *data.shape[2:]))
    point = float(stat(data.reshape(1, n * r, *data.shape[2:]))[0])
    per_net = [float(stat(data[k][None])[0]) for k in range(n)]
    return {"estimate": point, "ci": ci(boot), "between_network_sd": float(np.std(per_net, ddof=1)),
            "per_network": per_net}


def x1(out):
    res = {}
    for dr in (0.05, 0.1):
        d = load(f"x2_s0_dr{dr}")
        if d is None:
            continue
        x = d["produced_I_orig"]
        res[f"dr{dr}"] = {}
        for s in SCHEMES:
            m, lo, hi = bootstrap_paired(d[f"{s}_orig"][:, -1] - d[f"{s}_perm"][:, -1])
            sl, slo, shi = bootstrap_slope(x, d[f"{s}_orig"] - d[f"{s}_perm"])
            res[f"dr{dr}"][s] = {"delta_perm_0.40": [m, lo, hi],
                                 "excludes_zero": bool(hi < 0 or lo > 0),
                                 "diff_slope_per_0.1I": [0.1 * sl, 0.1 * slo, 0.1 * shi]}
            print(f"X1 dr{dr} {s}: Delta_perm {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  "
                  f"slope(orig-perm) {0.1*sl:+.2f} [{0.1*slo:+.2f}, {0.1*shi:+.2f}] per 0.1 I")
    if res:
        out["attack.x1_perm_control"] = res


def stack(tags, key):
    ds = [load(t) for t in tags]
    if any(d is None for d in ds):
        return None, None
    return np.stack([d[key] for d in ds]), ds


def x2(out, dr=0.05):
    tags = [f"x2_s{s}_dr{dr}" for s in SEEDS]
    res = {}
    for s in SCHEMES:
        orig, ds = stack(tags, f"{s}_orig")
        if orig is None:
            return
        perm, _ = stack(tags, f"{s}_perm")
        x = ds[0]["produced_I_orig"]
        both = np.stack([orig, perm], -1)  # (nets, reps, L, 2)
        res[s] = {
            "delta_0.40_0.00": hier(orig, lambda Z: Z[..., -1].mean(1) - Z[..., 0].mean(1)),
            "delta_perm_0.40": hier(both, lambda Z: Z[..., -1, 0].mean(1) - Z[..., -1, 1].mean(1)),
            "slope_per_0.1I": hier(orig, lambda Z: slope01(x, Z.mean(1))),
        }
        for k, v in res[s].items():
            print(f"X2 dr{dr} {s} {k}: {v['estimate']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]  "
                  f"between-net sd {v['between_network_sd']:.2f}")
    res["clean"] = [float(d["clean"]) for d in ds]
    res["fa_clean"] = [float(d["fa_clean"]) for d in ds]
    out[f"attack.x2_networks_dr{dr}"] = res


def x3(out):
    res = {}
    for s in SCHEMES:
        per = []  # (bank, net)
        perm_per = []
        orig_x2, _ = stack([f"x2_s{n}_dr0.05" for n in SEEDS], f"{s}_orig")
        perm_x2, _ = stack([f"x2_s{n}_dr0.05" for n in SEEDS], f"{s}_perm")
        if orig_x2 is None:
            return
        per.append(orig_x2[..., -1].mean(1) - orig_x2[..., 0].mean(1))
        perm_per.append(orig_x2[..., -1].mean(1) - perm_x2[..., -1].mean(1))
        for b in ("x3b1", "x3b2"):
            o, _ = stack([f"{b}_s{n}" for n in SEEDS], f"{s}_orig")
            p, _ = stack([f"{b}_s{n}" for n in SEEDS], f"{s}_perm")
            if o is None:
                return
            per.append(o[..., -1].mean(1) - o[..., 0].mean(1))
            perm_per.append(o[..., -1].mean(1) - p[..., -1].mean(1))
        per, perm_per = np.array(per), np.array(perm_per)  # (3, 5)
        rng = np.random.default_rng(0)
        bi = rng.integers(0, 3, (B, 3))
        ni = rng.integers(0, 5, (B, 3, 5))
        boot = per[bi[:, :, None], ni].mean((1, 2))
        res[s] = {"delta_0.40_0.00": float(per.mean()), "ci": ci(boot),
                  "bank_sd": float(per.mean(1).std(ddof=1)),
                  "per_bank": per.mean(1).tolist(), "delta_perm_per_bank": perm_per.mean(1).tolist()}
        print(f"X3 {s}: Delta {per.mean():+.2f} [{res[s]['ci'][0]:+.2f}, {res[s]['ci'][1]:+.2f}]  "
              f"bank sd {res[s]['bank_sd']:.2f}  per bank {np.round(per.mean(1), 2).tolist()}  "
              f"Delta_perm per bank {np.round(perm_per.mean(1), 2).tolist()}")
    out["attack.x3_banks"] = res


def x4(out):
    c, dc = stack([f"x4_s{n}" for n in SEEDS], "fa_orig")
    i, di = stack([f"x2_s{n}_dr0.05" for n in SEEDS], "fa_orig")
    if c is None or i is None:
        return
    x = dc[0]["produced_I_orig"]
    both = np.stack([c, i], -1)
    res = {"slope_diff_clustered_minus_iid": hier(
        both, lambda Z: slope01(x, Z[..., 0].mean(1)) - slope01(x, Z[..., 1].mean(1)))}
    res["slope_clustered"] = hier(c, lambda Z: slope01(x, Z.mean(1)))
    res["slope_iid"] = hier(i, lambda Z: slope01(x, Z.mean(1)))
    res["delta_clustered"] = hier(c, lambda Z: Z[..., -1].mean(1) - Z[..., 0].mean(1))
    res["delta_iid"] = hier(i, lambda Z: Z[..., -1].mean(1) - Z[..., 0].mean(1))
    res["fa_clean_clustered"] = [float(d["fa_clean"]) for d in dc]
    res["fa_clean_iid"] = [float(d["fa_clean"]) for d in di]
    fl_c, _ = stack([f"x4_s{n}" for n in SEEDS], "floor_orig")
    fl_i, _ = stack([f"x2_s{n}_dr0.05" for n in SEEDS], "floor_orig")
    res["unmitigated_identical_to_x2"] = bool(np.array_equal(fl_c, fl_i))
    res["unmitigated_max_abs_diff"] = float(np.abs(fl_c - fl_i).max())
    for k in ("slope_diff_clustered_minus_iid", "slope_clustered", "slope_iid", "delta_clustered", "delta_iid"):
        v = res[k]
        print(f"X4 {k}: {v['estimate']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
    print(f"X4 FA clean: clustered {np.mean(res['fa_clean_clustered']):.2f} +- {np.std(res['fa_clean_clustered'], ddof=1):.2f}, "
          f"iid {np.mean(res['fa_clean_iid']):.2f} +- {np.std(res['fa_clean_iid'], ddof=1):.2f}; "
          f"unmitigated identical to X2: {res['unmitigated_identical_to_x2']} (max diff {res['unmitigated_max_abs_diff']})")
    out["attack.x4_clustered_fa"] = res


def x5(out):
    """Simulator banks vs the generator curve at the same produced I (network seed 0)."""
    sim, gen = load("x5_s0"), load("x2_s0_dr0.05")
    if sim is None or gen is None:
        return
    xg, xs = gen["produced_I_orig"], sim["produced_I_orig"]
    res = {}
    for s in SCHEMES:
        G, S = gen[f"{s}_orig"], sim[f"{s}_orig"]
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(G), (2000, len(G)))
        gboot = np.array([np.interp(xs, xg, G[i].mean(0)) for i in idx])  # (2000, n_sim)
        res[s] = []
        for k in range(len(xs)):
            m, lo, hi = bootstrap_paired(S[:, k])
            gi = float(np.interp(xs[k], xg, G.mean(0)))
            res[s].append({"sim_bank": str(sim["keys"][k]), "produced_I": float(xs[k]),
                           "sim_acc": [m, lo, hi], "gen_acc_interp": [gi, *ci(gboot[:, k])]})
            print(f"X5 {s} {sim['keys'][k]}: I {xs[k]:.3f}  sim {m:.2f} [{lo:.2f}, {hi:.2f}]  "
                  f"gen@I {gi:.2f} [{ci(gboot[:, k])[0]:.2f}, {ci(gboot[:, k])[1]:.2f}]")
    out["attack.x5_simulator_overlay"] = res


def main() -> None:
    out = {}
    x1(out)
    x2(out, 0.05)
    x2(out, 0.1)
    x3(out)
    x4(out)
    x5(out)
    # Keys are written once, by the final --write run, so no key is ever overwritten.
    if "--write" in sys.argv:
        for k, v in out.items():
            put(k, v)
        print("wrote", sorted(out))


if __name__ == "__main__" and "--fig" not in sys.argv:
    main()


def figure(out_dir="paper/attack"):
    """(a) X2 dr 0.05: original vs permuted maps per level; (b) X4: FA-iid vs FA-clustered.
    Markers: mean over 5 networks x 12 repeats; bars: per-level hierarchical bootstrap 95% CI."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, ".")
    from paper.figures import make_overleaf as mo  # rcParams (STIX serif, TrueType), palette, save()

    def levels(tags, key):
        Z, ds = stack(tags, key)
        rng = np.random.default_rng(0)
        n, r = Z.shape[:2]
        ni, ri = rng.integers(0, n, (B, n)), rng.integers(0, r, (B, n, r))
        boot = Z[ni[:, :, None], ri].reshape(B, n * r, -1).mean(1)
        return Z.reshape(n * r, -1).mean(0), np.percentile(boot, [2.5, 97.5], 0), ds[0]["produced_I_orig"]

    x2 = [f"x2_s{n}_dr0.05" for n in SEEDS]
    fig, axes = plt.subplots(1, 2, figsize=(mo.W, 2.3), layout="constrained")
    for key, lab, c, ls in (("floor_orig", "unmitigated", mo.VERM, "-"), ("floor_perm", "unmitigated, permuted", mo.VERM, "--"),
                            ("fa_orig", "fault-aware", mo.BLUE, "-"), ("fa_perm", "fault-aware, permuted", mo.BLUE, "--")):
        m, (lo, hi), x = levels(x2, key)
        axes[0].errorbar(x, m, yerr=[m - lo, hi - m], fmt="o", ls=ls, ms=2.5, lw=0.8, capsize=1.5,
                         color=c, mfc="white" if "perm" in key else c, label=lab)
    for tags, key, lab, c in ((x2, "fa_orig", "FA, i.i.d. training", mo.BLUE),
                              ([f"x4_s{n}" for n in SEEDS], "fa_orig", "FA, clustered training", "#009E73")):
        m, (lo, hi), x = levels(tags, key)
        axes[1].errorbar(x, m, yerr=[m - lo, hi - m], fmt="o-", ms=2.5, lw=0.8, capsize=1.5, color=c, label=lab)
    for ax, lab in zip(axes, ("(a)", "(b)")):
        ax.set_xlabel("produced map-level Moran's $I$")
        mo.tidy(ax); mo.label(ax, lab)
        if lab == "(b)":
            ax.legend(frameon=False, fontsize=5.5, loc="lower left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False, fontsize=5.5,
               columnspacing=0.8, handlelength=1.8)
    axes[0].set_ylabel("accuracy (%)")
    mo.save(fig, "fig_attack", out_dir)


if __name__ == "__main__" and "--fig" in sys.argv:
    figure()
