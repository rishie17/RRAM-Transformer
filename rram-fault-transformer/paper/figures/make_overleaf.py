"""Paper assets for Overleaf, from data already on disk. No sampling, no training.

python -m paper.figures.make_overleaf

Reads NUMBERS.json (never writes it), benchmark/banks/{banks.pkl,stats.json}
and benchmark/pilot_raw.npz. Writes PDFs + 200-dpi PNG previews and
table_seeds.tex to paper/overleaf_out/.
"""

from __future__ import annotations

import json
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import config
from benchmark.pilot import bootstrap_paired
from paper.numbers import load
from scripts.finetune_rram import morans_i

OUT = "paper/overleaf_out"
W, HMAX = 3.5, 2.4  # IEEE single column, inches
# Okabe-Ito, colour-blind safe
BLUE, VERM, GREY = "#0072B2", "#D55E00", "#999999"
FAULT_COLOURS = {  # index order follows config.FAULT_TYPES
    "none": "#FFFFFF", "SA0": "#000000", "SA1": "#D55E00", "SA2": "#E69F00",
    "SA3": "#F0E442", "SW_slow": "#56B4E9", "SW_fast": "#0072B2",
    "Deep0": "#009E73", "Deep3": "#CC79A7", "Coupling": "#999999",
}
EXAMPLE_LEVELS = ["0.0", "0.2", "0.4"]  # of the pilot's 9-level sweep, dr 0.10

def get(key):
    """Full NUMBERS.json entry (value + metadata such as std, n). Read-only."""
    return load()[key]


plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "pdf.fonttype": 42, "axes.linewidth": 0.6,
})


def save(fig, name, out=None):
    out = out or OUT
    w, h = fig.get_size_inches()
    assert w <= W + 1e-6 and h <= HMAX + 1e-6, (name, w, h)
    fig.savefig(f"{out}/{name}.pdf")
    fig.savefig(f"{out}/{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {out}/{name}.pdf (+png), {w:.2f} x {h:.2f} in")


def tidy(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(width=0.6, length=2.5)


def label(ax, s):
    ax.set_title(s, loc="left", fontsize=8, pad=2)  # panel label, not a title


def fig_examples(banks):
    """Per level: the bank map whose own Moran's I is closest to the bank median."""
    none = config.FAULT_TYPE_TO_IDX["none"]
    cmap = ListedColormap([FAULT_COLOURS[t] for t in config.FAULT_TYPES])
    fig, axes = plt.subplots(1, len(EXAMPLE_LEVELS), figsize=(W, 1.9), layout="constrained")
    facts = []
    for i, (ax, lv) in enumerate(zip(axes, EXAMPLE_LEVELS)):
        maps = banks[f"gen_dr0.1_cl{lv}"]
        Is = np.array([morans_i(m != none) for m in maps])
        j = int(np.argmin(np.abs(Is - np.median(Is))))
        m = maps[j]
        dr = float((m != none).mean())
        # pcolormesh, not imshow: cells stay vector in the PDF
        ax.pcolormesh(m, cmap=cmap, vmin=-0.5, vmax=len(config.FAULT_TYPES) - 0.5,
                      rasterized=False)
        ax.invert_yaxis(); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.5)
        ax.set_xlabel(f"$d$ = {dr:.3f}\n$I$ = {Is[j]:.3f}", fontsize=7, labelpad=2, linespacing=1.1)
        label(ax, f"({'abc'[i]})")
        facts.append(dict(level=lv, index=j, dr=dr, I=float(Is[j]),
                          bank_median_I=float(np.median(Is)), n=len(maps)))
    handles = [Patch(facecolor=FAULT_COLOURS[t], edgecolor="#444444", lw=0.3,
                     label=t.replace("_", " ")) for t in config.FAULT_TYPES]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False,
               handlelength=0.9, handletextpad=0.3,
               columnspacing=0.7, fontsize=6.5)
    save(fig, "fig_examples")
    return facts


def fig_calibration():
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.75), layout="constrained")
    for ax, knob, name, lab in ((axes[0], "defect", "defect rate", "(a)"),
                                (axes[1], "clustering", "Moran's $I$", "(b)")):
        x = np.array(get(f"knob.{knob}_asked")["value"])
        g = get(f"knob.{knob}_got")
        y, e = np.array(g["value"]), np.array(g["std"])
        s = get(f"knob.{knob}_slope")
        lo, hi = min(x.min(), (y - e).min()), max(x.max(), (y + e).max())
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls="--", lw=0.7, color=GREY)
        ax.errorbar(x, y, yerr=e, fmt="o", ms=3, color=BLUE, lw=0.8, capsize=2)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        ax.set_xlabel(f"requested {name}"); ax.set_ylabel("produced")
        ax.text(0.04, 0.93, f"slope\n{s['value']:.3f} $\\pm$ {s['std']:.3f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=6.5)
        tidy(ax); label(ax, lab)
    save(fig, "fig_calibration")
    return {"n_seeds": get("knob.clustering_got")["n_seeds"]}


def pilot_panel(ax, path, legend=True):
    """Faint per-repeat points + mean +- 95% bootstrap CI (the pilot's own routine)."""
    r = np.load(path)
    x = r["produced_I"]
    cis = {}
    for key, name, c, dx in (("floor", "unmitigated", VERM, -0.002),
                             ("fault_aware", "fault-aware training", BLUE, 0.002)):
        y = r[key]  # (repeats, conditions)
        for row in y:
            ax.scatter(x + dx, row, s=3, color=c, alpha=0.25, lw=0)
        ci = np.array([bootstrap_paired(y[:, k]) for k in range(y.shape[1])])
        cis[key] = ci
        ax.errorbar(x + dx, ci[:, 0], yerr=[ci[:, 0] - ci[:, 1], ci[:, 2] - ci[:, 0]],
                    fmt="o-", ms=2.8, lw=0.8, capsize=1.8, color=c, label=name)
    ax.set_xlabel("produced map-level Moran's $I$")
    if legend:
        ax.legend(frameon=False, loc="lower left")
    tidy(ax)
    return {"repeats": int(r["floor"].shape[0]), "conditions": int(len(x)), "ci": cis}


def fig_main():
    stats = get("pilot.stats")
    assert stats["defect_rate"] == 0.05, "pilot_raw.npz is expected to hold the dr 0.05 run"
    assert np.allclose(np.load("benchmark/pilot_raw.npz")["floor"].mean(0),
                       get("pilot.floor_mean")["value"])
    fig, ax = plt.subplots(figsize=(W, 2.1), layout="constrained")
    m = pilot_panel(ax, "benchmark/pilot_raw.npz")
    ax.set_ylabel("accuracy (%)")
    save(fig, "fig_main")
    return m


def fig_pilot_panels(name, paths, out):
    """One panel per defect rate, side by side, shared styling with fig_main."""
    fig, axes = plt.subplots(1, len(paths), figsize=(W, 1.7), layout="constrained")
    res = {}
    for n, (ax, (lab, path)) in enumerate(zip(axes, paths)):
        res[lab] = pilot_panel(ax, path, legend=(n == 0))
        label(ax, f"({'ab'[n]}) {lab}")
    axes[0].set_ylabel("accuracy (%)")
    for ax in axes:
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
    axes[0].legend(frameon=False, loc="lower left", fontsize=6.5)
    save(fig, name, out)
    return res


METRICS = [  # NUMBERS key, label, decimals
    ("defect_rate_error", "Defect-rate error", 4),
    ("coupling_adjacency", "Coupling adjacency", 4),
    ("clustering_corr", "Clustering correlation", 4),
    ("clustering_slope", "Clustering slope", 3),
    ("fault_type_tv", "Fault-type TV distance", 4),
    ("sa1_sa0", "SA1:SA0 ratio", 2),
    ("epochs_to_stop", "Epochs to stop", 1),
]


def table_seeds(key="seeds", out=None, holm=False):
    t = get(f"{key}.table")
    npre, nscr = t["n_pretrained"], t["n_scratch"]
    v = t["value"]
    cols = "|l|c|c|c|c|" if holm else "|l|c|c|c|"
    head = (f"Metric & Pretrained ($n={npre}$) & Scratch ($n={nscr}$) & $p$"
            + (r" & Holm $p$" if holm else "") + r" \\")
    lines = [r"\begin{tabular}{" + cols + "}", r"\hline", head, r"\hline"]
    for k, name, d in METRICS:
        m = v[k]
        lines.append(f"{name} & ${m['pretrained_mean']:.{d}f} \\pm {m['pretrained_std']:.{d}f}$"
                     f" & ${m['scratch_mean']:.{d}f} \\pm {m['scratch_std']:.{d}f}$"
                     f" & {m['exact_p']:.3f}" + (f" & {m['holm_p']:.3f}" if holm else "")
                     + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    path = out or f"{OUT}/table_seeds.tex"
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {path}")


def table_seeds_e5(out):
    """Table I for the paper: pretrained vs both scratch arms, Holm-adjusted p."""
    A, B = get("seeds_n5.table"), get("seeds_lrmatched.table")
    for k, _, _ in METRICS:  # same pretrained checkpoints, same eval seed
        assert abs(A["value"][k]["pretrained_mean"] - B["value"][k]["pretrained_mean"]) < 1e-9, k
    f = lambda m, s_, d: f"${m:.{d}f}\\pm{s_:.{d}f}$"
    lines = [r"\begin{tabular}{|l|c|c|c|c|c|}", r"\hline",
             r"& Pretrained & \multicolumn{2}{c|}{Scratch, body lr $3{\times}10^{-5}$}"
             r" & \multicolumn{2}{c|}{Scratch, body lr $10^{-4}$} \\",
             r"Metric & & mean & $p_\text{Holm}$ & mean & $p_\text{Holm}$ \\", r"\hline"]
    for k, name, d in METRICS:
        a_, b_ = A["value"][k], B["value"][k]
        lines.append(f"{name} & {f(a_['pretrained_mean'], a_['pretrained_std'], d)}"
                     f" & {f(a_['scratch_mean'], a_['scratch_std'], d)} & {a_['holm_p']:.3f}"
                     f" & {f(b_['scratch_mean'], b_['scratch_std'], d)} & {b_['holm_p']:.3f} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {out}")


def bank_invariance(stats):
    """Fill item 3: produced dr and I per clustering condition at dr 0.10."""
    rows = [(k, s["defect_rate"], s["morans_i"]) for k, s in stats.items()
            if k.startswith("gen_dr0.1_")]
    for k, d, i in rows:
        print(f"  {k:20s} dr {d:.5f}  I {i:.4f}")
    print(f"  max |dr - 0.10| = {max(abs(d - 0.10) for _, d, _ in rows):.5f}; "
          f"I {min(i for *_, i in rows):.4f} - {max(i for *_, i in rows):.4f}")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    with open("benchmark/banks/banks.pkl", "rb") as f:
        banks = pickle.load(f)
    with open("benchmark/banks/stats.json") as f:
        stats = json.load(f)
    print(json.dumps(fig_examples(banks), indent=1))
    print(fig_calibration())
    m = fig_main()
    print({k: np.round(v, 2).tolist() for k, v in m["ci"].items()})
    table_seeds()
    bank_invariance(stats)


def strengthen() -> None:
    out = "paper/strengthen"
    os.makedirs(out, exist_ok=True)
    for name, runs in (
        ("fig_main", [("dr 0.05", "benchmark/pilot_raw.npz"),
                      ("dr 0.10", "benchmark/pilot_raw_dr0.1_rerun.npz")]),
        ("fig_fmnist", [("dr 0.05", "benchmark/pilot_raw_fmnist_dr0.05.npz"),
                        ("dr 0.10", "benchmark/pilot_raw_fmnist_dr0.1.npz")])):
        res = fig_pilot_panels(name, runs, out)
        for lab, m in res.items():
            print(name, lab, {k: np.round(v[:, 0], 2).tolist() for k, v in m["ci"].items()})


if __name__ == "__main__":
    if "--table-e5" in sys.argv:
        table_seeds_e5("paper/iscas2027/table_seeds.tex")
    else:
        strengthen() if "--strengthen" in sys.argv else main()
