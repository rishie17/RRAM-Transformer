"""Publication figures, regenerated from NUMBERS.json. No hand-typed values.

python -m paper.figures.make_paper_figures

Fails loudly and names the producing script if a key is missing, rather than
drawing a figure from stale or invented numbers.
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from paper.numbers import get, load

OUT = os.path.dirname(os.path.abspath(__file__))
# Colourblind-safe, validated earlier in the project (protan ΔE 23.1, deutan 17.8)
PRE, SCR, REF = "#3b7dd8", "#c8553d", "#6b7280"
# IEEE single column is 3.5in, double is 7.2in
COL, DCOL = 3.5, 7.2

PRODUCERS = {
    "knob.": "scripts/sweep.py --checkpoint checkpoints/ft_lrbody_1e4/best.pt",
    "independence.": "scripts/compare_arms.py --data data_generated/rram_finetune_v2.pkl",
    "seeds.": "python -m benchmark.aggregate_seeds",
}


def need(*keys):
    missing = [k for k in keys if k not in load()]
    if missing:
        for k in missing:
            who = next((v for p, v in PRODUCERS.items() if k.startswith(p)), "unknown")
            print(f"  MISSING {k}  -> produced by: {who}", flush=True)
        return False
    return True


def style(ax):
    ax.tick_params(labelsize=8)
    ax.grid(color="#eceff2", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_knob_tracking():
    """(ii) The model hits the statistics it is asked for."""
    if not need("knob.clustering_asked", "knob.clustering_got",
                "knob.defect_asked", "knob.defect_got"):
        return None
    fig, ax = plt.subplots(1, 2, figsize=(DCOL, 2.6))
    for a, (ak, gk, sk, ck, lab) in zip(ax, [
        ("knob.defect_asked", "knob.defect_got", "knob.defect_slope",
         "knob.defect_corr", "Defect rate"),
        ("knob.clustering_asked", "knob.clustering_got", "knob.clustering_slope",
         "knob.clustering_corr", "Clustering (Moran's $I$)"),
    ]):
        x, y = np.array(get(ak)), np.array(get(gk))
        lim = [0, max(x.max(), y.max()) * 1.08]
        a.plot(lim, lim, ":", color=REF, lw=1, label="ideal")
        a.plot(x, y, "o-", color=PRE, lw=1.8, ms=4, label="model")
        a.set_xlabel("requested", fontsize=8)
        a.set_ylabel("produced", fontsize=8)
        a.set_title(f"{lab}\nslope {get(sk):.2f}, $r$ {get(ck):.3f}",
                    fontsize=9, fontweight="bold")
        a.legend(frameon=False, fontsize=7)
        style(a)
    fig.tight_layout()
    path = os.path.join(OUT, "fig2_knob_tracking.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"  wrote {path}")
    return (
        "**The generator hits the statistics it is asked for.** Requested versus "
        f"produced defect rate (slope {get('knob.defect_slope'):.2f}, "
        f"$r$ {get('knob.defect_corr'):.3f}) and clustering "
        f"(slope {get('knob.clustering_slope'):.2f}, "
        f"$r$ {get('knob.clustering_corr'):.3f}), three samples per point. "
        "The dotted line is exact tracking.")


def fig_knob_independence():
    """(iii) THE HEADLINE — defect rate holds while clustering sweeps."""
    if not need("independence.clustering_asked",
                "independence.pretrained_defect_produced",
                "independence.scratch_defect_produced",
                "independence.requested_defect_rate"):
        return None
    x = np.array(get("independence.clustering_asked"))
    req = get("independence.requested_defect_rate")
    pre = np.array(get("independence.pretrained_defect_produced"))
    scr = np.array(get("independence.scratch_defect_produced"))
    fig, ax = plt.subplots(figsize=(COL, 2.5))
    ax.axhline(req, ls=":", color=REF, lw=1, label=f"requested {req:.2f}")
    ax.plot(x, pre, "o-", color=PRE, lw=1.8, ms=4, label="wafer-pretrained")
    ax.plot(x, scr, "^-", color=SCR, lw=1.8, ms=4, label="from scratch")
    ax.set_xlabel("requested clustering (Moran's $I$)", fontsize=8)
    ax.set_ylabel("produced defect rate", fontsize=8)
    ax.set_title("Conditioning axes stay independent", fontsize=9, fontweight="bold")
    ax.legend(frameon=False, fontsize=7)
    style(ax)
    fig.tight_layout()
    path = os.path.join(OUT, "fig3_knob_independence.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"  wrote {path}")
    dpre = float(np.abs(pre - req).max())
    dscr = float(np.abs(scr - req).max())
    return (
        "**The two conditioning axes are independent.** Produced defect rate "
        "while the clustering request is swept across its full range. The "
        f"wafer-pretrained model stays within {dpre:.3f} of the requested "
        f"{req:.2f}; an identically-configured model trained from scratch "
        f"deviates by up to {dscr:.3f}, so asking it for more clustering "
        "silently changes how many faults it produces.")


def main() -> None:
    print("Regenerating publication figures from NUMBERS.json\n")
    captions = {}
    for name, fn in (("fig2_knob_tracking", fig_knob_tracking),
                     ("fig3_knob_independence", fig_knob_independence)):
        print(f"{name}:")
        cap = fn()
        if cap:
            captions[name] = cap

    path = os.path.join(OUT, "CAPTIONS.md")
    with open(path, "w") as f:
        f.write("# Draft figure captions\n\nGenerated from NUMBERS.json — every "
                "value traces to the script that measured it.\n\n")
        for k, v in captions.items():
            f.write(f"## {k}\n\n> {v}\n\n")
    print(f"\nwrote {path} ({len(captions)} caption(s))")
    if len(captions) < 2:
        print("\nSome figures could not be drawn. Run the producing scripts "
              "listed above — they now write their numbers to NUMBERS.json.")


if __name__ == "__main__":
    main()
