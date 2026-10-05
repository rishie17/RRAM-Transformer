"""Tasks 3 and 7 — inert faults per class, shape coverage, and the simulator gap.

Task 3: which fault classes are inert (a stuck-at on a cell already holding that
value changes nothing), and does the clustering effect survive when clustering
is measured over effective faults only.

Task 7a: shape coverage at matched statistics — is the generator's cluster-shape
distribution broader than the simulator's at identical headline numbers? This is
the answer to "why not just calibrate the simulator's parameter".

Task 7b: the simulator is 13.5 points harsher than the most clustered generated
maps, while the whole clustering sweep moves ~5.7. Clustering cannot explain it.

python -m benchmark.bank_forensics
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import time

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from benchmark.sampling import NONE_IDX, morans_i
from paper.numbers import put

REPORT = "sprint/REVIEW_FIXES.md"
IDX = config.FAULT_TYPE_TO_IDX
NAMES = [n for n in config.FAULT_TYPES if n != "none"]
DR = 0.10


def say(*lines):
    text = "\n".join(str(x) for x in lines)
    print(text, flush=True)
    with open(REPORT, "a") as f:
        f.write(text + "\n")


def shape_stats(m):
    """Cluster-shape descriptors that headline statistics do not capture."""
    f = m != NONE_IDX
    lab, n = ndimage.label(f)
    if n == 0:
        return dict(blobs=0, mean_size=0.0, largest=0.0, elong=1.0,
                    row_I=np.nan, col_I=np.nan)
    sizes = np.bincount(lab.ravel())[1:]
    # elongation of the largest blob: major/minor axis of its bounding box
    big = (lab == (1 + sizes.argmax()))
    rs, cs = np.where(big)
    h, w = rs.max() - rs.min() + 1, cs.max() - cs.min() + 1
    # directional Moran's I separates row-wise from column-wise structure
    d = f.astype(float) - f.mean()
    den = (d * d).sum()
    row_I = float((d[:, :-1] * d[:, 1:]).sum() / den) if den else np.nan
    col_I = float((d[:-1, :] * d[1:, :]).sum() / den) if den else np.nan
    return dict(blobs=n / f.sum() * 100, mean_size=float(sizes.mean()),
                largest=float(sizes.max() / f.sum()),
                elong=float(max(h, w) / max(min(h, w), 1)),
                row_I=row_I, col_I=col_I)


def main() -> None:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()[:10]
    with open("benchmark/banks/banks.pkl", "rb") as f:
        banks = pickle.load(f)
    say(f"\n## Tasks 3 & 7 — bank forensics ({time.strftime('%H:%M')}, commit {commit})\n")

    # ---------------- Task 3: inert faults per class
    say("### Task 3 — inert fraction per fault class\n")
    say("A stuck-at fault is inert when the cell already holds that value. The "
        "deployed conductance is derived from the weight, so the inert fraction "
        "depends on the weight distribution, not only on the fault mix.\n")
    rng = np.random.default_rng(0)
    W = rng.normal(0, 0.1, (200, 784))
    lo, hi = np.clip(W, 0, None).min(), np.clip(W, 0, None).max()
    g = (np.clip(W, 0, None) - lo) / (hi - lo)
    LEVELS = {IDX["SA0"]: 0.0, IDX["SA1"]: 1.0, IDX["SA2"]: 2 / 3, IDX["SA3"]: 1.0}
    say("| fault class | share of faults | inert fraction |", "|---|---|---|")
    bank = banks[f"gen_dr{DR}_cl0.2"]
    counts = np.bincount(bank[bank != NONE_IDX].ravel().astype(np.int64),
                         minlength=config.NUM_FAULT_TYPES).astype(float)
    share = counts / counts.sum()
    inert = {}
    for nm in NAMES:
        i = IDX[nm]
        if i in LEVELS:
            frac = float((np.abs(g - LEVELS[i]) < 1e-6).mean())
        else:
            frac = 0.0        # write/deep faults move to a *different* level by construction
        inert[nm] = frac
        say(f"| {nm} | {share[i]:.4f} | {frac:.4f} |")
    say(f"\nWrite and deep faults are inert by construction only if the nearest "
        f"wrong level equals the current one, which the mapping excludes — hence 0.")

    # clustering measured over EFFECTIVE faults only
    say("\n**Clustering measured over effective (non-inert) faults only.** A fault "
        "that changes nothing should not count toward spatial structure.\n")
    say("| requested | Moran's I, all faults | Moran's I, effective only |",
        "|---|---|---|")
    eff_rows = []
    for c in (0.0, 0.1, 0.2, 0.3, 0.4):
        k = f"gen_dr{DR}_cl{c}"
        if k not in banks:
            continue
        b = banks[k][:200]
        allI = float(np.nanmean([morans_i(m != NONE_IDX) for m in b]))
        # effective = fault whose forced level differs from what the cell would hold
        effI = []
        for m in b:
            mask = np.zeros_like(m, dtype=bool)
            for i, lvl in LEVELS.items():
                sel = m == i
                if sel.any():
                    gg = g[:32, :32]
                    mask |= sel & (np.abs(gg - lvl) >= 1e-6)
            for nm in ("SW_slow", "SW_fast", "Deep0", "Deep3", "Coupling"):
                mask |= (m == IDX[nm])
            effI.append(morans_i(mask))
        effI = float(np.nanmean(effI))
        eff_rows.append((c, allI, effI))
        say(f"| {c:.2f} | {allI:.4f} | **{effI:.4f}** |")
    if eff_rows:
        a = eff_rows[-1][1] - eff_rows[0][1]
        e = eff_rows[-1][2] - eff_rows[0][2]
        say(f"\nRange swept — all faults **{a:.3f}**, effective only **{e:.3f}** "
            f"({100*e/a:.1f}% retained). The clustering effect is measured over a "
            f"{'comparable' if e/a > 0.8 else 'noticeably smaller'} span once inert "
            f"faults are removed.")

    # ---------------- Task 7b: simulator harshness
    say("\n### Task 7b — why the simulator bank is 13.5 points harsher\n")
    say("| bank | defect rate | Moran's I | line-defect cells | SA1 share | SA0 share | coupling share |",
        "|---|---|---|---|---|---|---|")
    forensic = {}
    for name in (f"gen_dr{DR}_cl0.4", f"iid_dr{DR}", f"sim_dr{DR}"):
        if name not in banks:
            continue
        b = banks[name]
        f_ = b != NONE_IDX
        cnt = np.bincount(b[f_].ravel().astype(np.int64),
                          minlength=config.NUM_FAULT_TYPES).astype(float)
        sh = cnt / max(cnt.sum(), 1)
        # a line defect = a full row or column of one fault code
        lines = 0
        for m in b[:200]:
            for ax in (0, 1):
                same = (m == np.take(m, [0], axis=ax)).all(axis=ax)
                nz = np.take(m, [0], axis=ax).ravel() != NONE_IDX
                lines += int((same & nz).sum())
        forensic[name] = dict(dr=float(f_.mean()),
                              I=float(np.nanmean([morans_i(x != NONE_IDX) for x in b[:200]])),
                              lines=lines / 200,
                              sa1=float(sh[IDX["SA1"]]), sa0=float(sh[IDX["SA0"]]),
                              coup=float(sh[IDX["Coupling"]]))
        v = forensic[name]
        say(f"| {name} | {v['dr']:.4f} | {v['I']:.3f} | {v['lines']:.2f}/map | "
            f"{v['sa1']:.3f} | {v['sa0']:.3f} | {v['coup']:.3f} |")

    # ---------------- Task 7a: shape coverage at matched statistics
    say("\n### Task 7a — shape coverage at matched defect rate and Moran's I\n")
    gk, sk = f"gen_dr{DR}_cl0.4", f"sim_dr{DR}"
    if gk in banks and sk in banks:
        gb, sb = banks[gk][:300], banks[sk][:300]
        gI = np.array([morans_i(m != NONE_IDX) for m in gb])
        sI = np.array([morans_i(m != NONE_IDX) for m in sb])
        lo_, hi_ = max(np.nanmin(gI), np.nanmin(sI)), min(np.nanmax(gI), np.nanmax(sI))
        gsel = gb[(gI >= lo_) & (gI <= hi_)]
        ssel = sb[(sI >= lo_) & (sI <= hi_)]
        say(f"Matched on Moran's I in [{lo_:.3f}, {hi_:.3f}]: "
            f"{len(gsel)} generator maps, {len(ssel)} simulator maps.\n")
        say("| statistic | generator (mean ± s.d.) | simulator (mean ± s.d.) | broader? |",
            "|---|---|---|---|")
        cov = {}
        for stat in ("blobs", "mean_size", "largest", "elong", "row_I", "col_I"):
            gv = np.array([shape_stats(m)[stat] for m in gsel[:150]])
            sv = np.array([shape_stats(m)[stat] for m in ssel[:150]])
            broader = np.nanstd(gv) > np.nanstd(sv)
            cov[stat] = dict(gen_mean=float(np.nanmean(gv)), gen_std=float(np.nanstd(gv)),
                             sim_mean=float(np.nanmean(sv)), sim_std=float(np.nanstd(sv)),
                             gen_broader=bool(broader))
            say(f"| {stat} | {np.nanmean(gv):.3f} ± {np.nanstd(gv):.3f} | "
                f"{np.nanmean(sv):.3f} ± {np.nanstd(sv):.3f} | "
                f"{'**yes**' if broader else 'no'} |")
        n_broader = sum(v["gen_broader"] for v in cov.values())
        say(f"\nGenerator has the broader spread on **{n_broader}/6** shape statistics "
            f"at matched headline numbers.")
        if n_broader < 4:
            say("\n**Coverage is not broader.** The capability claim that the "
                "generator explores cluster shapes the simulator cannot reach is "
                "NOT supported and must be dropped.")
        put("coverage.matched_shape_stats", cov, n_broader=int(n_broader))

    put("forensics.inert_per_class", inert)
    put("forensics.bank_comparison", forensic)
    if eff_rows:
        put("forensics.morans_effective_only",
            {"requested": [r[0] for r in eff_rows], "all": [r[1] for r in eff_rows],
             "effective": [r[2] for r in eff_rows]})


if __name__ == "__main__":
    main()
