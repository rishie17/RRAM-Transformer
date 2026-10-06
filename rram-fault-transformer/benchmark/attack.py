"""Reviewer-attack experiments X1-X5. Pre-registered in paper/attack/PREREG.md (committed 747217b
before any run). Summary of the protocol fixed there:

perm(m), map index i, rng = default_rng(7 + i): same multiset of classes; coupling cells re-placed
first as floor(n/2) pairs on uniformly chosen free rook-adjacent cell pairs (odd leftover as a single);
all other fault cells (line cells included) to uniform free cells, labels shuffled.
Line defect = a row or column whose 32 cells are all faulty with one class.

Network seed s: clean net torch.manual_seed(s), 8 epochs; FA net torch.manual_seed(s) and injection
RNG default_rng(s), 4 epochs noisy-forward with maps from --fa-bank. Deterministic algorithms on.
Repeat r: default_rng(1000 + r) draws one bank permutation per level in level order (as the pilot);
perm_c reuses level c's permutation, so map index k sits in the same tile slot in orig and perm.

python -m benchmark.attack --seed 0 --dr 0.05 --tag x2_s0_dr0.05
python -m benchmark.attack --seed 0 --dr 0.05 --fa-bank pool --tag x4_s0
python -m benchmark.attack --seed 0 --dr 0.05 --endpoints x3b1 --tag x3b1_s0
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before CUDA initialises

import argparse
import glob
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from benchmark.inject import IDX
from benchmark.pilot import CLUSTERINGS, bank_moran, faulty_pair
from benchmark.run_night1 import MLP, accuracy, eval_with_weights, mnist, train
from benchmark.sampling import morans_i

NONE, COUP = IDX["none"], IDX["Coupling"]
RAW = "benchmark/attack_raw"
GEN = "benchmark/attack_banks"
REPEATS = 12


def line_mask(m):
    """Cells in rows/columns that are entirely faulty with a single class."""
    out = np.zeros(m.shape, dtype=bool)
    for ax in (0, 1):
        mm = m if ax == 0 else m.T
        full = (mm != NONE).all(1) & (mm == mm[:, :1]).all(1)
        if ax == 0:
            out[full, :] = True
        else:
            out[:, full] = True
    return out


def perm_map(m, i):
    """Same multiset of fault classes, positions uniform (coupling kept as adjacent pairs)."""
    rng = np.random.default_rng(7 + i)
    n = m.shape[0]
    out = np.full(m.shape, NONE, dtype=m.dtype)
    free = np.ones(m.shape, dtype=bool)
    n_c = int((m == COUP).sum())
    for _ in range(n_c // 2):
        h = np.argwhere(free[:, :-1] & free[:, 1:])
        v = np.argwhere(free[:-1, :] & free[1:, :])
        k = int(rng.integers(len(h) + len(v)))
        (a, b), d = (h[k], (0, 1)) if k < len(h) else (v[k - len(h)], (1, 0))
        out[a, b] = out[a + d[0], b + d[1]] = COUP
        free[a, b] = free[a + d[0], b + d[1]] = False
    labels = m[(m != NONE) & (m != COUP)].tolist() + [COUP] * (n_c % 2)
    cells = np.flatnonzero(free.ravel())
    pick = rng.choice(cells, size=len(labels), replace=False)
    out.ravel()[pick] = rng.permutation(np.array(labels, dtype=m.dtype))
    assert np.array_equal(np.bincount(out.ravel(), minlength=10), np.bincount(m.ravel(), minlength=10))
    return out


def perm_bank(key, maps):
    """Cached perm bank (deterministic in map index)."""
    os.makedirs(GEN, exist_ok=True)
    path = f"{GEN}/perm_{key}.npy"
    if os.path.exists(path):
        return np.load(path)
    p = np.stack([perm_map(m, i) for i, m in enumerate(maps)])
    np.save(path, p)
    return p


def fa_train(model, X, y, Xt, yt, bank, seed, epochs=4, lr=1e-3, bs=128):
    """benchmark/pilot.py's noisy-forward FA recipe, with the injection RNG seeded by `seed`."""
    dev = X.device
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = np.random.default_rng(seed)
    n = len(X)
    for _ in range(epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            clean_w = {}
            with torch.no_grad():
                for nm in ("fc1", "fc2"):
                    p_ = getattr(model, nm).weight
                    clean_w[nm] = p_.detach().clone()
                    o = g.permutation(len(bank))
                    fw, _, _ = faulty_pair(p_.detach().cpu().numpy(), bank, o, 0)
                    p_.copy_(torch.as_tensor(fw, dtype=torch.float32, device=dev))
            loss = torch.nn.functional.cross_entropy(model(X[idx]), y[idx])
            loss.backward()
            with torch.no_grad():
                for nm in ("fc1", "fc2"):
                    getattr(model, nm).weight.copy_(clean_w[nm])
            opt.step()
    return accuracy(model, Xt, yt)


def networks(seed, fa_bank, dev):
    X, y, Xt, yt = mnist(dev)
    torch.manual_seed(seed)
    base = MLP().to(dev)
    clean = train(base, X, y, Xt, yt, 8)
    torch.manual_seed(seed)
    fa = MLP().to(dev)
    fa.load_state_dict(base.state_dict())
    fa_clean = fa_train(fa, X, y, Xt, yt, fa_bank, seed)
    return base, fa, clean * 100, fa_clean * 100, Xt, yt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--dr", type=float, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--fa-bank", default="iid", help="'iid' (iid_dr{dr}) or 'pool' (X4 pool)")
    p.add_argument("--endpoints", default=None, help="X3 bank name, e.g. x3b1; else full sweep")
    p.add_argument("--sim", default=None, help="X5: comma list of simulator bank .npy paths")
    p.add_argument("--save-fa-weights", action="store_true")
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = f"{RAW}/{args.tag}.npz"
    assert not os.path.exists(out_path), f"{out_path} exists; never overwrite raw data"
    os.makedirs(RAW, exist_ok=True)

    with open("benchmark/banks/banks.pkl", "rb") as f:
        banks = pickle.load(f)
    if args.fa_bank == "iid":
        fa_bank = banks[f"iid_dr{args.dr}"]
    else:
        fa_bank = np.concatenate([np.load(f) for f in sorted(glob.glob(f"{GEN}/x4pool_dr{args.dr}_cl*.npy"))])
        assert len(fa_bank) == 1000, len(fa_bank)

    if args.endpoints:
        levels = [0.0, 0.4]
        orig = [np.load(f"{GEN}/{args.endpoints}_dr{args.dr}_cl{c}.npy") for c in levels]
        keys = [f"{args.endpoints}_dr{args.dr}_cl{c}" for c in levels]
    elif args.sim:
        paths = args.sim.split(",")
        levels = list(range(len(paths)))
        orig = [np.load(f) for f in paths]
        keys = [os.path.splitext(os.path.basename(f))[0] for f in paths]
    else:
        levels = list(CLUSTERINGS)
        keys = [f"gen_dr{args.dr}_cl{c}" for c in levels]
        orig = [banks[k] for k in keys]
    perm = [perm_bank(k, b) for k, b in zip(keys, orig)]

    base, fa, clean, fa_clean, Xt, yt = networks(args.seed, fa_bank, dev)
    print(f"seed {args.seed}: clean {clean:.2f}  FA({args.fa_bank}) {fa_clean:.2f}", flush=True)
    W = [base.fc1.weight.detach().cpu().numpy(), base.fc2.weight.detach().cpu().numpy()]
    F = [fa.fc1.weight.detach().cpu().numpy(), fa.fc2.weight.detach().cpu().numpy()]

    L = len(levels)
    res = {f"{s}_{c}": np.zeros((REPEATS, L)) for s in ("floor", "fa") for c in ("orig", "perm")}

    def acc(net, Ws, bank, order):
        a1, _, cur = faulty_pair(Ws[0], bank, order, 0)
        a2, _, _ = faulty_pair(Ws[1], bank, order, cur)
        return eval_with_weights(net, {"fc1.weight": a1, "fc2.weight": a2}, Xt, yt) * 100

    for r in range(REPEATS):
        rng = np.random.default_rng(1000 + r)
        orders = [rng.permutation(len(b)) for b in orig]  # level order, as the pilot
        for ci in range(L):
            for cond, bank in (("orig", orig[ci]), ("perm", perm[ci])):
                res[f"floor_{cond}"][r, ci] = acc(base, W, bank, orders[ci])
                res[f"fa_{cond}"][r, ci] = acc(fa, F, bank, orders[ci])
        print(f"  repeat {r + 1}/{REPEATS}", flush=True)

    extra = {}
    if args.save_fa_weights:
        extra = {"fa_w1": F[0], "fa_w2": F[1]}
    np.savez(out_path, **res, levels=np.array(levels, dtype=float), keys=np.array(keys),
             produced_I_orig=np.array([bank_moran(b) for b in orig]),
             produced_I_perm=np.array([bank_moran(b) for b in perm]),
             clean=clean, fa_clean=fa_clean, seed=args.seed, dr=args.dr,
             fa_bank=args.fa_bank, device=str(dev), **extra)
    print(f"wrote {out_path}", flush=True)
    for s in ("floor", "fa"):
        d = res[f"{s}_orig"][:, -1] - res[f"{s}_perm"][:, -1]
        print(f"  {s}: orig {res[f'{s}_orig'].mean(0).round(2).tolist()}")
        print(f"  {s}: perm {res[f'{s}_perm'].mean(0).round(2).tolist()}  delta_perm(last) {d.mean():+.2f}")


if __name__ == "__main__":
    main()
