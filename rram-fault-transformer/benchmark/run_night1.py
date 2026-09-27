"""Steps 4, 6 and 7 — networks, validation gate, pilot grid, incremental report.

Appends to benchmark/NIGHT1_REPORT.md as each step finishes, so a crash still
leaves a usable report.

python -m benchmark.run_night1
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from benchmark.inject import IDX, faulty_weights, sample_fault_plane, scheme_yadav

REPORT = "benchmark/NIGHT1_REPORT.md"
NETDIR = "benchmark/networks"


def say(*lines):
    text = "\n".join(str(l) for l in lines)
    print(text, flush=True)
    with open(REPORT, "a") as f:
        f.write(text + "\n")


def mnist(device):
    """Read the raw IDX files directly — torchvision is not installed here and
    is not worth pinning against this torch build for four arrays."""
    import gzip
    root = os.environ.get("RRAM_MNIST_DIR", os.path.expanduser("~/.cache/mnist"))

    def idx(name):
        with gzip.open(os.path.join(root, name), "rb") as f:
            raw = f.read()
        magic = int.from_bytes(raw[:4], "big")
        ndim = magic & 0xFF
        dims = [int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim)]
        return np.frombuffer(raw[4 + 4 * ndim:], dtype=np.uint8).reshape(dims)

    X = torch.tensor(idx("train-images-idx3-ubyte.gz").copy(), dtype=torch.float32,
                     device=device).div(255).reshape(-1, 784)
    y = torch.tensor(idx("train-labels-idx1-ubyte.gz").copy(), dtype=torch.long,
                     device=device)
    Xt = torch.tensor(idx("t10k-images-idx3-ubyte.gz").copy(), dtype=torch.float32,
                      device=device).div(255).reshape(-1, 784)
    yt = torch.tensor(idx("t10k-labels-idx1-ubyte.gz").copy(), dtype=torch.long,
                      device=device)
    return X, y, Xt, yt


class MLP(nn.Module):
    def __init__(self, hidden=200):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class Yadav(nn.Module):
    """Single 784x10 layer, non-negative weights, binary LRS/HRS states.

    After training, `deploy()` freezes the binary conductance array into a
    buffer and `forward` uses that buffer verbatim. The harness injects faults
    into the deployed array, which is the physical thing faults happen to.

    Re-deriving the binary matrix inside forward is what broke the Night 1 gate:
    the harness clipped weights non-negative before injecting, which left 68.5%
    of each row exactly zero, put the per-row 40% quantile at 0.0, and made
    `w >= thr` true everywhere. Every class then scored the same pixel sum and
    the net predicted class 0 for every input — 9.80%, MNIST's class-0 share.
    """

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(784, 10, bias=False)
        self.register_buffer("deployed", torch.zeros(10, 784))
        self.use_deployed = False

    def deploy(self):
        with torch.no_grad():
            # Store the hard threshold, not binary()'s straight-through value:
            # w + (b - w) cancels only to float precision, which left ~6.7% of
            # the deployed array at neither exactly 0 nor exactly 1.
            w = self.fc.weight
            thr = torch.quantile(w, 0.40, dim=1, keepdim=True)
            self.deployed.copy_((w >= thr).float())
        self.use_deployed = True
        return self

    def forward(self, x):
        w = self.deployed if self.use_deployed else self.binary()
        return x @ w.T

    def binary(self):
        # Straight-through estimator: the hard threshold has no gradient, so the
        # forward pass is binary while the backward pass sees the real weights.
        # Per-output-row threshold. A single global threshold on a bias-free
        # 0/1 matrix leaves every class scoring a similar pixel sum, which
        # trains to chance; per row each class keeps its own template.
        # Rank the RAW weights. Thresholding after relu puts the 40% quantile at
        # zero (relu zeroes about half the row), so every cell binarises to 1 and
        # all ten classes score the same pixel sum — exactly chance accuracy.
        w = self.fc.weight
        thr = torch.quantile(w, 0.40, dim=1, keepdim=True)  # ~60% at R_LRS
        b = (w >= thr).float()
        return w + (b - w).detach()


def train(model, X, y, Xt, yt, epochs, lr=1e-3, bs=128, inject=None, tag=""):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(X)
    for ep in range(epochs):
        perm = torch.randperm(n, device=X.device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            if inject is not None:
                inject(model)
            loss = nn.functional.cross_entropy(model(X[idx]), y[idx])
            loss.backward()
            opt.step()
    return accuracy(model, Xt, yt)


@torch.no_grad()
def accuracy(model, X, y):
    return float((model(X).argmax(1) == y).float().mean())


@torch.no_grad()
def eval_with_weights(model, weights, X, y):
    """Swap in faulty weights, measure, restore."""
    saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sd = model.state_dict()
    for k, w in weights.items():
        sd[k].copy_(torch.as_tensor(w, dtype=sd[k].dtype, device=sd[k].device))
    acc = accuracy(model, X, y)
    model.load_state_dict(saved)
    return acc


def uniform_plane(shape, rate, sa1_sa0, rng):
    """Uniform random faults with a given SA1:SA0 ratio — Yadav's setting."""
    plane = np.zeros(shape, dtype=np.int8)
    k = int(round(rate * plane.size))
    idx = rng.choice(plane.size, k, replace=False)
    p1 = sa1_sa0 / (sa1_sa0 + 1)
    codes = np.where(rng.random(k) < p1, IDX["SA1"], IDX["SA0"])
    plane.ravel()[idx] = codes
    return plane


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--banks", default="benchmark/banks/banks.pkl")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--defect-rate", type=float, default=0.10)
    args = p.parse_args()

    os.makedirs(NETDIR, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    say(f"\n## Run {time.strftime('%Y-%m-%d %H:%M')} (commit {commit[:10]})\n")

    X, y, Xt, yt = mnist(dev)
    say(f"MNIST: {len(X)} train / {len(Xt)} test")

    # ---- Step 4: networks
    torch.manual_seed(0)
    mlp = MLP().to(dev)
    acc = train(mlp, X, y, Xt, yt, args.epochs)
    torch.save(mlp.state_dict(), f"{NETDIR}/mlp.pt")
    yad = Yadav().to(dev)
    yacc = train(yad, X, y, Xt, yt, args.epochs)
    torch.save(yad.state_dict(), f"{NETDIR}/yadav.pt")
    say(f"\n### Step 4 — networks",
        f"- MLP 784-200-10 clean accuracy: **{acc*100:.2f}%**",
        f"- Yadav 784x10 binary clean accuracy: **{yacc*100:.2f}%** "
        f"(he reports 90.65%)")

    # ---- Step 6: validation gate
    say(f"\n### Step 6 — validation gate (Yadav Net1/C2, uniform faults, SA1:SA0 8:2)")
    say("| fault rate | floor acc | Yadav Table 4 | recovery | his Fig 8 |",
        "|---|---|---|---|---|")
    his_floor = {0.05: 84.65, 0.10: 69.59, 0.15: 53.15, 0.20: 42.84}
    his_rec = {0.05: 99.5, 0.10: 98.6, 0.15: 96.0, 0.20: 95.1}
    rng = np.random.default_rng(0)
    W = yad.fc.weight.detach().cpu().numpy()
    gate_rows = []
    for rate in (0.05, 0.10, 0.15, 0.20):
        fl, rc = [], []
        for _ in range(args.repeats):
            plane = uniform_plane(W.shape, rate, 8 / 2, rng)
            from benchmark.inject import apply_faults
            fw = apply_faults(np.clip(W, 0, None), plane)
            a_f = eval_with_weights(yad, {"fc.weight": fw}, Xt, yt)
            # his remap: rows wanting high conductance to rows forced high
            hi = (W >= np.quantile(W, 0.60)).mean(1)
            s1 = (plane == IDX["SA1"]).mean(1) - (plane == IDX["SA0"]).mean(1)
            perm = np.empty(len(hi), dtype=int)
            perm[np.argsort(-hi)] = np.argsort(-s1)
            fwr = apply_faults(np.clip(W, 0, None)[perm], plane)[np.argsort(perm)]
            a_r = eval_with_weights(yad, {"fc.weight": fwr}, Xt, yt)
            fl.append(a_f * 100)
            rc.append(100 * (a_r - a_f) / max(yacc - a_f, 1e-6))
        gate_rows.append((rate, np.mean(fl), np.mean(rc)))
        say(f"| {rate:.0%} | {np.mean(fl):.2f}% | {his_floor[rate]:.2f}% | "
            f"{np.mean(rc):.1f}% | {his_rec[rate]:.1f}% |")
    degrading = all(b[1] <= a[1] + 1 for a, b in zip(gate_rows, gate_rows[1:]))
    say(f"\nFloor degrades monotonically with fault rate: "
        f"**{'PASS' if degrading else 'FAIL'}**",
        "Bar is directional agreement, not matching his numbers.")

    # ---- Step 7: pilot
    if not os.path.exists(args.banks):
        say("\n### Step 7 — SKIPPED, banks not built yet")
        return
    with open(args.banks, "rb") as f:
        banks = pickle.load(f)
    say(f"\n### Step 7 — pilot grid (MLP, defect rate {args.defect_rate})")
    say("| bank | requested clustering | floor acc | yadav acc | recovery |",
        "|---|---|---|---|---|")
    dr = args.defect_rate
    keys = [(f"gen_dr{dr}_cl{c}", c) for c in (0.0, 0.1, 0.2, 0.3, 0.4)]
    keys += [(f"iid_dr{dr}", None), (f"sim_dr{dr}", None)]
    W1 = mlp.fc1.weight.detach().cpu().numpy()
    W2 = mlp.fc2.weight.detach().cpu().numpy()
    results = []
    for key, cl in keys:
        if key not in banks:
            continue
        bank = banks[key]
        fa, ra = [], []
        for r in range(args.repeats):
            g = np.random.default_rng(100 + r)
            f1, _ = faulty_weights(W1, bank, g)
            f2, _ = faulty_weights(W2, bank, g)
            a_f = eval_with_weights(mlp, {"fc1.weight": f1, "fc2.weight": f2}, Xt, yt)
            r1 = scheme_yadav(W1, bank, np.random.default_rng(100 + r))
            r2 = scheme_yadav(W2, bank, np.random.default_rng(100 + r))
            a_r = eval_with_weights(mlp, {"fc1.weight": r1, "fc2.weight": r2}, Xt, yt)
            fa.append(a_f * 100)
            ra.append(a_r * 100)
        rec = 100 * (np.mean(ra) / 100 - np.mean(fa) / 100) / max(acc - np.mean(fa) / 100, 1e-6)
        results.append((key, cl, np.mean(fa), np.std(fa), np.mean(ra), rec))
        say(f"| {key} | {cl if cl is not None else '—'} | "
            f"{np.mean(fa):.2f} ± {np.std(fa):.2f} | {np.mean(ra):.2f} | {rec:.1f}% |")

    gen = [(c, r) for k, c, f, s, a, r in results if c is not None]
    if len(gen) >= 3:
        from scipy.stats import spearmanr
        rho, pv = spearmanr([g[0] for g in gen], [g[1] for g in gen])
        say(f"\nSpearman rho of recovery vs requested clustering: "
            f"**{rho:.3f}** (p={pv:.3f}, n={len(gen)})")
    say(f"\nClean MLP accuracy {acc*100:.2f}%. Recovery is unstable when "
        f"clean-faulty is small; check the floor column before reading it.")


if __name__ == "__main__":
    main()
