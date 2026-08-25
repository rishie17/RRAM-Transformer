"""CLI to generate fault distributions from a trained transformer checkpoint."""

from __future__ import annotations

import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

import config
from data.dataset import normalize_conditioning
from model.transformer import FaultDistributionTransformer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--rows", type=int, default=config.CROSSBAR_ROWS)
    parser.add_argument("--cols", type=int, default=config.CROSSBAR_COLS)
    parser.add_argument("--defect-rate", type=float, default=0.05)
    parser.add_argument("--length-var", type=float, default=0.05)
    parser.add_argument("--area-var", type=float, default=0.05)
    parser.add_argument("--doping-var", type=float, default=0.05)
    parser.add_argument("--bridge-prob", type=float, default=0.02)
    parser.add_argument("--greedy", action="store_true", default=True)
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join(config.DATA_DIR, "generated_faults.pkl"),
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FaultDistributionTransformer().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    raw_vec = np.array(
        [
            args.rows,
            args.cols,
            args.defect_rate,
            args.length_var,
            args.area_var,
            args.doping_var,
            args.bridge_prob,
        ],
        dtype=np.float32,
    )
    conditioning = torch.from_numpy(normalize_conditioning(raw_vec)).to(device)
    conditioning = conditioning.unsqueeze(0).repeat(args.num_samples, 1)

    generated = model.generate(conditioning, args.rows, args.cols, greedy=args.greedy)
    fault_maps = generated.cpu().numpy().reshape(args.num_samples, args.rows, args.cols)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(fault_maps, f)

    defect_rates = [(m != 0).mean() for m in fault_maps]
    print(f"Generated {args.num_samples} fault maps -> {args.out}")
    print(
        f"Actual defect rate: mean={np.mean(defect_rates):.4f} "
        f"(requested {args.defect_rate})"
    )


if __name__ == "__main__":
    main()
