"""Evaluate a trained checkpoint (or the untrained DINOv2 baseline) with the honest protocol.

Examples:
  python scripts/evaluate.py --baseline --split val
  python scripts/evaluate.py --checkpoint outputs/runs/<run>/best.pt --split test --scale-errors 0 -0.15 0.15

Writes per-frame results and a summary per setting next to the checkpoint (or in outputs/runs/baseline).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gpsuav.evaluate import EvalConfig, evaluate  # noqa: E402
from gpsuav.model import GeoEncoder, load_backbone  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=Path)
    src.add_argument("--baseline", action="store_true", help="pretrained DINOv2, no fine-tuning")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--heading", default="Phi1", choices=["Phi1", "heading"],
                   help="Phi1 = raw compass (honest); heading = GPS-corrected (upper bound only)")
    p.add_argument("--scale-errors", type=float, nargs="+", default=[0.0], help="altimeter bias, e.g. 0 -0.15 0.15")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.baseline:
        model, out_dir = GeoEncoder(load_backbone(), out_dim=None, trainable_blocks=0), OUT / "runs" / "baseline"
    else:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        a = ckpt["args"]
        model = GeoEncoder(load_backbone(), a["dim"], a["trainable_blocks"])
        model.load_state_dict(ckpt["model"])
        out_dir = args.checkpoint.parent
    model.to(device)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = pd.read_csv(OUT / "labels" / "frames.csv", dtype={"region": str})
    frames = frames[frames.split == args.split]
    for err in args.scale_errors:
        cfg = EvalConfig(heading=args.heading, scale_error=err, workers=args.workers)
        results, summary = evaluate(model, frames, cfg, device)
        tag = f"{args.split}_{args.heading}_scale{err:+.2f}"
        results.to_csv(out_dir / f"eval_{tag}.csv", index=False)
        (out_dir / f"eval_{tag}.txt").write_text(summary.to_string() + "\n")
        print(f"\n== {tag} ==\n{summary.to_string()}")


if __name__ == "__main__":
    main()
