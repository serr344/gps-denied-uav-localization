"""Fine-tune the shared drone/satellite encoder with a contrastive loss.

Each epoch: train on the train regions, then run the honest evaluation (compass heading, whole-map
database) on the validation regions; the checkpoint with the best validation R@1 is kept.

Output: outputs/runs/<run>/{best.pt, log.csv, val_best.txt}
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gpsuav.evaluate import EvalConfig, evaluate  # noqa: E402
from gpsuav.model import ContrastiveLoss, GeoEncoder, load_backbone  # noqa: E402
from gpsuav.training import PairDataset, SpacedBatchSampler  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=time.strftime("run_%Y%m%d_%H%M"))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=48, help="lower it if the GPU runs out of memory")
    p.add_argument("--px", type=int, default=224, help="input size, multiple of 14")
    p.add_argument("--dim", type=int, default=256, help="descriptor size")
    p.add_argument("--trainable-blocks", type=int, default=4, help="last ViT blocks to fine-tune (of 12)")
    p.add_argument("--lr-backbone", type=float, default=2e-5)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--min-texture", type=float, default=None, help="drop train frames below this texture score")
    p.add_argument("--min-sat-valid", type=float, default=0.95, help="drop train frames whose satellite disk leaves the map")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = OUT / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)

    frames = pd.read_csv(OUT / "labels" / "frames.csv", dtype={"region": str})
    train = frames[(frames.split == "train") & (frames.sat_valid >= args.min_sat_valid)]
    if args.min_texture is not None:
        train = train[train.texture >= args.min_texture]
    val = frames[frames.split == "val"]
    print(f"device={device}  train frames={len(train)} (of {(frames.split == 'train').sum()})  val frames={len(val)}")

    ds = PairDataset(train, args.px, train=True, seed=args.seed)
    sampler = SpacedBatchSampler(ds.frames, args.batch, seed=args.seed)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=args.workers, pin_memory=True)

    model = GeoEncoder(load_backbone(), args.dim, args.trainable_blocks).to(device)
    loss_fn = ContrastiveLoss().to(device)
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr_backbone},
        {"params": list(model.head.parameters()) + list(loss_fn.parameters()), "lr": args.lr_head},
    ], weight_decay=0.05)
    total = args.epochs * len(sampler)
    warmup = len(sampler)  # one epoch of linear warm-up, then cosine decay
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))))
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    val_cfg = EvalConfig(heading="Phi1", workers=args.workers)

    best, log = -1.0, []
    for epoch in range(args.epochs):
        model.train()
        ds.epoch = sampler.epoch = epoch
        t0, losses = time.time(), []
        for drone, sat, _ in loader:
            drone, sat = drone.to(device, non_blocking=True), sat.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = loss_fn(model(drone), model(sat))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())

        _, summary = evaluate(model, val, val_cfg, device)
        r1 = float(summary.loc["all", "R@1"])
        row = {"epoch": epoch + 1, "loss": sum(losses) / len(losses), "val_R@1": r1,
               "val_R@5": float(summary.loc["all", "R@5"]), "val_median_err_m": float(summary.loc["all", "median_err_m"]),
               "temperature": 1 / loss_fn.log_scale.exp().item(), "minutes": (time.time() - t0) / 60,
               "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0}
        log.append(row)
        pd.DataFrame(log).to_csv(run_dir / "log.csv", index=False)
        print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        if r1 > best:
            best = r1
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch + 1}, run_dir / "best.pt")
            (run_dir / "val_best.txt").write_text(f"epoch {epoch + 1}\n{summary.to_string()}\n")
    print(f"best val R@1 = {best:.1f}  ->  {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
