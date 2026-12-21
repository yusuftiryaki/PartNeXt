"""Train and evaluate on FOR-instance semantic segmentation (ForAINet protocol).

    python -m clifford_seg.train_forest --data data/forinstance --out runs/forest

Each epoch draws --samples-per-epoch random training cylinders. Validation
(model selection, LR schedule) covers the val plots completely; the test plots
are used once, at the end, with the best checkpoint: every original point is
labelled (nearest voxel point) and scored against the reference.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from . import algebra
from .forest import (CLASS_NAMES, CylinderDataset, confusion, load_plots, raw_labels, scores,
                     tile_plot)
from .graph import GraphParams, add_fps_indices, build_hierarchy
from .model import build_model
from .train import seed_everything


def _rotate_z(pos: torch.Tensor, batch: torch.Tensor, n_graphs: int, gen: torch.Generator) -> torch.Tensor:
    th = torch.rand(n_graphs, generator=gen).to(pos.device) * 2 * math.pi
    c, s = torch.cos(th)[batch], torch.sin(th)[batch]
    x, y = pos[:, 0], pos[:, 1]
    return torch.stack([c * x - s * y, s * x + c * y, pos[:, 2]], 1)


@torch.no_grad()
def predict_plot(model, plot, args, device, gparams, rotate: bool = False, seed: int = 0,
                 stride: float | None = None) -> np.ndarray:
    """Predicted label (1..K) for every voxel point of the plot (softmax averaged over cylinders)."""
    model.eval()
    probs = None
    gen = torch.Generator().manual_seed(seed)
    pending: list = []

    def flush():
        data = add_fps_indices(Batch.from_data_list([d for d, _ in pending]).to(device), args.ratio1, args.ratio2)
        pos = _rotate_z(data.pos, data.batch, data.num_graphs, gen) if rotate else data.pos
        prob = torch.softmax(model(build_hierarchy(data, gparams, pos=pos))[:, 1:].float(), -1).cpu().numpy()
        ptr = data.ptr.cpu().numpy()
        nonlocal probs
        if probs is None:
            probs = np.zeros((len(plot.xyz), prob.shape[1]), dtype=np.float32)
        for i, (_, part) in enumerate(pending):
            # The chunk's own points come first; padding points are context only.
            probs[part] += prob[ptr[i]:ptr[i] + len(part)]
        pending.clear()

    for d, part, _ in tile_plot(plot, args.radius, stride or args.stride, args.num_points, seed=seed):
        pending.append((d, part))
        if len(pending) == args.eval_batch_size:
            flush()
    if pending:
        flush()
    return probs.argmax(1) + 1


@torch.no_grad()
def recalibrate_bn(model, loader, device, gparams, max_batches: int, ratios=(0.5, 0.25)) -> int:
    """Re-estimate BatchNorm running statistics as a plain average over a fixed set of
    training batches ("precise BN"), instead of the exponential average of the last
    training steps, which depends on whichever cylinders happened to come last."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns or max_batches <= 0:
        return 0
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average
    was_training = model.training
    model.train()
    n = 0
    for data in loader:
        if n >= max_batches:
            break
        data = add_fps_indices(data.to(device, non_blocking=True), *ratios)
        model(build_hierarchy(data, gparams))
        n += 1
    for m, mom in zip(bns, saved):
        m.momentum = mom
    model.train(was_training)
    return n


def evaluate(model, plots, args, device, gparams, raw: bool = False, rotate: bool = False,
             stride: float | None = None) -> dict:
    if device.type == "cuda":
        torch.cuda.empty_cache()  # training activations are gone; give inference the room
    k = len(args.class_names) + 1
    cm_vox = np.zeros((k, k), dtype=np.int64)
    cm_raw = np.zeros_like(cm_vox)
    per_plot = {}
    for plot in plots:
        pred = predict_plot(model, plot, args, device, gparams, rotate=rotate, stride=stride)
        c = confusion(pred, plot.y, k)
        cm_vox += c
        rec = {"voxel_miou": scores(c, args.class_names)["miou"], "voxel_confusion": c[1:, 1:].tolist()}
        if raw and plot.raw_xyz is not None:
            c_raw = confusion(raw_labels(plot, pred), plot.raw_y, k)
            cm_raw += c_raw
            rec["raw_miou"] = scores(c_raw, args.class_names)["miou"]
        per_plot[plot.key] = rec
    out = {"voxel": scores(cm_vox, args.class_names), "per_plot": per_plot}
    if raw:
        out["raw"] = scores(cm_raw, args.class_names)
        out["raw_confusion"] = cm_raw[1:, 1:].tolist()
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", action="append", default=None, help="directory with forinstance_meta.json")
    p.add_argument("--model", choices=["v1", "v2", "v3"], default="v2")
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--radius", type=float, default=4.0, help="cylinder radius (m)")
    p.add_argument("--stride", type=float, default=3.0, help="grid step of the inference cylinders (m)")
    p.add_argument("--val-stride", type=float, default=None, help="grid step for validation (default --stride)")
    p.add_argument("--num-points", type=int, default=16384)
    p.add_argument("--r1", type=float, default=0.5, help="level-1 neighbourhood radius (m)")
    p.add_argument("--r2", type=float, default=1.0, help="level-2 neighbourhood radius (m)")
    p.add_argument("--k1", type=int, default=16)
    p.add_argument("--k2", type=int, default=32)
    p.add_argument("--samples-per-epoch", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--time-limit-h", type=float, default=11.3)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-triton", action="store_true")
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--val-plots", type=int, default=None, help="only the first N val plots (smoke runs)")
    p.add_argument("--test-plots", type=int, default=None, help="only the first N test plots (smoke runs)")
    p.add_argument("--schedule", choices=["plateau", "cosine"], default="plateau")
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--class-weights", action="store_true", help="loss weights 1/sqrt(class frequency)")
    p.add_argument("--ratio1", type=float, default=0.5, help="share of the points kept at level 2")
    p.add_argument("--ratio2", type=float, default=0.25, help="share of the level-2 points kept at level 3")
    p.add_argument("--ema", type=float, default=0.0,
                   help="validate and save an exponential moving average of the weights (decay per step)")
    p.add_argument("--eval-grid", default=None,
                   help="with --test-only: score the val plots for each stride:num_points pair, e.g. 3:16384,5:8192, "
                        "and write speed_grid.json instead of touching the test plots")
    p.add_argument("--test-only", action="store_true", help="no training: score the --init checkpoint on the test plots")
    p.add_argument("--skip-test", action="store_true", help="do not touch the test plots (choose on val first)")
    p.add_argument("--head-norm", choices=["batch", "layer"], default="batch")
    p.add_argument("--precise-bn", type=int, default=0,
                   help="before each validation, re-estimate BatchNorm statistics over N fixed training batches")
    p.add_argument("--init", default=None, help="start from this checkpoint's weights (best.pt of an earlier run)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", default="runs/forest")
    return p.parse_args(argv)


def find_data(dirs):
    import glob
    for root in dirs:
        hits = glob.glob(os.path.join(root, "**", "forinstance_meta.json"), recursive=True)
        if hits:
            return os.path.dirname(sorted(hits)[0])
    raise FileNotFoundError(f"forinstance_meta.json not found under {dirs}")


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed)
    algebra.set_use_triton(not args.no_triton)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    data_dir = find_data(args.data or ["/kaggle/input", "./data"])
    train_plots = load_plots(data_dir, {"train"})
    val_plots = load_plots(data_dir, {"val"})[: args.val_plots]
    with open(os.path.join(data_dir, "forinstance_meta.json")) as f:
        meta = json.load(f)
    args.class_names = meta.get("classes", CLASS_NAMES)
    num_classes = len(args.class_names) + 1  # label 0 = ignored
    setup = {"data": data_dir, "train": [p.key for p in train_plots], "val": [p.key for p in val_plots],
             "train_voxel_points": int(sum(len(p.y) for p in train_plots)),
             "val_voxel_points": int(sum(len(p.y) for p in val_plots)),
             "device": str(device), "triton": algebra.HAS_TRITON and not args.no_triton, "args": vars(args),
             "skipped_plots": meta.get("skipped", [])}
    print(json.dumps(setup, indent=1), flush=True)
    with open(os.path.join(args.out, "setup.json"), "w") as f:
        json.dump(setup, f, indent=1)

    train_ds = CylinderDataset(train_plots, args.radius, args.num_points, args.samples_per_epoch, seed=args.seed)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, drop_last=True,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda",
                        persistent_workers=False)
    gparams = GraphParams(r1=args.r1 / args.radius, r2=args.r2 / args.radius,
                          max_neighbors_1=args.k1, max_neighbors_2=args.k2)
    model = build_model(args.model, args.base_channels, num_classes, up_axis="z", head_norm=args.head_norm).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model {args.model} params {n_params}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.schedule == "cosine":
        # Linear warm-up, then cosine decay to 1 % over the epochs that fit in the time limit.
        warm = max(args.warmup_epochs, 0)
        total = max(args.epochs, warm + 1)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / (warm + 1) if e < warm else
                                                  0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (e - warm) / (total - warm))))
    else:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=6)
    weight = None
    if args.class_weights:
        counts = np.bincount(np.concatenate([p.y for p in train_plots]), minlength=num_classes).astype(np.float64)
        w = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1)), 0.0)
        w = w / w[1:].mean()
        weight = torch.tensor(w, dtype=torch.float32, device=device)
        print("class weights", [round(float(v), 3) for v in w[1:]], flush=True)
    crit = nn.CrossEntropyLoss(weight=weight, ignore_index=0, label_smoothing=args.label_smoothing)
    bn_loader = None
    has_bn = any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())
    if args.precise_bn > 0 and has_bn:
        # Fixed cylinders (one epoch number), so every recalibration sees the same data.
        bn_ds = CylinderDataset(train_plots, args.radius, args.num_points, args.precise_bn * args.batch_size,
                                seed=args.seed + 1)
        bn_ds.epoch = 10_000
        bn_loader = DataLoader(bn_ds, batch_size=args.batch_size, shuffle=False, drop_last=True,
                               num_workers=args.num_workers)

    def calibrate():
        if bn_loader is not None:
            recalibrate_bn(model, bn_loader, device, gparams, args.precise_bn, (args.ratio1, args.ratio2))

    if args.init and not os.path.exists(args.init):
        # A Kaggle kernel output is mounted under a path that depends on the Kaggle version.
        import glob
        hits = sorted(glob.glob(args.init, recursive=True))
        if not hits:
            raise FileNotFoundError(args.init)
        args.init = hits[0]
    if args.init:
        state = torch.load(args.init, map_location=device, weights_only=False)["model"]
        if args.head_norm == "layer":
            # The BatchNorm head's running statistics have no LayerNorm counterpart; its affine
            # weights have the same shape and are kept as the LayerNorm's starting point.
            state = {k: v for k, v in state.items() if not k.startswith("head.") or
                     k.rsplit(".", 1)[1] in ("weight", "bias")}
        model.load_state_dict(state, strict=True)
        print(f"initialised from {args.init}", flush=True)
        if bn_loader is not None and not args.resume:
            # Does the loaded model's validation score depend on its BatchNorm statistics?
            t0 = time.time()
            rec = {"epoch": 0, "val_miou_loaded_bn": evaluate(model, val_plots, args, device, gparams,
                                                               stride=args.val_stride)["voxel"]["miou"]}
            calibrate()
            ev0 = evaluate(model, val_plots, args, device, gparams, stride=args.val_stride)
            rec.update({"val_miou": ev0["voxel"]["miou"], "val_oa": ev0["voxel"]["oa"],
                        "val_iou": {k: round(v, 4) for k, v in ev0["voxel"]["iou"].items()},
                        "epoch_s": round(time.time() - t0, 1)})
            print(json.dumps(rec), flush=True)
            with open(os.path.join(args.out, "metrics.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")

    start_epoch, best = 1, -1.0
    last_path, best_path = os.path.join(args.out, "last.pt"), os.path.join(args.out, "best.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]

    ema = None
    if args.ema > 0:
        if has_bn:
            raise ValueError("--ema needs a model without BatchNorm")
        if args.resume:
            raise ValueError("--ema does not support --resume")
        # use_buffers=False is enough: without BatchNorm the only buffers are constants.
        ema = torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema))
    eval_model = ema.module if ema is not None else model

    if args.test_only:
        if not args.init:
            raise ValueError("--test-only needs --init")
        init_epoch = torch.load(args.init, map_location="cpu", weights_only=False).get("epoch")
        torch.save({"model": model.state_dict(), "args": vars(args), "epoch": init_epoch}, best_path)
        start_epoch = args.epochs + 1  # skip the training loop

    epoch_times = []
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_ds.epoch = epoch
        model.train()
        loss_sum, n_steps, skipped = 0.0, 0, 0
        for bi, data in enumerate(loader):
            if args.max_train_batches is not None and bi >= args.max_train_batches:
                break
            data = add_fps_indices(data.to(device, non_blocking=True), args.ratio1, args.ratio2)
            logits = model(build_hierarchy(data, gparams))
            loss = crit(logits, data.y)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                skipped += 1
                continue
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip)
            if not torch.isfinite(gnorm):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            if ema is not None:
                ema.update_parameters(model)
            loss_sum += loss.item()
            n_steps += 1
        train_s = time.time() - t0
        calibrate()
        ev = evaluate(eval_model, val_plots, args, device, gparams, stride=args.val_stride)
        miou = ev["voxel"]["miou"]
        sched.step(miou) if args.schedule == "plateau" else sched.step()
        improved = miou > best
        if improved:
            best = miou
            torch.save({"model": eval_model.state_dict(), "args": vars(args), "epoch": epoch}, best_path)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best": best, "args": vars(args)}, last_path)
        rec = {"epoch": epoch, "train_loss": loss_sum / max(n_steps, 1), "steps": n_steps, "skipped": skipped,
               "lr": opt.param_groups[0]["lr"], "train_s": round(train_s, 1), "epoch_s": round(time.time() - t0, 1),
               "val_miou": miou, "val_oa": ev["voxel"]["oa"],
               "val_iou": {k: round(v, 4) for k, v in ev["voxel"]["iou"].items()}, "best": improved,
               "val_confusion": {k: v["voxel_confusion"] for k, v in ev["per_plot"].items()}}
        if device.type == "cuda":
            rec["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        print(json.dumps(rec), flush=True)
        with open(os.path.join(args.out, "metrics.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        epoch_times.append(time.time() - t0)
        if (time.time() - t_start) + 2 * max(epoch_times) + 1800 > args.time_limit_h * 3600:
            print("stopping: time limit", flush=True)
            break

    if args.eval_grid:
        ck = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        model.eval()
        grid, base_points = [], args.num_points
        for item in args.eval_grid.split(","):
            stride, points = item.split(":")
            args.num_points = int(points)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            ev = evaluate(model, val_plots, args, device, gparams, stride=float(stride))
            if device.type == "cuda":
                torch.cuda.synchronize()
            rec = {"stride": float(stride), "num_points": int(points), "seconds": round(time.time() - t0, 1),
                   "val_miou": ev["voxel"]["miou"], "val_iou": ev["voxel"]["iou"]}
            print("grid", json.dumps(rec), flush=True)
            grid.append(rec)
        args.num_points = base_points
        with open(os.path.join(args.out, "speed_grid.json"), "w") as f:
            json.dump({"best_epoch": ck["epoch"], "val": [p.key for p in val_plots], "grid": grid}, f, indent=1)
        return

    if args.skip_test:
        print(f"test plots skipped; best val mIoU {best:.4f}", flush=True)
        return
    del train_ds, loader
    test_plots = load_plots(data_dir, {"test"}, raw=True)[: args.test_plots]
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    final = {"best_epoch": ck["epoch"], "params": n_params, "test_plots": [p.key for p in test_plots],
             "classes": args.class_names}
    t0 = time.time()
    final["test"] = evaluate(model, test_plots, args, device, gparams, raw=True)
    final["test_s"] = round(time.time() - t0, 1)
    print("test", json.dumps({k: final["test"][k] for k in ("raw", "voxel")}), flush=True)
    # Invariance check: every cylinder rotated about the vertical by a random angle.
    final["test_rotated_up"] = {k: v for k, v in evaluate(model, test_plots, args, device, gparams, raw=True,
                                                          rotate=True).items() if k in ("raw", "voxel")}
    print("test_rotated_up", json.dumps(final["test_rotated_up"]), flush=True)
    with open(os.path.join(args.out, "final.json"), "w") as f:
        json.dump(final, f, indent=1)


if __name__ == "__main__":
    main()
