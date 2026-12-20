"""Train and evaluate on the PartNeXt cache.

    python -m clifford_seg.train --model v2 --up-axis y --out runs/v2

Writes metrics.jsonl (one line per epoch), best.pt, last.pt and final.json
(best checkpoint evaluated on the test split as is, rotated about the up axis
and rotated arbitrarily).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from . import algebra
from .data import (CACHE_NAME, CACHE_V2_NAME, META_NAME, META_V2_NAME, audit, find_file, load_meta,
                   notebook_split, usable_subset)
from .graph import GraphParams, build_hierarchy
from .model import AXES, build_model

DEFAULT_ROOTS = ["/kaggle/input", "./data"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def shape_miou(pred: torch.Tensor, target: torch.Tensor) -> float:
    """The notebook's per-object mIoU: mean IoU over the labelled parts present in the target."""
    ious = []
    for cls in torch.unique(target).tolist():
        if cls == 0:
            continue
        p, t = pred == cls, target == cls
        union = (p | t).sum().item()
        ious.append((p & t).sum().item() / union if union else 0.0)
    return float(np.mean(ious)) if ious else float("nan")


def leaf_instance_miou(pred: torch.Tensor, inst: torch.Tensor) -> float:
    """PartNeXt paper metric (after PartField): for every ground-truth leaf instance,
    the best IoU with any predicted segment; mean over instances.

    Predicted segments here are the points sharing a predicted class, so
    repeated parts (four legs) count as one segment and are penalised.
    """
    ious = []
    pred_ids = torch.unique(pred)
    for g in torch.unique(inst).tolist():
        if g == 0:
            continue
        t = inst == g
        best = 0.0
        for c in pred_ids.tolist():
            p = pred == c
            inter = (p & t).sum().item()
            if inter:
                best = max(best, inter / (p | t).sum().item())
        ious.append(best)
    return float(np.mean(ious)) if ious else float("nan")


def rotation_matrix(kind: str, up_axis: str | None, gen: torch.Generator) -> torch.Tensor | None:
    if kind == "none":
        return None
    if kind == "so3":
        q, r = torch.linalg.qr(torch.randn(3, 3, generator=gen))
        q = q * torch.sign(torch.diagonal(r))
        if torch.det(q) < 0:
            q[:, 0] = -q[:, 0]
        return q
    if kind == "up":
        axis = AXES[up_axis or "y"]
        th = float(torch.rand(1, generator=gen)) * 2 * math.pi
        i, j = [k for k in range(3) if k != axis]
        rot = torch.eye(3)
        rot[i, i], rot[i, j], rot[j, i], rot[j, j] = math.cos(th), -math.sin(th), math.sin(th), math.cos(th)
        return rot
    raise ValueError(kind)


@torch.no_grad()
def evaluate(model, loader, device, gparams, rotation="none", up_axis=None, seed=0, max_batches=None):
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    ious, inst_ious, correct, labelled = [], [], 0, 0
    for bi, data in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        data = data.to(device)
        pos = data.pos
        if rotation != "none":
            # One rotation per object.
            rots = torch.stack([rotation_matrix(rotation, up_axis, gen) for _ in range(data.num_graphs)]).to(device)
            pos = torch.einsum("nij,nj->ni", rots[data.batch], pos)
        logits = model(build_hierarchy(data, gparams, pos=pos))
        pred = logits.argmax(-1)
        valid = data.y > 0
        correct += (pred[valid] == data.y[valid]).sum().item()
        labelled += valid.sum().item()
        for i in range(data.num_graphs):
            m = data.batch == i
            v = shape_miou(pred[m], data.y[m])
            if not math.isnan(v):
                ious.append(v)
            if "inst" in data:
                w = leaf_instance_miou(pred[m], data.inst[m])
                if not math.isnan(w):
                    inst_ious.append(w)
    res = {"shape_miou": float(np.mean(ious)) if ious else float("nan"),
           "point_acc": correct / max(labelled, 1), "objects": len(ious)}
    if inst_ious:
        res["leaf_instance_miou"] = float(np.mean(inst_ious))
    return res


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["v1", "v2"], default="v2")
    p.add_argument("--up-axis", choices=["x", "y", "z", "none"], default="y",
                   help="v2 only: up direction given to the network (glTF meshes are y-up); 'none' = full SO(3)")
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=0.1)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--neighbors", choices=["nearest", "radius"], default="nearest")
    p.add_argument("--data-root", action="append", default=None)
    p.add_argument("--cache", choices=["v1", "v2"], default="v2",
                   help="v1: the notebook's cache; v2: rebuilt with global part labels (clifford_seg.data materialize)")
    p.add_argument("--num-points", type=int, default=2048)
    p.add_argument("--subset", type=int, default=None, help="use only the first N train/test objects (smoke runs)")
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-eval-batches", type=int, default=None)
    p.add_argument("--time-limit-h", type=float, default=11.3)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-triton", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", default="runs/run")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    up_axis = None if args.up_axis == "none" else args.up_axis
    seed_everything(args.seed)
    algebra.set_use_triton(not args.no_triton)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    roots = args.data_root or DEFAULT_ROOTS
    if args.cache == "v1":
        meta = load_meta(find_file(META_NAME, roots))
        cache = find_file(CACHE_NAME.format(n=args.num_points, seed=42), roots)
    else:
        with open(find_file(META_V2_NAME, roots)) as f:
            meta = json.load(f)
        cache = find_file(CACHE_V2_NAME.format(n=args.num_points), roots)
    num_classes = meta["total_parts"]
    print(f"cache {cache}", flush=True)
    items = torch.load(cache, weights_only=False)

    train_idx, test_idx = notebook_split(items, seed=42)
    report = {"audit_all": audit(items, num_classes).as_dict(),
              "audit_train": audit([items[i] for i in train_idx], num_classes).as_dict(),
              "audit_test": audit([items[i] for i in test_idx], num_classes).as_dict()}
    if args.subset:
        train_idx, test_idx = train_idx[: args.subset], test_idx[: max(args.subset // 4, 16)]
    train_ds, test_ds = usable_subset(items, train_idx), usable_subset(items, test_idx)
    report.update(train_objects=len(train_ds), test_objects=len(test_ds), num_classes=num_classes,
                  device=str(device), triton=algebra.HAS_TRITON and not args.no_triton, args=vars(args))
    print(json.dumps(report, indent=1), flush=True)
    with open(os.path.join(args.out, "setup.json"), "w") as f:
        json.dump(report, f, indent=1)

    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device.type == "cuda",
              persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **kw)
    test_loader = DataLoader(test_ds, shuffle=False, **kw)

    gparams = GraphParams(neighbors=args.neighbors)
    model = build_model(args.model, args.base_channels, num_classes, up_axis).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model {args.model} params {n_params}", flush=True)
    fwd = torch.compile(model) if args.compile else model

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)
    crit = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=args.label_smoothing)

    start_epoch, best = 1, -1.0
    last_path, best_path = os.path.join(args.out, "last.pt"), os.path.join(args.out, "best.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed at epoch {start_epoch}", flush=True)

    epoch_times = []
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, n_steps, skipped_empty, skipped_nonfinite = 0.0, 0, 0, 0
        for bi, data in enumerate(train_loader):
            if args.max_train_batches is not None and bi >= args.max_train_batches:
                break
            data = data.to(device, non_blocking=True)
            if not (data.y > 0).any():
                skipped_empty += 1
                continue
            logits = fwd(build_hierarchy(data, gparams))
            loss = crit(logits, data.y)
            if not torch.isfinite(loss):
                skipped_nonfinite += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip)
            if not torch.isfinite(gnorm):
                skipped_nonfinite += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            loss_sum += loss.item()
            n_steps += 1
        train_time = time.time() - t0
        ev = evaluate(fwd, test_loader, device, gparams, max_batches=args.max_eval_batches)
        sched.step(ev["shape_miou"])
        improved = ev["shape_miou"] > best
        if improved:
            best = ev["shape_miou"]
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, best_path)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best": best, "args": vars(args)}, last_path)
        rec = {"epoch": epoch, "train_loss": loss_sum / max(n_steps, 1), "steps": n_steps,
               "skipped_empty": skipped_empty, "skipped_nonfinite": skipped_nonfinite,
               "lr": opt.param_groups[0]["lr"], "train_s": round(train_time, 1),
               "epoch_s": round(time.time() - t0, 1), **{f"val_{k}": v for k, v in ev.items()}, "best": improved}
        if device.type == "cuda":
            rec["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        print(json.dumps(rec), flush=True)
        with open(os.path.join(args.out, "metrics.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        epoch_times.append(time.time() - t0)
        # Leave room for one more epoch plus the final evaluation.
        if (time.time() - t_start) + 2.5 * max(epoch_times) > args.time_limit_h * 3600:
            print("stopping: time limit", flush=True)
            break

    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    final = {"best_epoch": ck["epoch"], "params": n_params}
    for rot in ["none", "up", "so3"]:
        final[rot] = evaluate(model, test_loader, device, gparams, rotation=rot, up_axis=up_axis or "y",
                              max_batches=args.max_eval_batches)
        print(rot, json.dumps(final[rot]), flush=True)
    with open(os.path.join(args.out, "final.json"), "w") as f:
        json.dump(final, f, indent=1)


if __name__ == "__main__":
    main()
