"""FOR-instance (Puliti et al. 2023) semantic segmentation, following the ForAINet protocol.

ForAINet (Xiang et al. 2024, arXiv 2312.15084) reports per-class IoU on the
FOR-instance test plots for five classes: low vegetation, terrain, stem, live
branches, woody ("dead") branches. Out-points (class 3: trees outside the
annotated plot) are removed, NIBIO2 is not used, the network sees a 0.2 m voxel
subsample and every original point gets the label of its nearest voxel point.

    python -m clifford_seg.forest prepare --zip FORinstance_dataset.zip --out data/forinstance

writes one npz per plot (voxel points; raw points too for val/test plots) and
forinstance_meta.json.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import tempfile
import time
import zipfile
from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch_geometric.data import Data


CLASS_NAMES = ["low_vegetation", "terrain", "stem", "live_branches", "woody_branches"]
NUM_CLASSES = len(CLASS_NAMES) + 1  # label 0 = ignored (unclassified)
# LAS classification -> label. 0 (unclassified) stays 0 and is ignored; 3 (out-points) is removed.
LAS_TO_LABEL = np.zeros(256, dtype=np.uint8)
LAS_TO_LABEL[[1, 2, 4, 5, 6]] = [1, 2, 3, 4, 5]
OUT_POINTS = 3

# Validation plots, taken from the dev split (whole plots; RMIT and TUWIEN have a
# single dev file each and stay in training).
VAL_PLOTS = {"CULS/plot_3_annotated.las", "NIBIO/plot_2_annotated.las", "NIBIO/plot_9_annotated.las",
             "NIBIO/plot_19_annotated.las", "SCION/plot_87_annotated.las"}
EXCLUDED_FOLDERS = {"NIBIO2"}  # not in the v1 release; ForAINet does not use it either
META_NAME = "forinstance_meta.json"


def plot_key(path: str) -> str:
    return path.replace("/", "__").removesuffix(".las")


def voxel_subsample(xyz: np.ndarray, voxel: float, rng: np.random.Generator) -> np.ndarray:
    """Indices of one random point per occupied voxel."""
    keys = np.floor((xyz - xyz.min(0)) / voxel).astype(np.int64)
    perm = rng.permutation(len(xyz))
    _, first = np.unique(keys[perm], axis=0, return_index=True)
    return np.sort(perm[first])


def read_las(data: bytes | str):
    import laspy
    las = laspy.read(io.BytesIO(data) if isinstance(data, bytes) else data)
    xyz = np.stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)], 1)
    cls = np.asarray(las.classification, dtype=np.uint8)
    tree = np.asarray(las["treeID"], dtype=np.int32) if "treeID" in las.point_format.dimension_names else None
    return xyz, cls, tree


def prepare(zip_path: str, out_dir: str, voxel: float = 0.2, seed: int = 0, only: list[str] | None = None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    zf = zipfile.ZipFile(zip_path)
    names = set(zf.namelist())
    rows = list(csv.DictReader(io.TextIOWrapper(zf.open("data_split_metadata.csv"), encoding="utf-8")))
    meta = {"voxel": voxel, "classes": CLASS_NAMES, "plots": {}, "skipped": []}
    for row in rows:
        path, folder, split = row["path"], row["folder"], row["split"]
        if folder in EXCLUDED_FOLDERS or path not in names:
            meta["skipped"].append(path)
            continue
        if only and path not in only:
            continue
        t0 = time.time()
        if split == "dev":
            split = "val" if path in VAL_PLOTS else "train"
        # laspy wants a seekable file: extract the member to a temp file.
        with tempfile.NamedTemporaryFile(suffix=".las") as tmp:
            with zf.open(path) as src:
                while chunk := src.read(1 << 24):
                    tmp.write(chunk)
            tmp.flush()
            xyz, cls, _ = read_las(tmp.name)
        n_all = len(xyz)
        keep = cls != OUT_POINTS
        xyz, cls = xyz[keep], cls[keep]
        y = LAS_TO_LABEL[cls]
        offset = np.floor(xyz.min(0))
        local = (xyz - offset).astype(np.float32)
        vi = voxel_subsample(local, voxel, rng)
        arrays = {"vox_xyz": local[vi], "vox_y": y[vi], "offset": offset}
        if split in ("val", "test"):
            arrays.update(raw_xyz=local, raw_y=y)
        key = plot_key(path)
        np.savez(os.path.join(out_dir, key + ".npz"), **arrays)
        meta["plots"][key] = {
            "path": path, "folder": folder, "split": split, "points": n_all,
            "out_points": int((~keep).sum()), "kept": int(keep.sum()), "voxel_points": int(len(vi)),
            "raw_counts": np.bincount(y, minlength=NUM_CLASSES).tolist(),
            "voxel_counts": np.bincount(y[vi], minlength=NUM_CLASSES).tolist(),
            "extent_m": (local.max(0) - local.min(0)).round(1).tolist(),
        }
        print(f"{path} [{split}] {n_all} pts -> {len(vi)} voxels in {time.time() - t0:.0f} s", flush=True)
    with open(os.path.join(out_dir, META_NAME), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


@dataclass
class Plot:
    key: str
    split: str
    xyz: np.ndarray  # voxel points [n, 3] float32, metres
    y: np.ndarray  # [n] uint8 labels
    raw_xyz: np.ndarray | None = None
    raw_y: np.ndarray | None = None
    _tree: cKDTree | None = None

    @property
    def tree2d(self) -> cKDTree:
        if self._tree is None:
            self._tree = cKDTree(self.xyz[:, :2])
        return self._tree


def load_plots(data_dir: str, splits: set[str], raw: bool = False) -> list[Plot]:
    with open(os.path.join(data_dir, META_NAME)) as f:
        meta = json.load(f)
    plots = []
    for key, info in sorted(meta["plots"].items()):
        if info["split"] not in splits:
            continue
        z = np.load(os.path.join(data_dir, key + ".npz"))
        p = Plot(key, info["split"], z["vox_xyz"], z["vox_y"])
        if raw and "raw_xyz" in z:
            p.raw_xyz, p.raw_y = z["raw_xyz"], z["raw_y"]
        plots.append(p)
    return plots


def make_sample(xyz: np.ndarray, y: np.ndarray, center_xy: np.ndarray, radius: float, num_points: int,
                rng: np.random.Generator, augment: bool = False) -> Data:
    """A cylinder in local coordinates: xy relative to its axis, z relative to its
    lowest point (0.5 percentile), divided by the radius so the cylinder has radius 1.
    Fewer points than num_points are padded by repeating points."""
    n = len(xyz)
    if n >= num_points:
        sel = rng.choice(n, num_points, replace=False)
    else:
        sel = np.concatenate([np.arange(n), rng.choice(n, num_points - n, replace=True)])
    p = xyz[sel].astype(np.float64)
    p[:, :2] -= center_xy
    p[:, 2] -= np.percentile(p[:, 2], 0.5)
    if augment:
        p *= rng.uniform(0.9, 1.1)
        if rng.random() < 0.5:
            p[:, 1] = -p[:, 1]
        th = rng.uniform(0, 2 * np.pi)  # V2 is invariant to this; kept for other models
        c, s = np.cos(th), np.sin(th)
        p[:, :2] = p[:, :2] @ np.array([[c, -s], [s, c]]).T
        p += np.clip(rng.normal(0, 0.01, p.shape), -0.03, 0.03)
    # FPS indices are computed per batch on the GPU (graph.add_fps_indices).
    return Data(pos=torch.from_numpy((p / radius).astype(np.float32)), y=torch.from_numpy(y[sel].astype(np.int64)))


class CylinderDataset(torch.utils.data.Dataset):
    """Random training cylinders. Axis points are drawn with weight 1/sqrt(class
    frequency), as in ForAINet, so stems and woody branches are seen more often."""

    def __init__(self, plots: list[Plot], radius: float, num_points: int, samples_per_epoch: int,
                 augment: bool = True, seed: int = 0):
        self.plots, self.radius, self.num_points = plots, radius, num_points
        self.samples_per_epoch, self.augment, self.seed = samples_per_epoch, augment, seed
        counts = np.bincount(np.concatenate([p.y for p in plots]), minlength=NUM_CLASSES).astype(np.float64)
        w_cls = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1)), 0.0)
        w_cls[0] = 0.0
        self.cum = np.cumsum(np.concatenate([w_cls[p.y] for p in plots]))
        self.starts = np.cumsum([0] + [len(p.y) for p in plots])
        self.epoch = 0
        for p in plots:
            _ = p.tree2d  # build before workers fork

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        j = int(np.searchsorted(self.cum, rng.random() * self.cum[-1], side="right"))
        pi = int(np.searchsorted(self.starts, j, side="right") - 1)
        plot = self.plots[pi]
        center = plot.xyz[j - self.starts[pi], :2].astype(np.float64)
        idx = plot.tree2d.query_ball_point(center, self.radius)
        return make_sample(plot.xyz[idx], plot.y[idx], center, self.radius, self.num_points, rng, self.augment)


def tile_plot(plot: Plot, radius: float, stride: float, num_points: int, seed: int = 0):
    """Cover every voxel point of a plot: cylinders on a regular xy grid, each split
    into disjoint chunks of num_points (the last chunk padded). Yields
    (Data, point indices into plot.xyz, number of real points)."""
    rng = np.random.default_rng(seed)
    lo, hi = plot.xyz[:, :2].min(0), plot.xyz[:, :2].max(0)
    xs = np.arange(lo[0], hi[0] + stride, stride)
    ys = np.arange(lo[1], hi[1] + stride, stride)
    for cx in xs:
        for cy in ys:
            center = np.array([cx, cy])
            idx = np.asarray(plot.tree2d.query_ball_point(center, radius), dtype=np.int64)
            if len(idx) == 0:
                continue
            idx = idx[rng.permutation(len(idx))]
            n_chunks = int(np.ceil(len(idx) / num_points))
            for c in range(n_chunks):
                part = idx[c * num_points:(c + 1) * num_points]
                if len(part) < num_points:
                    # Pad with other points of the same cylinder so the chunk still sees its context.
                    pad = rng.choice(idx, num_points - len(part), replace=len(idx) < num_points - len(part))
                    full = np.concatenate([part, pad])
                else:
                    full = part
                p = plot.xyz[full].astype(np.float64)
                p[:, :2] -= center
                p[:, 2] -= np.percentile(plot.xyz[idx, 2], 0.5)
                d = Data(pos=torch.from_numpy((p / radius).astype(np.float32)),
                         y=torch.from_numpy(plot.y[full].astype(np.int64)))
                yield d, part, len(part)


def confusion(pred: np.ndarray, target: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Confusion over labelled points (target > 0); rows = target, cols = prediction."""
    m = target > 0
    return np.bincount(target[m].astype(np.int64) * num_classes + pred[m].astype(np.int64),
                       minlength=num_classes ** 2).reshape(num_classes, num_classes)


def scores(cm: np.ndarray) -> dict:
    cm = cm[1:, 1:].astype(np.float64)
    tp = np.diag(cm)
    iou = tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)
    acc = tp / np.maximum(cm.sum(1), 1)
    return {"miou": float(iou.mean()), "oa": float(tp.sum() / max(cm.sum(), 1)), "macc": float(acc.mean()),
            "iou": {n: float(v) for n, v in zip(CLASS_NAMES, iou)}, "points": int(cm.sum())}


def raw_labels(plot: Plot, vox_pred: np.ndarray) -> np.ndarray:
    """Every original point takes the prediction of its nearest voxel point."""
    _, nn_idx = cKDTree(plot.xyz).query(plot.raw_xyz, k=1, workers=-1)
    return vox_pred[nn_idx]


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--zip", required=True)
    pp.add_argument("--out", required=True)
    pp.add_argument("--voxel", type=float, default=0.2)
    pp.add_argument("--only", action="append", default=None, help="only these plot paths (debugging)")
    pp.add_argument("--download", action="store_true", help="download the zip from Zenodo first if missing")
    args = p.parse_args(argv)
    if args.download and not os.path.exists(args.zip):
        import urllib.request
        url = "https://zenodo.org/api/records/8287792/files/FORinstance_dataset.zip/content"
        t0 = time.time()
        urllib.request.urlretrieve(url, args.zip)
        print(f"downloaded {os.path.getsize(args.zip)} bytes in {time.time() - t0:.0f} s", flush=True)
    prepare(args.zip, args.out, args.voxel, only=args.only)


if __name__ == "__main__":
    main()
