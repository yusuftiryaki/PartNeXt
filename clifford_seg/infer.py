"""Segment a point cloud file with a trained forest checkpoint (CPU or GPU).

    python -m clifford_seg.infer cloud.laz --checkpoint model.pt --out labelled.ply

Reads PLY, LAS/LAZ, NPY or text (x y z in the first three columns), voxelises at
0.2 m, predicts on the voxel points with overlapping vertical cylinders and gives
every original point the label of its nearest voxel point, as in the evaluation.
"""

from __future__ import annotations

import argparse
import os
import time
from types import SimpleNamespace
from typing import Callable

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch_geometric.data import Batch

from . import algebra
from .forest import Plot, tile_plot, voxel_subsample
from .graph import GraphParams, add_fps_indices, build_hierarchy
from .model import build_model


def read_points(path: str) -> np.ndarray:
    """[n, 3] float64 coordinates from PLY, LAS/LAZ, NPY or a text file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".ply":
        from plyfile import PlyData

        v = PlyData.read(path)["vertex"]
        return np.stack([np.asarray(v["x"]), np.asarray(v["y"]), np.asarray(v["z"])], axis=1).astype(np.float64)
    if ext in (".las", ".laz"):
        import laspy

        las = laspy.read(path)
        return np.stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)], axis=1).astype(np.float64)
    if ext == ".npy":
        return np.load(path)[:, :3].astype(np.float64)
    for delim in (None, ",", ";"):
        try:
            return np.loadtxt(path, delimiter=delim, usecols=(0, 1, 2), comments=("#", "//"), dtype=np.float64)
        except ValueError:
            continue
    raise ValueError(f"cannot read {path}: expected PLY, LAS/LAZ, NPY or x y z text")


def write_ply(path: str, xyz: np.ndarray, labels: np.ndarray, class_names: list[str]) -> None:
    """Binary PLY with x, y, z, an integer label (1..K) and a colour per class."""
    from plyfile import PlyData, PlyElement

    rgb = np.array(CLASS_COLOURS.get(len(class_names), DEFAULT_COLOURS), dtype=np.uint8)
    col = rgb[(labels - 1) % len(rgb)]
    v = np.empty(len(xyz), dtype=[("x", "f8"), ("y", "f8"), ("z", "f8"), ("label", "u1"),
                                  ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    v["x"], v["y"], v["z"], v["label"] = xyz[:, 0], xyz[:, 1], xyz[:, 2], labels
    v["red"], v["green"], v["blue"] = col[:, 0], col[:, 1], col[:, 2]
    el = PlyElement.describe(v, "vertex", comments=["label: " + ", ".join(f"{i + 1}={n}" for i, n in enumerate(class_names))])
    PlyData([el]).write(path)


# ground brown, wood dark red, leaf green; five-class order: low veg, terrain, stem, live, woody
DEFAULT_COLOURS = [(150, 110, 70), (140, 40, 30), (70, 160, 60), (230, 180, 40), (90, 90, 200)]
CLASS_COLOURS = {3: [(150, 110, 70), (140, 40, 30), (70, 160, 60)],
                 5: [(170, 200, 90), (150, 110, 70), (140, 40, 30), (70, 160, 60), (110, 70, 40)]}


class Segmenter:
    def __init__(self, checkpoint: str, device: str | None = None, threads: int | None = None):
        if threads:
            torch.set_num_threads(threads)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        algebra.set_use_triton(self.device.type == "cuda" and algebra.HAS_TRITON)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        a = ck["args"]
        self.class_names = list(a.get("class_names") or ["ground", "wood", "leaf"])
        self.args = SimpleNamespace(radius=a["radius"], num_points=a["num_points"], ratio1=a["ratio1"],
                                    ratio2=a["ratio2"], eval_batch_size=1, stride=3.0)
        self.gparams = GraphParams(r1=a["r1"] / a["radius"], r2=a["r2"] / a["radius"],
                                   max_neighbors_1=a["k1"], max_neighbors_2=a["k2"])
        self.model = build_model(a["model"], a["base_channels"], len(self.class_names) + 1, up_axis="z")
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def segment(self, xyz: np.ndarray, stride: float = 3.0, voxel: float = 0.2, seed: int = 0,
                progress: Callable[[int, int], None] | None = None) -> dict:
        """Labels 1..K for every input point, plus the voxel points and timings."""
        t0 = time.time()
        origin = xyz.min(0)
        local = (xyz - origin).astype(np.float32)
        vi = voxel_subsample(local, voxel, np.random.default_rng(seed))
        plot = Plot("input", "test", local[vi], np.zeros(len(vi), dtype=np.uint8))
        tiles = list(tile_plot(plot, self.args.radius, stride, self.args.num_points, seed=seed))
        probs = np.zeros((len(vi), len(self.class_names)), dtype=np.float32)
        t1 = time.time()
        for n, (d, part, _) in enumerate(tiles):
            data = add_fps_indices(Batch.from_data_list([d]).to(self.device), self.args.ratio1, self.args.ratio2)
            logits = self.model(build_hierarchy(data, self.gparams))
            prob = torch.softmax(logits[:, 1:].float(), -1).cpu().numpy()
            probs[part] += prob[: len(part)]
            if progress:
                progress(n + 1, len(tiles))
        vox_pred = probs.argmax(1) + 1
        _, nn_idx = cKDTree(local[vi]).query(local, k=1, workers=-1)
        return {"labels": vox_pred[nn_idx].astype(np.uint8), "voxel_xyz": local[vi] + origin,
                "voxel_labels": vox_pred.astype(np.uint8), "chunks": len(tiles),
                "prepare_s": round(t1 - t0, 1), "predict_s": round(time.time() - t1, 1)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cloud")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True, help="output PLY with label and colour per point")
    p.add_argument("--stride", type=float, default=3.0, help="grid step of the cylinders (m); 5 is about 2.5x faster but less accurate")
    p.add_argument("--device", default=None)
    p.add_argument("--threads", type=int, default=None)
    args = p.parse_args(argv)
    seg = Segmenter(args.checkpoint, args.device, args.threads)
    xyz = read_points(args.cloud)
    res = seg.segment(xyz, stride=args.stride,
                      progress=lambda i, n: print(f"\rchunk {i}/{n}", end="", flush=True))
    print()
    write_ply(args.out, xyz, res["labels"], seg.class_names)
    counts = np.bincount(res["labels"], minlength=len(seg.class_names) + 1)[1:]
    print(f"{len(xyz)} points, {len(res['voxel_xyz'])} voxel points, {res['chunks']} chunks, "
          f"{res['prepare_s'] + res['predict_s']:.1f} s; " +
          ", ".join(f"{n} {c / len(xyz):.1%}" for n, c in zip(seg.class_names, counts)))


if __name__ == "__main__":
    main()
