"""PartNeXt point clouds: materialised cache, audit and the notebook's split."""

from __future__ import annotations

import glob
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Subset, random_split
from torch_geometric.data import Data

from .graph import NormalizeUnitSphere, precompute_fps_indices

# The notebook's cache (labels = per-category template ids, 35 % of objects empty).
CACHE_NAME = "partnext_train_n{n}_seed{seed}_fps.pt"
META_NAME = "partnext_meta_cache.json"
# Rebuilt cache (materialize below): global part labels, instance ids, all objects.
CACHE_V2_NAME = "partnext_v2_n{n}.pt"
META_V2_NAME = "partnext_v2_meta.json"


def find_file(name: str, roots: list[str]) -> str:
    for root in roots:
        hits = glob.glob(os.path.join(root, "**", name), recursive=True)
        if hits:
            return sorted(hits)[0]
    raise FileNotFoundError(f"{name} not found under {roots}")


def load_meta(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


@dataclass
class Audit:
    total: int
    no_labels: int  # every point has label 0 (unlabelled or failed download)
    zero_points: int  # all coordinates zero: the mesh download failed
    out_of_range: int  # labels >= num_classes

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def is_usable(d: Data) -> bool:
    return bool((d.y > 0).any())


def audit(items: list[Data], num_classes: int) -> Audit:
    no_labels = zero_points = oor = 0
    for d in items:
        if not (d.y > 0).any():
            no_labels += 1
        if not d.pos.abs().gt(0).any():
            zero_points += 1
        if (d.y >= num_classes).any():
            oor += 1
    return Audit(len(items), no_labels, zero_points, oor)


def notebook_split(items: list[Data], seed: int = 42, train_fraction: float = 0.8):
    """The notebook's split: random_split of the whole HF 'train' split, 80/20, seed 42.

    Kept so results stay comparable with the notebook's runs. It is not the
    paper's evaluation set.
    """
    n_train = int(train_fraction * len(items))
    g = torch.Generator().manual_seed(seed)
    train, test = random_split(items, [n_train, len(items) - n_train], generator=g)
    return list(train.indices), list(test.indices)


def usable_subset(items: list[Data], indices: list[int]) -> Subset:
    return Subset(items, [i for i in indices if is_usable(items[i])])


# -----------------------------------------------------------------------------
# Materialisation from Hugging Face (the notebook's PartNeXtDataset)
# -----------------------------------------------------------------------------
def _parse(v):
    return json.loads(v) if isinstance(v, str) else v


def _leaves(node: dict, path: tuple = ()):
    """Yield (maskId, refNodeId, name path) for every leaf."""
    here = path + (node.get("name", "?"),)
    children = node.get("children") or []
    if children:
        for child in children:
            yield from _leaves(child, here)
    elif "maskId" in node:
        yield int(node["maskId"]), int(node.get("refNodeId", 0)), here


def category_of(hierarchy: list) -> str:
    return hierarchy[0].get("name", "?") if hierarchy else "?"


def build_label_map(rows) -> dict:
    """Global part classes: one per (category, template refNodeId) leaf.

    refNodeId is an id in the category's own template (README: "the ID
    corresponding to the node in the hierarchy template"), so 8 is a lens in
    Glasses and something else in Table. The notebook used it directly as a
    class over all categories. refNodeId <= 0 (root, "Other") is unlabelled.
    """
    pairs = {}
    for row in rows:
        h = _parse(row["hierarchyList"])
        cat = category_of(h)
        for root in h:
            for _, ref, names in _leaves(root):
                if ref > 0:
                    pairs.setdefault((cat, ref), "/".join(names[:1] + names[-1:]))
    keys = sorted(pairs)
    return {"classes": [{"category": c, "ref": r, "name": pairs[(c, r)]} for c, r in keys],
            "categories": sorted({c for c, _ in keys})}


def scene_meshes(scene) -> list:
    """The meshes in the annotation's order (PartNeXt toolkit's scene2meshes).

    Mesh index k of the masks is the k-th entry of scene.geometry with its node
    transform applied. The notebook used scene.dump(), which walks the scene
    graph instead: a different order (and instanced meshes repeated), so mask
    face indices landed on the wrong meshes or out of range.
    """
    import trimesh

    if not isinstance(scene, trimesh.Scene):
        return [scene]
    nodes = scene.graph.geometry_nodes
    meshes = []
    for name, geom in scene.geometry.items():
        if not isinstance(geom, trimesh.Trimesh):
            raise ValueError(f"unsupported geometry {type(geom).__name__}")
        owners = nodes.get(name, [])
        if len(owners) != 1:
            raise ValueError(f"geometry {name} has {len(owners)} nodes")
        transform, _ = scene.graph[owners[0]]
        meshes.append(geom.copy().apply_transform(transform))
    return meshes


def sample_object(row: dict, mesh_root: str, num_points: int, seed: int, class_index: dict) -> tuple[Data, str | None]:
    """Sample one object. Returns (data, error); on error the cloud is all zeros.

    y: global part class (0 = unlabelled/"Other"), inst: leaf instance
    (maskId + 1, 0 = none), category: index into the meta's categories.
    """
    import trimesh
    from huggingface_hub import hf_hub_download

    masks, hierarchy = _parse(row["masks"]), _parse(row["hierarchyList"])
    face_num = _parse(row.get("mesh_face_num") or "{}")
    cat = category_of(hierarchy)
    mask_class = {}
    for root in hierarchy:
        for mask_id, ref, _ in _leaves(root):
            mask_class[mask_id] = class_index.get((cat, ref), 0)

    path = ""
    try:
        path = hf_hub_download(repo_id="AuWang/PartNeXt_mesh", repo_type="dataset",
                               filename=f"glbs/{row['type_id']}/{row['model_id']}.glb", local_dir=mesh_root)
        # Textures are not needed and dominate memory; process=False keeps faces as stored.
        try:
            scene = trimesh.load(path, force="scene", process=False, skip_materials=True)
        except TypeError:  # older trimesh without skip_materials
            scene = trimesh.load(path, force="scene", process=False)
        meshes = scene_meshes(scene)
        del scene
        counts = [len(m.faces) for m in meshes]
        if face_num and [int(face_num[str(i)]) for i in range(len(face_num))] != counts:
            raise ValueError(f"face counts {counts[:6]} != annotation {list(face_num.values())[:6]}")
        offsets = np.concatenate([[0], np.cumsum(counts)])
        labels = np.zeros(offsets[-1], dtype=np.int64)
        inst = np.zeros(offsets[-1], dtype=np.int64)
        for mask_id, per_mesh in masks.items():
            for mesh_idx, faces in per_mesh.items():
                idx = offsets[int(mesh_idx)] + np.asarray(faces, dtype=np.int64)
                labels[idx] = mask_class.get(int(mask_id), 0)
                inst[idx] = int(mask_id) + 1
        merged = trimesh.util.concatenate(meshes)
        if merged.area <= 0:
            raise ValueError("no surface to sample")
        pts, face_idx = trimesh.sample.sample_surface(merged, num_points, seed=seed)
        data = Data(pos=torch.tensor(np.asarray(pts), dtype=torch.float),
                    y=torch.tensor(labels[face_idx]), inst=torch.tensor(inst[face_idx]))
        err = None
    except Exception as e:  # noqa: BLE001
        data = Data(pos=torch.zeros(num_points, 3), y=torch.zeros(num_points, dtype=torch.long),
                    inst=torch.zeros(num_points, dtype=torch.long))
        err = f"{type(e).__name__}: {e}"
    finally:
        if path and os.path.exists(path):
            os.remove(path)
    data.model_id = row["model_id"]
    data.cat_name = cat
    return precompute_fps_indices(NormalizeUnitSphere()(data)), err


def materialize(out_dir: str, mesh_root: str, num_points: int = 2048, workers: int = 8,
                limit: int | None = None, retries: int = 3, time_limit_h: float = 11.0) -> str:
    """Rebuild the cache from Hugging Face. Object i is HF row i (same order as the notebook)."""
    import concurrent.futures as cf

    from datasets import load_dataset

    t0 = time.time()
    rows = load_dataset("AuWang/PartNeXt", split="train")
    n = len(rows) if limit is None else min(limit, len(rows))
    lm = build_label_map(rows)
    class_index = {(c["category"], c["ref"]): i + 1 for i, c in enumerate(lm["classes"])}
    cat_index = {c: i for i, c in enumerate(lm["categories"])}
    print(f"{n} objects, {len(class_index)} part classes, {len(cat_index)} categories", flush=True)

    def work(i):
        err = None
        for attempt in range(retries):
            data, err = sample_object(rows[i], os.path.join(mesh_root, str(i % workers)), num_points, i, class_index)
            if err is None or "face counts" in err or "unsupported" in err or "nodes" in err:
                break
            time.sleep(3 * 2 ** attempt)
        data.category = torch.tensor([cat_index.get(data.cat_name, -1)])
        return i, data, err

    items: list = [None] * n
    failures = {}
    with cf.ThreadPoolExecutor(workers) as ex:
        futures = [ex.submit(work, i) for i in range(n)]
        for k, fut in enumerate(cf.as_completed(futures), 1):
            i, data, err = fut.result()
            items[i] = data
            if err:
                failures[i] = {"model_id": rows[i]["model_id"], "error": err}
                if len(failures) <= 20:
                    print(f"  fail {i} {rows[i]['model_id']}: {err[:200]}", flush=True)
            if k % 500 == 0 or k == n:
                print(f"[{time.strftime('%H:%M:%S')}] {k}/{n} failures {len(failures)}", flush=True)
            if time.time() - t0 > time_limit_h * 3600:
                print("time limit: cancelling the rest", flush=True)
                for f in futures:
                    f.cancel()
                break

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, CACHE_V2_NAME.format(n=num_points))
    for i in range(n):
        if items[i] is None:  # not reached before the time limit
            items[i] = Data(pos=torch.zeros(num_points, 3), y=torch.zeros(num_points, dtype=torch.long),
                            inst=torch.zeros(num_points, dtype=torch.long), category=torch.tensor([-1]))
            items[i] = precompute_fps_indices(items[i])
            failures[i] = {"model_id": rows[i]["model_id"], "error": "NotReached: time limit"}
    torch.save(items, path)
    kinds: dict = {}
    for f in failures.values():
        kinds[f["error"].split(":")[0]] = kinds.get(f["error"].split(":")[0], 0) + 1
    meta = {"total_parts": len(class_index) + 1, **lm, "objects": n, "num_points": num_points,
            "failures": len(failures), "failure_kinds": kinds,
            "labelled_points_fraction": float(np.mean([(d.y > 0).float().mean().item() for d in items])),
            "seconds": round(time.time() - t0)}
    with open(os.path.join(out_dir, META_V2_NAME), "w") as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(out_dir, "failures.json"), "w") as f:
        json.dump(failures, f, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("classes", "categories")}), flush=True)
    return path


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["materialize"])
    p.add_argument("--out", default="data_v2")
    p.add_argument("--mesh-root", default="/tmp/glbs")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--time-limit-h", type=float, default=11.0)
    a = p.parse_args()
    materialize(a.out, a.mesh_root, workers=a.workers, limit=a.limit, time_limit_h=a.time_limit_h)
