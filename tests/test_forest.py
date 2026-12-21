import csv
import io
import json
import zipfile

import laspy
import numpy as np
import pytest
import torch

from clifford_seg import forest
from clifford_seg.forest import (CylinderDataset, confusion, load_plots, prepare, raw_labels, scores, tile_plot,
                                 voxel_subsample)


def synthetic_plot(seed, n_trees=4, size=24.0):
    """Terrain, low vegetation, stems, crowns and a few out-points (class 3)."""
    rng = np.random.default_rng(seed)
    pts, cls = [], []
    g = rng.uniform(0, size, (4000, 2))
    pts.append(np.c_[g, 0.05 * g[:, 0] + rng.normal(0, 0.02, len(g))]); cls.append(np.full(len(g), 2))
    lv = rng.uniform(0, size, (800, 2))
    pts.append(np.c_[lv, 0.05 * lv[:, 0] + rng.uniform(0.1, 0.8, len(lv))]); cls.append(np.full(len(lv), 1))
    for t in range(n_trees):
        c = rng.uniform(4, size - 4, 2)
        base = 0.05 * c[0]
        z = rng.uniform(0, 12, 600)
        a = rng.uniform(0, 2 * np.pi, 600)
        pts.append(np.c_[c[0] + 0.15 * np.cos(a), c[1] + 0.15 * np.sin(a), base + z]); cls.append(np.full(600, 4))
        v = rng.normal(0, 1.5, (1500, 3))
        pts.append(np.c_[c + v[:, :2], base + 12 + v[:, 2]]); cls.append(np.where(rng.random(1500) < 0.2, 6, 5))
    o = rng.uniform(0, size, (200, 2))
    pts.append(np.c_[o, 20 + o[:, 0] * 0]); cls.append(np.full(len(o), 3))
    pts.append(rng.uniform(0, size, (50, 3))); cls.append(np.zeros(50, dtype=int))
    return np.concatenate(pts) + np.array([500000.0, 6600000.0, 100.0]), np.concatenate(cls).astype(np.uint8)


def las_bytes(xyz, cls):
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.add_extra_dim(laspy.ExtraBytesParams(name="treeID", type=np.int32))
    header.offsets = xyz.min(0)
    header.scales = np.array([0.001, 0.001, 0.001])
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.classification = cls
    las.treeID = np.zeros(len(xyz), dtype=np.int32)
    buf = io.BytesIO()
    las.write(buf)
    return buf.getvalue()


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("fi")
    zpath = root / "fi.zip"
    rows = [("CULS/plot_1_annotated.las", "CULS", "dev"), ("CULS/plot_3_annotated.las", "CULS", "dev"),
            ("CULS/plot_2_annotated.las", "CULS", "test"), ("NIBIO2/plot1_annotated.las", "NIBIO2", "test")]
    with zipfile.ZipFile(zpath, "w") as zf:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["path", "folder", "split"])
        w.writerows(rows)
        zf.writestr("data_split_metadata.csv", buf.getvalue())
        for i, (path, _, _) in enumerate(rows[:3]):
            zf.writestr(path, las_bytes(*synthetic_plot(i)))
    out = root / "prepared"
    meta = prepare(str(zpath), str(out), voxel=0.2)
    return out, meta


def test_prepare_splits_and_labels(dataset):
    out, meta = dataset
    plots = meta["plots"]
    assert plots["CULS__plot_1_annotated"]["split"] == "train"
    assert plots["CULS__plot_3_annotated"]["split"] == "val"  # in VAL_PLOTS
    assert plots["CULS__plot_2_annotated"]["split"] == "test"
    assert "NIBIO2/plot1_annotated.las" in meta["skipped"]
    p = plots["CULS__plot_2_annotated"]
    assert p["out_points"] == 200 and p["kept"] == p["points"] - 200
    z = np.load(out / "CULS__plot_2_annotated.npz")
    assert set(np.unique(z["raw_y"])) <= {0, 1, 2, 3, 4, 5}
    assert len(z["raw_y"]) == p["kept"]
    assert "raw_xyz" not in np.load(out / "CULS__plot_1_annotated.npz")
    # stems: LAS 4 -> label 3
    assert p["raw_counts"][3] == 4 * 600


def test_voxel_subsample_one_point_per_voxel():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(0, 2, (5000, 3)).astype(np.float32)
    idx = voxel_subsample(xyz, 0.5, rng)
    keys = np.floor((xyz[idx] - xyz.min(0)) / 0.5).astype(int)
    assert len(np.unique(keys, axis=0)) == len(idx) == 64


def test_cylinder_dataset(dataset):
    out, _ = dataset
    plots = load_plots(str(out), {"train"})
    ds = CylinderDataset(plots, radius=6.0, num_points=512, samples_per_epoch=10)
    d = ds[0]
    assert d.pos.shape == (512, 3) and d.y.shape == (512,)
    assert d.pos[:, :2].norm(dim=1).max() <= 1.1 * 1.03  # scaled cylinder (augmentation <= 10 %)
    # same index, same epoch -> same sample
    assert torch.equal(ds[3].pos, ds[3].pos)


def test_tiling_covers_every_point(dataset):
    out, _ = dataset
    plot = load_plots(str(out), {"test"}, raw=True)[0]
    seen = np.zeros(len(plot.xyz), dtype=int)
    for d, part, n in tile_plot(plot, radius=6.0, stride=5.0, num_points=512):
        assert d.pos.shape == (512, 3) and len(part) == n <= 512
        seen[part] += 1
    assert seen.min() >= 1


def test_scores_and_raw_labels(dataset):
    out, _ = dataset
    plot = load_plots(str(out), {"test"}, raw=True)[0]
    lab = raw_labels(plot, plot.y.astype(np.int64))
    assert len(lab) == len(plot.raw_y)
    m = plot.raw_y > 0
    assert (lab[m] == plot.raw_y[m]).mean() > 0.9  # nearest voxel point mostly shares the label
    s = scores(confusion(plot.y, plot.y))
    assert s["miou"] == pytest.approx(1.0) and s["oa"] == pytest.approx(1.0)
    pred = plot.y.copy()
    pred[pred == 3] = 4  # every stem point called live branch
    s = scores(confusion(pred, plot.y))
    assert s["iou"]["stem"] == 0.0 and s["iou"]["terrain"] == 1.0


def test_train_forest_smoke(dataset, tmp_path):
    from clifford_seg import train_forest
    out, _ = dataset
    run = tmp_path / "run"
    train_forest.main(["--data", str(out), "--out", str(run), "--epochs", "1", "--samples-per-epoch", "4",
                       "--batch-size", "2", "--num-points", "512", "--radius", "6", "--stride", "6",
                       "--base-channels", "4", "--num-workers", "0", "--no-triton", "--eval-batch-size", "4"])
    final = json.loads((run / "final.json").read_text())
    assert 0.0 <= final["test"]["raw"]["miou"] <= 1.0
    assert final["test"]["raw"]["points"] > 0
    # V2 with up axis z: rotating each cylinder about the vertical changes nothing.
    assert final["test_rotated_up"]["raw"]["miou"] == pytest.approx(final["test"]["raw"]["miou"], abs=1e-3)


def test_train_forest_cosine_weights_init(dataset, tmp_path):
    from clifford_seg import train_forest
    out, _ = dataset
    common = ["--data", str(out), "--epochs", "2", "--samples-per-epoch", "4", "--batch-size", "2",
              "--num-points", "512", "--radius", "6", "--stride", "6", "--base-channels", "4",
              "--num-workers", "0", "--no-triton", "--eval-batch-size", "4", "--test-plots", "1"]
    train_forest.main(common + ["--out", str(tmp_path / "a")])
    train_forest.main(common + ["--out", str(tmp_path / "b"), "--schedule", "cosine", "--class-weights",
                                "--init", str(tmp_path / "a" / "best.pt"), "--lr", "5e-4", "--precise-bn", "2"])
    lines = [json.loads(x) for x in (tmp_path / "b" / "metrics.jsonl").read_text().splitlines()]
    check = lines.pop(0)  # BN check of the loaded model before training
    assert check["epoch"] == 0 and "val_miou_loaded_bn" in check and "val_miou" in check
    assert lines[0]["lr"] == pytest.approx(5e-4) and lines[1]["lr"] == pytest.approx(5e-6)  # warm-up, then cosine to 1 %


def test_train_forest_v3_ema_skip_test(dataset, tmp_path):
    from clifford_seg import train_forest
    out, _ = dataset
    train_forest.main(["--data", str(out), "--model", "v3", "--epochs", "1", "--samples-per-epoch", "4",
                       "--batch-size", "2", "--num-points", "512", "--radius", "6", "--stride", "6",
                       "--base-channels", "4", "--num-workers", "0", "--no-triton", "--ratio1", "0.25",
                       "--ema", "0.9", "--skip-test", "--out", str(tmp_path)])
    rec = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert np.array(list(rec["val_confusion"].values())).shape[1:] == (5, 5)
    assert not (tmp_path / "final.json").exists()
    best, last = (torch.load(tmp_path / f, weights_only=False)["model"] for f in ("best.pt", "last.pt"))
    assert best.keys() == last.keys()
    assert any(not torch.equal(best[k], last[k]) for k in best)  # best.pt holds the averaged weights
    run = tmp_path / "test"
    train_forest.main(["--data", str(out), "--model", "v3", "--num-points", "512", "--radius", "6", "--stride", "6",
                       "--base-channels", "4", "--num-workers", "0", "--no-triton", "--ratio1", "0.25",
                       "--test-only", "--init", str(tmp_path / "best.pt"), "--out", str(run)])
    final = json.loads((run / "final.json").read_text())
    assert final["best_epoch"] == 1 and not (run / "metrics.jsonl").exists()
    grid_run = tmp_path / "grid"
    train_forest.main(["--data", str(out), "--model", "v3", "--num-points", "512", "--radius", "6", "--stride", "6",
                       "--base-channels", "4", "--num-workers", "0", "--no-triton", "--ratio1", "0.25",
                       "--test-only", "--init", str(tmp_path / "best.pt"), "--eval-grid", "6:512,8:256",
                       "--out", str(grid_run)])
    grid = json.loads((grid_run / "speed_grid.json").read_text())
    assert [(g["stride"], g["num_points"]) for g in grid["grid"]] == [(6.0, 512), (8.0, 256)]
    assert all(0 <= g["val_miou"] <= 1 and g["seconds"] >= 0 for g in grid["grid"])
    assert not (grid_run / "final.json").exists()
    assert abs(final["test"]["raw"]["miou"] - final["test_rotated_up"]["raw"]["miou"]) < 1e-3


def test_layernorm_head_from_batchnorm_checkpoint(dataset, tmp_path):
    from clifford_seg import train_forest
    out, _ = dataset
    common = ["--data", str(out), "--epochs", "1", "--samples-per-epoch", "4", "--batch-size", "2",
              "--num-points", "512", "--radius", "6", "--stride", "6", "--base-channels", "4",
              "--num-workers", "0", "--no-triton", "--eval-batch-size", "4", "--test-plots", "1"]
    train_forest.main(common + ["--out", str(tmp_path / "a")])
    train_forest.main(common + ["--out", str(tmp_path / "b"), "--head-norm", "layer", "--precise-bn", "2",
                                "--init", str(tmp_path / "a" / "best.pt")])
    lines = [json.loads(x) for x in (tmp_path / "b" / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in lines] == [1]  # no BatchNorm, so no BN check
    final = json.loads((tmp_path / "b" / "final.json").read_text())
    assert abs(final["test"]["raw"]["miou"] - final["test_rotated_up"]["raw"]["miou"]) < 1e-3
    sa = torch.load(tmp_path / "a" / "best.pt", weights_only=False)["model"]
    sb = torch.load(tmp_path / "b" / "best.pt", weights_only=False)["model"]
    assert "head.1.running_mean" in sa and "head.1.running_mean" not in sb


def test_recalibrate_bn_is_plain_average():
    import torch.nn as nn

    from clifford_seg.train_forest import recalibrate_bn

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm1d(3)

        def forward(self, h):
            return self.bn(h.pos)

    batches = [torch.randn(50, 3) * (i + 1) + i for i in range(4)]

    class D:
        def __init__(self, x):
            self.pos = x

        def to(self, *a, **k):
            return self

    import clifford_seg.train_forest as tf
    orig_fps, orig_h = tf.add_fps_indices, tf.build_hierarchy
    tf.add_fps_indices, tf.build_hierarchy = (lambda d, *r: d), (lambda d, g: d)
    try:
        m = Tiny()
        m.bn.running_mean.fill_(99.0)
        m.eval()
        n = recalibrate_bn(m, [D(x) for x in batches], torch.device("cpu"), None, max_batches=3)
    finally:
        tf.add_fps_indices, tf.build_hierarchy = orig_fps, orig_h
    assert n == 3 and not m.training and m.bn.momentum == 0.1
    expected = torch.stack([x.mean(0) for x in batches[:3]]).mean(0)
    assert torch.allclose(m.bn.running_mean, expected, atol=1e-5)


def test_add_fps_indices_layout():
    from torch_geometric.data import Batch, Data

    from clifford_seg.graph import GraphParams, add_fps_indices, build_hierarchy
    b = add_fps_indices(Batch.from_data_list([Data(pos=torch.randn(64, 3)) for _ in range(3)]))
    assert b.fps_idx_1.numel() == 3 * 32 and b.fps_idx_2.numel() == 3 * 8
    assert int(b.fps_idx_1.max()) < 64 and int(b.fps_idx_2.max()) < 32
    h = build_hierarchy(b, GraphParams())
    assert torch.equal(h.batch2, torch.arange(3).repeat_interleave(32))
    assert torch.equal(h.batch3, torch.arange(3).repeat_interleave(8))
    # every graph's level-2 points are its own points
    assert torch.equal(b.batch[h.fps_idx_1], h.batch2)


def ply_bytes(xyz, sem):
    from clifford_seg.forest import PLY_DTYPE
    a = np.zeros(len(xyz), dtype=PLY_DTYPE)
    a["x"], a["y"], a["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    a["semantic_seg"], a["treeID"] = sem, 0
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(a)}\ncomment synthetic\nproperty float x\nproperty float y\nproperty float z\n"
              "property int semantic_seg\nproperty int treeID\nend_header\n")
    return header.encode() + a.tobytes()


@pytest.fixture(scope="module")
def dataset_v2(tmp_path_factory):
    from clifford_seg.forest import prepare_v2
    root = tmp_path_factory.mktemp("fi2")
    # v1 classes -> v2: terrain/low vegetation -> ground, stem/woody -> wood, live branches -> leaf
    to_v2 = np.array([7, 1, 1, 7, 2, 3, 2], dtype=np.int64)  # 7 = an unknown code, must become 0
    for zname, names in (("train_val_data.zip", ["A_plot_1_train", "A_plot_3_val"]),
                         ("test_data.zip", ["A_plot_2_test"])):
        with zipfile.ZipFile(root / zname, "w") as zf:
            zf.writestr("data/", "")
            for i, n in enumerate(names):
                xyz, cls = synthetic_plot(i + (2 if "test" in n else 0))
                zf.writestr(f"data/{n}.ply", ply_bytes(xyz - np.array([500000.0, 6600000.0, 0.0]), to_v2[cls]))
    out = root / "prepared"
    return out, prepare_v2(str(root), str(out), voxel=0.2)


def test_prepare_v2_splits_and_labels(dataset_v2):
    out, meta = dataset_v2
    assert meta["classes"] == ["ground", "wood", "leaf"]
    assert {k: v["split"] for k, v in meta["plots"].items()} == {
        "A_plot_1_train": "train", "A_plot_3_val": "val", "A_plot_2_test": "test"}
    for key, info in meta["plots"].items():
        z = np.load(out / f"{key}.npz")
        assert set(np.unique(z["vox_y"])) <= {0, 1, 2, 3} and info["unlabelled"] > 0
        assert ("raw_y" in z) == (info["split"] == "test")


def test_train_forest_v2_three_classes(dataset_v2, tmp_path):
    from clifford_seg import train_forest
    out, _ = dataset_v2
    train_forest.main(["--data", str(out), "--model", "v3", "--epochs", "1", "--samples-per-epoch", "4",
                       "--batch-size", "2", "--num-points", "512", "--radius", "6", "--stride", "6",
                       "--base-channels", "4", "--num-workers", "0", "--no-triton", "--ratio1", "0.25",
                       "--out", str(tmp_path)])
    final = json.loads((tmp_path / "final.json").read_text())
    assert final["classes"] == ["ground", "wood", "leaf"]
    assert list(final["test"]["raw"]["iou"]) == ["ground", "wood", "leaf"]
    assert np.array(final["test"]["raw_confusion"]).shape == (3, 3)
