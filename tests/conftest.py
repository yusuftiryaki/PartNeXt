import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch, Data

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clifford_seg.graph import NormalizeUnitSphere, precompute_fps_indices  # noqa: E402


def make_cloud(n=256, seed=0, num_classes=6, empty_labels=False):
    g = torch.Generator().manual_seed(seed)
    pos = torch.randn(n, 3, generator=g) * torch.tensor([1.0, 0.5, 0.3])
    y = torch.zeros(n, dtype=torch.long) if empty_labels else 1 + (pos[:, 0] > 0).long() + 2 * (pos[:, 1] > 0).long()
    d = NormalizeUnitSphere()(Data(pos=pos, y=y.clamp(max=num_classes - 1), category=torch.tensor([0])))
    return precompute_fps_indices(d)


@pytest.fixture
def batch():
    return Batch.from_data_list([make_cloud(seed=s) for s in range(3)])


def random_rotation(seed=0, axis=None, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    if axis is None:
        q, r = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=torch.float64))
        q = q * torch.sign(torch.diagonal(r))
        if torch.det(q) < 0:
            q[:, 0] = -q[:, 0]
        return q.to(dtype)
    th = float(torch.rand(1, generator=g)) * 6.283
    c, s = torch.cos(torch.tensor(th)), torch.sin(torch.tensor(th))
    i, j = [k for k in range(3) if k != axis]
    rot = torch.eye(3, dtype=torch.float64)
    rot[i, i], rot[i, j], rot[j, i], rot[j, j] = c, -s, s, c
    return rot.to(dtype)
