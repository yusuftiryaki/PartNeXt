"""Hierarchy and neighbourhood graphs (FPS levels, radius graphs, kNN upsampling)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch_cluster import fps, knn, knn_graph, radius_graph
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_batch


@torch.compiler.disable
def safe_fps(*args, **kwargs):
    return fps(*args, **kwargs)


@torch.compiler.disable
def safe_radius_graph(*args, **kwargs):
    return radius_graph(*args, **kwargs)


@torch.compiler.disable
def safe_knn(*args, **kwargs):
    return knn(*args, **kwargs)


@torch.compiler.disable
def nearest_within_radius(pos, r, batch, k):
    """The k nearest neighbours (self included) that lie within r.

    radius_graph(max_num_neighbors=k) keeps an arbitrary k when more are in
    range: which ones depends on the search order, so the graph changes when
    the cloud is rotated. Nearest-k-within-r does not (barring exact ties).
    """
    edge_index = knn_graph(pos, k=k, batch=batch, loop=True)
    d = (pos[edge_index[0]] - pos[edge_index[1]]).norm(dim=-1)
    return edge_index[:, d <= r]


class NormalizeUnitSphere:
    def __call__(self, data: Data) -> Data:
        pos = data.pos - data.pos.mean(dim=0, keepdim=True)
        data.pos = pos / pos.norm(dim=1).max().clamp(min=1e-6)
        return data


def precompute_fps_indices(data: Data, ratio1: float = 0.5, ratio2: float = 0.25) -> Data:
    pos = data.pos
    batch = torch.zeros(pos.size(0), dtype=torch.long, device=pos.device)
    data.fps_idx_1 = safe_fps(pos, batch, ratio=ratio1).cpu().long()
    pos2 = pos[data.fps_idx_1]
    batch2 = torch.zeros(pos2.size(0), dtype=torch.long, device=pos2.device)
    data.fps_idx_2 = safe_fps(pos2, batch2, ratio=ratio2).cpu().long()
    return data


@torch.no_grad()
def add_fps_indices(data: Data, ratio1: float = 0.5, ratio2: float = 0.25) -> Data:
    """Batched FPS on the batch's own device (GPU), stored like precompute_fps_indices:
    per-graph local indices. Every graph must have the same number of points."""
    pos, batch = data.pos, data.batch
    n = torch.bincount(batch)
    off = torch.cumsum(n, 0) - n
    i1 = safe_fps(pos, batch, ratio=ratio1)
    b1 = batch[i1]
    i2 = safe_fps(pos[i1], b1, ratio=ratio2)
    n2 = torch.bincount(b1)
    off2 = torch.cumsum(n2, 0) - n2
    data.fps_idx_1 = i1 - off[b1]
    data.fps_idx_2 = i2 - off2[b1[i2]]
    return data


@dataclass
class GraphParams:
    r1: float = 0.10
    r2: float = 0.20
    max_neighbors_1: int = 16
    max_neighbors_2: int = 32
    # "nearest": k nearest within r (rotation invariant). "radius": the notebook's
    # radius_graph with an arbitrary cap.
    neighbors: str = "nearest"


@dataclass
class Hierarchy:
    pos: torch.Tensor
    batch: torch.Tensor
    fps_idx_1: torch.Tensor
    fps_idx_2: torch.Tensor
    pos2: torch.Tensor
    batch2: torch.Tensor
    pos3: torch.Tensor
    batch3: torch.Tensor
    edge_index_1: torch.Tensor
    edge_index_2: torch.Tensor
    assign_index_32: torch.Tensor
    assign_index_21: torch.Tensor
    dense_mask: torch.Tensor


@torch.no_grad()
def build_hierarchy(data: Data, params: GraphParams = GraphParams(), pos: torch.Tensor | None = None) -> Hierarchy:
    """Batch the precomputed FPS indices and build the graphs.

    ``pos`` overrides ``data.pos`` (used for rotated evaluation: FPS, radius and
    kNN only depend on distances, so the precomputed indices stay valid).
    """
    pos = data.pos if pos is None else pos
    batch = data.batch
    num_nodes = torch.bincount(batch)
    offset = torch.cumsum(num_nodes, 0) - num_nodes
    fps_idx_1 = (data.fps_idx_1.view(num_nodes.size(0), -1) + offset.view(-1, 1)).reshape(-1)
    pos2, batch2 = pos[fps_idx_1], batch[fps_idx_1]

    num_nodes_2 = torch.bincount(batch2)
    offset_2 = torch.cumsum(num_nodes_2, 0) - num_nodes_2
    fps_idx_2 = (data.fps_idx_2.view(num_nodes_2.size(0), -1) + offset_2.view(-1, 1)).reshape(-1)
    pos3, batch3 = pos2[fps_idx_2], batch2[fps_idx_2]

    if params.neighbors == "nearest":
        edge_index_1 = nearest_within_radius(pos, params.r1, batch, params.max_neighbors_1)
        edge_index_2 = nearest_within_radius(pos2, params.r2, batch2, params.max_neighbors_2)
    else:
        edge_index_1 = safe_radius_graph(pos, r=params.r1, batch=batch, max_num_neighbors=params.max_neighbors_1, loop=True)
        edge_index_2 = safe_radius_graph(pos2, r=params.r2, batch=batch2, max_num_neighbors=params.max_neighbors_2, loop=True)
    # knn(x, y): for every y point, its k nearest x points. [0] indexes y, [1] indexes x.
    assign_index_32 = safe_knn(pos3, pos2, k=3, batch_x=batch3, batch_y=batch2)
    assign_index_21 = safe_knn(pos2, pos, k=3, batch_x=batch2, batch_y=batch)

    max_n3 = int(torch.bincount(batch3).max().item())
    _, dense_mask = to_dense_batch(torch.zeros(pos3.size(0), 1, device=pos.device), batch3, max_num_nodes=max_n3)
    return Hierarchy(pos, batch, fps_idx_1, fps_idx_2, pos2, batch2, pos3, batch3,
                     edge_index_1, edge_index_2, assign_index_32, assign_index_21, dense_mask)
