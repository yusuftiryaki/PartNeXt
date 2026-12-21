"""Clifford-Dirac point-cloud segmentation networks.

CliffordNetV1  the notebook architecture ("HierarchicalFPSCliffordNet"), with the
               algebra fixed and the attention computed without the
               [B, N, N, C, 8] tensor. Same parameters and state_dict keys.
               Not rotation equivariant: dense layers mix the 8 components.
CliffordNetV2  the same hierarchy made equivariant end to end: grade-wise
               linear maps, a discrete Dirac operator on differences,
               multivector normalisation, attention scores and readout from
               rotation invariants. With ``up_axis`` the up direction is an
               input, so the network is equivariant to rotations about that
               axis only (the right symmetry for upright objects and trees).
CliffordNetV3  for upright scenes (needs ``up_axis``): reads every invariant of
               rotations about that axis (V2 only reads grade norms, which hide
               the sign and the vertical part), does not see the horizontal
               position inside the cylinder, has more layers and refines the
               features on the way back up.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import to_dense_batch
from torch.utils.checkpoint import checkpoint

from .algebra import GRADE_OF, embed_vector, gp, grade_norms, mean_gp_pairwise
from .graph import Hierarchy

AXES = {"x": 0, "y": 1, "z": 2}


def safe_norm(x: torch.Tensor, dim: int = -1, keepdim: bool = False, eps: float = 1e-6) -> torch.Tensor:
    x32 = x.float()
    return torch.sqrt((x32 ** 2).sum(dim=dim, keepdim=keepdim) + eps).to(x.dtype)


def knn_interpolate(src: torch.Tensor, assign_index: torch.Tensor, n_out: int) -> torch.Tensor:
    """Average of the k source features assigned to each output point (k = 3)."""
    row, col = assign_index[0], assign_index[1]
    out = src.new_zeros((n_out,) + src.shape[1:])
    out.index_add_(0, row, src[col])
    count = torch.bincount(row, minlength=n_out).clamp(min=1).to(src.dtype)
    return out / count.view(-1, *([1] * (src.dim() - 1)))


def make_head(in_dim: int, num_classes: int, norm: str = "batch") -> nn.Sequential:
    """norm="layer" makes every point's output independent of the other points in the
    batch (no running statistics), at the cost of the notebook's original head."""
    Norm = {"batch": nn.BatchNorm1d, "layer": nn.LayerNorm}[norm]
    return nn.Sequential(
        nn.Linear(in_dim, 256), Norm(256), nn.GELU(), nn.Dropout(0.3),
        nn.Linear(256, 128), Norm(128), nn.GELU(), nn.Dropout(0.2),
        nn.Linear(128, num_classes),
    )


def resonance_features(x_state: torch.Tensor, msg_state: torch.Tensor) -> torch.Tensor:
    """The notebook's 7 gate features. All are rotation invariant once the product is correct."""
    x_n = F.normalize(x_state, p=2, dim=-1, eps=1e-4)
    m_n = F.normalize(msg_state, p=2, dim=-1, eps=1e-4)
    g = gp(x_n, m_n)
    return torch.cat([
        g[..., 0:1],
        safe_norm(g[..., 1:4], keepdim=True),
        safe_norm(g[..., 4:7], keepdim=True),
        g[..., 7:8].abs(),
        safe_norm(x_state, keepdim=True),
        safe_norm(msg_state, keepdim=True),
        safe_norm(msg_state - x_state, keepdim=True),
    ], dim=-1)


# =============================================================================
# V1: notebook architecture
# =============================================================================
class CliffordDiracLayerV1(MessagePassing):
    def __init__(self, channels: int):
        super().__init__(aggr="mean", node_dim=0)
        self.channels = channels
        self.weight = nn.Linear(channels, channels, bias=False)
        self.distance_mlp = nn.Sequential(nn.Linear(1, channels), nn.SiLU(), nn.Linear(channels, channels))
        self.resonance_mlp = nn.Sequential(nn.Linear(7, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x, edge_index, v_ij, dist):
        x_proj = self.weight(x.transpose(1, 2)).transpose(1, 2)
        msg = self.propagate(edge_index, x=x_proj, v_ij=v_ij, dist_weight=self.distance_mlp(dist))
        gate = torch.sigmoid(self.resonance_mlp(resonance_features(x_proj, msg)))
        return gate * msg

    def message(self, x_j, v_ij, dist_weight):
        return gp(embed_vector(v_ij).unsqueeze(1), x_j) * dist_weight.unsqueeze(-1)


class CliffordSelfAttentionV1(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.W_q = nn.Linear(channels, channels, bias=False)
        self.W_k = nn.Linear(channels, channels, bias=False)
        self.W_v = nn.Linear(channels, channels, bias=False)
        self.score_net = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x, mask):
        B, N, C, _ = x.shape
        q = self.W_q(x.transpose(2, 3)).transpose(2, 3)
        k = self.W_k(x.transpose(2, 3)).transpose(2, 3)
        v = self.W_v(x.transpose(2, 3)).transpose(2, 3)
        scores = self.score_net(torch.tanh(mean_gp_pairwise(q, k))).squeeze(-1)
        scores = scores.masked_fill(~(mask.unsqueeze(1) & mask.unsqueeze(2)), -10000.0)
        attn = F.softmax(scores / math.sqrt(C), dim=-1)
        return torch.einsum("bij,bjck->bick", attn, v) + x


class CliffordNetV1(nn.Module):
    def __init__(self, base_channels: int, num_part_classes: int, **_):
        super().__init__()
        C = self.C = base_channels
        self.layer1 = CliffordDiracLayerV1(C)
        self.layer2 = CliffordDiracLayerV1(C * 2)
        self.lin1 = nn.Linear(C * 8, C * 2 * 8)
        self.lin2 = nn.Linear(C * 2 * 8, C * 4 * 8)
        self.manager = CliffordSelfAttentionV1(C * 4)
        self.head = make_head((C * 4 + C * 2 + C) * 8, num_part_classes)

    @staticmethod
    def _edges(pos, edge_index):
        row, col = edge_index[1], edge_index[0]
        diff = pos[row] - pos[col]
        d = safe_norm(diff, keepdim=True)
        return diff / (d + 1e-8), d

    def forward(self, h: Hierarchy) -> torch.Tensor:
        C = self.C
        pos = h.pos
        x0 = embed_vector(pos).unsqueeze(1).expand(-1, C, -1).contiguous()

        v1, d1 = self._edges(pos, h.edge_index_1)
        x1 = x0 + self.layer1(x0, h.edge_index_1, v1, d1)
        f1 = (x1 / (safe_norm(x1, keepdim=True).mean(dim=1, keepdim=True) + 1e-6)).reshape(x1.size(0), -1)

        x2_in = self.lin1(x1[h.fps_idx_1].reshape(h.fps_idx_1.numel(), -1)).reshape(-1, C * 2, 8)
        v2, d2 = self._edges(h.pos2, h.edge_index_2)
        x2 = x2_in + self.layer2(x2_in, h.edge_index_2, v2, d2)
        f2 = (x2 / (safe_norm(x2, keepdim=True).mean(dim=1, keepdim=True) + 1e-6)).reshape(x2.size(0), -1)

        x3_in = self.lin2(x2[h.fps_idx_2].reshape(h.fps_idx_2.numel(), -1)).reshape(-1, C * 4, 8)
        x_dense, _ = to_dense_batch(x3_in.reshape(x3_in.size(0), -1), h.batch3, max_num_nodes=h.dense_mask.size(1))
        x3 = self.manager(x_dense.view(x_dense.size(0), x_dense.size(1), C * 4, 8), h.dense_mask)
        f3 = x3[h.dense_mask].reshape(-1, C * 4 * 8)

        f2c = torch.cat([knn_interpolate(f3, h.assign_index_32, h.pos2.size(0)), f2], dim=-1)
        f_up = knn_interpolate(f2c, h.assign_index_21, pos.size(0))
        return self.head(torch.cat([f_up, f1], dim=-1))


# =============================================================================
# V2: equivariant
# =============================================================================
class MVLinear(nn.Module):
    """Channel mixing with one weight matrix per grade; bias on the scalar part only."""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(4, out_channels, in_channels))
        nn.init.uniform_(self.weight, -1 / math.sqrt(in_channels), 1 / math.sqrt(in_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.register_buffer("grade_index", torch.tensor(GRADE_OF), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [..., C_in, 8]
        w = self.weight[self.grade_index]  # [8, out, in]
        y = torch.einsum("...ik,koi->...ok", x, w)
        if self.bias is not None:
            y = torch.cat([y[..., :1] + self.bias.unsqueeze(-1), y[..., 1:]], dim=-1)
        return y


class MVLayerNorm(nn.Module):
    """Divide by the RMS multivector norm over channels; per-channel scale."""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt((x.float() ** 2).sum(-1).mean(-1, keepdim=True) + self.eps).to(x.dtype)
        return x / rms.unsqueeze(-1) * self.gamma.view(-1, 1)


class CliffordDiracLayerV2(nn.Module):
    """Discrete Dirac operator: D x_i = mean_j w_c(|r_ij|) r^_ij (x_j - x_i).

    Self loops are dropped (r^_ii is undefined and x_i - x_i = 0).
    """

    def __init__(self, channels: int):
        super().__init__()
        self.proj = MVLinear(channels, channels, bias=False)
        self.distance_mlp = nn.Sequential(nn.Linear(1, channels), nn.SiLU(), nn.Linear(channels, channels))
        self.resonance_mlp = nn.Sequential(nn.Linear(7, 16), nn.GELU(), nn.Linear(16, 1))
        self.norm = MVLayerNorm(channels)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        keep = src != dst
        src, dst = src[keep], dst[keep]
        diff = pos[dst] - pos[src]
        d = safe_norm(diff, keepdim=True)
        v = embed_vector(diff / (d + 1e-8))

        x_proj = self.proj(x)
        m = gp(v.unsqueeze(1), x_proj[src] - x_proj[dst]) * self.distance_mlp(d).unsqueeze(-1)
        msg = x.new_zeros(x.shape)
        msg.index_add_(0, dst, m)
        count = torch.bincount(dst, minlength=x.size(0)).clamp(min=1).to(x.dtype)
        msg = msg / count.view(-1, 1, 1)

        gate = torch.sigmoid(self.resonance_mlp(resonance_features(x_proj, msg)))
        return self.norm(x + gate * msg)


class CliffordSelfAttentionV2(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.q = MVLinear(channels, channels, bias=False)
        self.k = MVLinear(channels, channels, bias=False)
        self.v = MVLinear(channels, channels, bias=False)
        self.score_net = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))
        self.norm = MVLayerNorm(channels)

    def forward(self, x, mask):  # x [B, N, C, 8]
        p = mean_gp_pairwise(self.q(x), self.k(x))  # [B, N, N, 8]
        scores = self.score_net(torch.tanh(grade_norms(p))).squeeze(-1)
        scores = scores.masked_fill(~(mask.unsqueeze(1) & mask.unsqueeze(2)), -10000.0)
        attn = F.softmax(scores, dim=-1)
        return self.norm(torch.einsum("bij,bjck->bick", attn, self.v(x)) + x)


class CliffordNetV2(nn.Module):
    def __init__(self, base_channels: int, num_part_classes: int, up_axis: str | None = None,
                 head_norm: str = "batch", **_):
        super().__init__()
        C = self.C = base_channels
        self.up_axis = up_axis
        self.layer1 = CliffordDiracLayerV2(C)
        self.lin1 = MVLinear(C, C * 2)
        self.layer2 = CliffordDiracLayerV2(C * 2)
        self.lin2 = MVLinear(C * 2, C * 4)
        self.manager = CliffordSelfAttentionV2(C * 4)
        self.readout_norm = nn.LayerNorm((C * 4 + C * 2 + C) * 4)
        self.head = make_head((C * 4 + C * 2 + C) * 4, num_part_classes, head_norm)

    def embed(self, pos: torch.Tensor) -> torch.Tensor:
        C = self.C
        x0 = embed_vector(pos).unsqueeze(1).expand(-1, C, -1).clone()
        if self.up_axis is not None:
            # Half the channels carry the (constant) up vector instead of the position.
            up = torch.zeros(8, device=pos.device, dtype=pos.dtype)
            up[1 + AXES[self.up_axis]] = 1.0
            x0[:, C // 2:] = up
        return x0

    def forward(self, h: Hierarchy) -> torch.Tensor:
        C = self.C
        x1 = self.layer1(self.embed(h.pos), h.pos, h.edge_index_1)
        x2 = self.layer2(self.lin1(x1[h.fps_idx_1]), h.pos2, h.edge_index_2)
        x3_in = self.lin2(x2[h.fps_idx_2])
        x_dense, _ = to_dense_batch(x3_in.reshape(x3_in.size(0), -1), h.batch3, max_num_nodes=h.dense_mask.size(1))
        x3 = self.manager(x_dense.view(x_dense.size(0), x_dense.size(1), C * 4, 8), h.dense_mask)
        x3 = x3[h.dense_mask]

        x2c = torch.cat([knn_interpolate(x3, h.assign_index_32, h.pos2.size(0)), x2], dim=1)
        x_all = torch.cat([knn_interpolate(x2c, h.assign_index_21, h.pos.size(0)), x1], dim=1)  # [N, 7C, 8]
        inv = grade_norms(x_all).reshape(x_all.size(0), -1)
        return self.head(self.readout_norm(inv))


# =============================================================================
# V3: equivariant about the vertical, full axis invariants
# =============================================================================
BIVECTOR_AROUND = {0: 5, 1: 6, 2: 4}  # component of the plane perpendicular to each axis


def axis_invariants(x: torch.Tensor, axis: int) -> torch.Tensor:
    """[..., C, 8] -> [..., C, 6]: scalar and vertical component with their signs, and
    the magnitudes of the horizontal vector, the two bivector parts and the pseudoscalar.
    Invariant to rotations about ``axis`` and to mirror images that keep it."""
    others = [1 + a for a in range(3) if a != axis]
    around = BIVECTOR_AROUND[axis]
    tilted = [b for b in (4, 5, 6) if b != around]
    return torch.stack([x[..., 0], x[..., 1 + axis], safe_norm(x[..., others]),
                        x[..., around].abs(), safe_norm(x[..., tilted]), x[..., 7].abs()], dim=-1)


def edge_geometry(diff: torch.Tensor, axis: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Unit direction and [distance, vertical offset / distance]."""
    d = safe_norm(diff, keepdim=True, eps=1e-12)
    unit = diff / d
    return unit, torch.cat([d, unit[..., axis:axis + 1]], dim=-1)


class AxisFeedForward(nn.Module):
    """Pointwise block: a geometric product plus a linear path, gated by invariants."""

    def __init__(self, channels: int, axis: int):
        super().__init__()
        self.axis = axis
        self.a, self.b, self.c = (MVLinear(channels, channels) for _ in range(3))
        self.gate = nn.Sequential(nn.Linear(channels * 6, channels), nn.GELU(), nn.Linear(channels, channels * 2))
        self.norm = MVLayerNorm(channels)

    def forward(self, x):
        g = self.gate(axis_invariants(x, self.axis).flatten(-2))
        g1, g2 = g.unsqueeze(-1).chunk(2, dim=-2)
        h = torch.sigmoid(g1) * self.c(gp(self.a(x), self.b(x)))
        s = torch.cat([g2, g2.new_zeros(*g2.shape[:-1], 7)], dim=-1)  # nonlinear scalars
        return self.norm(x + h + s)


class AxisDiracBlock(nn.Module):
    """mean_j [ r^_ij (A x_j - B x_i) w1(r_ij) + (E x_j) w2(r_ij) ], then a feed-forward block."""

    def __init__(self, channels: int, axis: int, radius: float):
        super().__init__()
        self.axis, self.radius = axis, radius
        self.a, self.b, self.e = (MVLinear(channels, channels, bias=False) for _ in range(3))
        self.radial = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, channels * 2))
        self.out = MVLinear(channels, channels)
        self.norm = MVLayerNorm(channels)
        self.ff = AxisFeedForward(channels, axis)

    def forward(self, x, pos, edge_index):
        src, dst = edge_index[0], edge_index[1]
        keep = src != dst
        src, dst = src[keep], dst[keep]
        unit, geo = edge_geometry(pos[src] - pos[dst], self.axis)
        geo = torch.cat([geo[:, :1] / self.radius, geo[:, 1:]], dim=-1)
        w1, w2 = self.radial(geo).unsqueeze(-1).chunk(2, dim=1)
        m = gp(embed_vector(unit).unsqueeze(1), self.a(x)[src] - self.b(x)[dst]) * w1 + self.e(x)[src] * w2
        msg = x.new_zeros(x.shape).index_add_(0, dst, m)
        count = torch.bincount(dst, minlength=x.size(0)).clamp(min=1).to(x.dtype)
        return self.ff(self.norm(x + self.out(msg / count.view(-1, 1, 1))))


class AxisAttention(nn.Module):
    """Single-head attention over the coarsest points of a cylinder; the score also
    sees the relative position (horizontal distance, height difference)."""

    def __init__(self, channels: int, axis: int):
        super().__init__()
        self.axis = axis
        self.q, self.k, self.v = (MVLinear(channels, channels, bias=False) for _ in range(3))
        self.score_net = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))
        self.out = MVLinear(channels, channels)
        self.norm = MVLayerNorm(channels)
        self.ff = AxisFeedForward(channels, axis)

    def forward(self, x, pos, mask):
        inv = axis_invariants(mean_gp_pairwise(self.q(x), self.k(x)), self.axis)
        diff = pos.unsqueeze(1) - pos.unsqueeze(2)
        others = [a for a in range(3) if a != self.axis]
        geo = torch.stack([safe_norm(diff[..., others]), diff[..., self.axis]], dim=-1)
        scores = self.score_net(torch.cat([torch.tanh(inv), geo], dim=-1)).squeeze(-1)
        scores = scores.masked_fill(~mask.unsqueeze(1), -10000.0)
        x = self.norm(x + self.out(torch.einsum("bij,bjck->bick", F.softmax(scores, dim=-1), self.v(x))))
        return self.ff(x)


class CliffordNetV3(nn.Module):
    def __init__(self, base_channels: int, num_part_classes: int, up_axis: str | None = None,
                 r1: float = 0.125, r2: float = 0.375, **_):
        super().__init__()
        if up_axis is None:
            raise ValueError("CliffordNetV3 needs up_axis")
        C, ax = base_channels, AXES[up_axis]
        self.C, self.axis = C, ax
        self.enter = MVLinear(2, C)
        self.level1 = nn.ModuleList([AxisDiracBlock(C, ax, r1) for _ in range(2)])
        self.down1 = MVLinear(C, C * 2)
        self.level2 = nn.ModuleList([AxisDiracBlock(C * 2, ax, r2) for _ in range(3)])
        self.down2 = MVLinear(C * 2, C * 4)
        self.level3 = nn.ModuleList([AxisAttention(C * 4, ax) for _ in range(2)])
        self.up2 = MVLinear(C * 6, C * 2)
        self.dec2 = AxisDiracBlock(C * 2, ax, r2)
        self.up1 = MVLinear(C * 3, C)
        self.dec1 = AxisDiracBlock(C, ax, r1)
        self.readout_norm = nn.LayerNorm(C * 2 * 6)
        self.head = make_head(C * 2 * 6, num_part_classes, "layer")

    def _run(self, block, *args):
        # Recompute activations in the backward pass: edge features dominate the memory.
        if self.training and torch.is_grad_enabled():
            return checkpoint(block, *args, use_reentrant=False)
        return block(*args)

    def forward(self, h: Hierarchy) -> torch.Tensor:
        # Height as a scalar and the up vector; horizontal positions enter only as differences.
        x0 = h.pos.new_zeros(h.pos.size(0), 2, 8)
        x0[:, 0, 0] = h.pos[:, self.axis]
        x0[:, 1, 1 + self.axis] = 1.0
        x1 = self.enter(x0)
        for b in self.level1:
            x1 = self._run(b, x1, h.pos, h.edge_index_1)
        x2 = self.down1(x1[h.fps_idx_1])
        for b in self.level2:
            x2 = self._run(b, x2, h.pos2, h.edge_index_2)
        n3 = h.dense_mask.size(1)
        x3 = self.down2(x2[h.fps_idx_2])
        x3, _ = to_dense_batch(x3.flatten(1), h.batch3, max_num_nodes=n3)
        x3 = x3.view(x3.size(0), n3, self.C * 4, 8)
        pos3, _ = to_dense_batch(h.pos3, h.batch3, max_num_nodes=n3)
        for b in self.level3:
            x3 = self._run(b, x3, pos3, h.dense_mask)
        x3 = x3[h.dense_mask]
        u2 = self.up2(torch.cat([knn_interpolate(x3, h.assign_index_32, h.pos2.size(0)), x2], dim=1))
        u2 = self._run(self.dec2, u2, h.pos2, h.edge_index_2)
        u1 = self.up1(torch.cat([knn_interpolate(u2, h.assign_index_21, h.pos.size(0)), x1], dim=1))
        u1 = self._run(self.dec1, u1, h.pos, h.edge_index_1)
        inv = axis_invariants(torch.cat([u1, x1], dim=1), self.axis).flatten(1)
        return self.head(self.readout_norm(inv))


MODELS = {"v1": CliffordNetV1, "v2": CliffordNetV2, "v3": CliffordNetV3}


def build_model(name: str, base_channels: int, num_classes: int, up_axis: str | None = None,
                head_norm: str = "batch") -> nn.Module:
    return MODELS[name](base_channels=base_channels, num_part_classes=num_classes, up_axis=up_axis,
                        head_norm=head_norm)
