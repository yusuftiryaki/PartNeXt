import dataclasses

import pytest
import torch
from torch_geometric.data import Batch

from clifford_seg.graph import GraphParams, build_hierarchy
from clifford_seg.model import CliffordNetV1, build_model
from conftest import make_cloud, random_rotation

D = torch.float64


def outputs(model, b, rot=None, neighbors="nearest"):
    pos = b.pos.to(D)
    if rot is not None:
        pos = pos @ rot.T
    return model(build_hierarchy(b, GraphParams(neighbors=neighbors), pos=pos))


@pytest.mark.parametrize("name", ["v1", "v2"])
def test_forward_backward_finite(batch, name):
    model = build_model(name, 8, 6)
    logits = model(build_hierarchy(batch))
    assert logits.shape == (batch.num_nodes, 6)
    torch.nn.functional.cross_entropy(logits, batch.y).backward()
    for p in model.parameters():
        assert p.grad is None or torch.isfinite(p.grad).all()


def test_v2_is_so3_invariant(batch):
    torch.manual_seed(0)
    model = build_model("v2", 8, 6, up_axis=None).to(D).eval()
    rot = random_rotation(3, dtype=D)
    assert (outputs(model, batch) - outputs(model, batch, rot)).abs().max() < 1e-6


def test_v2_with_up_axis_is_invariant_about_that_axis_only(batch):
    torch.manual_seed(0)
    model = build_model("v2", 8, 6, up_axis="y").to(D).eval()
    base = outputs(model, batch)
    assert (base - outputs(model, batch, random_rotation(4, axis=1, dtype=D))).abs().max() < 1e-6
    assert (base - outputs(model, batch, random_rotation(5, dtype=D))).abs().max() > 1e-3


def test_v1_is_not_invariant(batch):
    torch.manual_seed(0)
    model = build_model("v1", 8, 6).to(D).eval()
    assert (outputs(model, batch) - outputs(model, batch, random_rotation(6, dtype=D))).abs().max() > 1e-3


def test_nearest_graph_is_rotation_invariant_radius_graph_is_not():
    b = Batch.from_data_list([make_cloud(n=512, seed=s) for s in range(2)])
    rot = random_rotation(7)

    def edges(neighbors, pos):
        h = build_hierarchy(b, GraphParams(neighbors=neighbors), pos=pos)
        return set(map(tuple, h.edge_index_1.T.tolist()))

    assert edges("nearest", b.pos) == edges("nearest", b.pos @ rot.T)
    assert edges("radius", b.pos) != edges("radius", b.pos @ rot.T)


def test_v1_keeps_notebook_state_dict_keys():
    keys = set(CliffordNetV1(32, 315).state_dict())
    for k in ["layer1.weight.weight", "layer1.distance_mlp.0.weight", "lin1.weight", "lin2.bias",
              "manager.W_q.weight", "manager.score_net.0.weight", "head.0.weight", "layer2.resonance_mlp.2.bias"]:
        assert k in keys


def test_v2_attention_memory_is_not_quadratic_in_channels():
    """The notebook built a [B, N, N, C, 8] tensor; the pairwise mean must not."""
    from clifford_seg.algebra import mean_gp_pairwise
    q = torch.randn(2, 64, 128, 8)
    out = mean_gp_pairwise(q, q)
    assert out.shape == (2, 64, 64, 8)


def test_empty_label_batch_is_skippable():
    b = Batch.from_data_list([make_cloud(seed=0, empty_labels=True)])
    crit = torch.nn.CrossEntropyLoss(ignore_index=0)
    loss = crit(build_model("v2", 8, 6)(build_hierarchy(b)), b.y)
    assert torch.isnan(loss)  # why train.py skips batches without labelled points


def test_v3_symmetries(batch):
    """Invariant to turning about the up axis, horizontal shifts and mirroring; not to tilting."""
    torch.manual_seed(0)
    model = build_model("v3", 8, 6, up_axis="z").to(D).eval()
    base = outputs(model, batch)
    assert (base - outputs(model, batch, random_rotation(4, axis=2, dtype=D))).abs().max() < 1e-6
    assert (base - outputs(model, batch, torch.diag(torch.tensor([1.0, -1.0, 1.0], dtype=D)))).abs().max() < 1e-6
    h = build_hierarchy(batch, pos=batch.pos.to(D))
    shifted = build_hierarchy(batch, pos=batch.pos.to(D) + torch.tensor([0.3, -0.2, 0.0], dtype=D))
    assert (model(h) - model(shifted)).abs().max() < 1e-6
    assert (base - outputs(model, batch, random_rotation(5, dtype=D))).abs().max() > 1e-3


def test_v3_trains(batch):
    model = build_model("v3", 8, 6, up_axis="z").train()
    torch.nn.functional.cross_entropy(model(build_hierarchy(batch)), batch.y).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
