import json

import torch

from clifford_seg.data import _leaves, build_label_map, category_of
from clifford_seg.train import leaf_instance_miou, shape_miou

GLASSES = [{"name": "Glasses", "refNodeId": 0, "children": [
    {"name": "Frame", "refNodeId": 1, "children": [
        {"name": "Lens", "refNodeId": 8, "maskId": 0}, {"name": "Temple", "refNodeId": 9, "maskId": 1}]},
    {"name": "Other", "refNodeId": -1, "maskId": 2}]}]
TABLE = [{"name": "Table", "refNodeId": 0, "children": [
    {"name": "Leg", "refNodeId": 8, "maskId": 0}, {"name": "Top", "refNodeId": 10, "maskId": 1}]}]


def test_same_ref_id_in_two_categories_gives_two_classes():
    lm = build_label_map([{"hierarchyList": json.dumps(GLASSES)}, {"hierarchyList": TABLE}])
    keys = [(c["category"], c["ref"]) for c in lm["classes"]]
    assert ("Glasses", 8) in keys and ("Table", 8) in keys
    assert all(r > 0 for _, r in keys)  # "Other" (-1) and roots are unlabelled
    assert lm["categories"] == ["Glasses", "Table"]


def test_leaves_and_category():
    assert category_of(GLASSES) == "Glasses"
    assert [(m, r) for m, r, _ in _leaves(GLASSES[0])] == [(0, 8), (1, 9), (2, -1)]


def test_leaf_instance_miou_penalises_merged_repeats():
    inst = torch.tensor([1, 1, 2, 2, 3, 3])  # two legs and a top
    assert leaf_instance_miou(torch.tensor([5, 5, 6, 6, 7, 7]), inst) == 1.0
    # One "leg" class for both legs: each leg gets IoU 2/4.
    assert abs(leaf_instance_miou(torch.tensor([5, 5, 5, 5, 7, 7]), inst) - (0.5 + 0.5 + 1) / 3) < 1e-9


def test_shape_miou_ignores_unlabelled():
    assert shape_miou(torch.tensor([1, 1, 2, 2]), torch.tensor([0, 1, 2, 2])) == (0.5 + 1.0) / 2
