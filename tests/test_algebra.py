import math

import torch

from clifford_seg.algebra import (cayley_table, gp_formula, gp_formula_legacy, gp_torch, grade_norms,
                                  mean_gp_pairwise, reverse, rotate)

D = torch.float64


def rand(*shape, seed=0):
    return torch.randn(*shape, 8, dtype=D, generator=torch.Generator().manual_seed(seed))


def axis_rotation(axis, th):
    axis = torch.tensor(axis, dtype=D)
    axis = axis / axis.norm()
    k = torch.tensor([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=D)
    return torch.eye(3, dtype=D) + math.sin(th) * k + (1 - math.cos(th)) * k @ k, axis


def test_basis_squares_and_known_products():
    e = torch.eye(8, dtype=D)
    sq = [gp_torch(e[i], e[i])[0].item() for i in range(8)]
    assert sq == [1, 1, 1, 1, -1, -1, -1, -1]
    assert torch.equal(gp_torch(e[1], e[2]), e[4])  # e1 e2 = e12
    assert torch.equal(gp_torch(e[2], e[3]), e[5])  # e2 e3 = e23
    assert torch.equal(gp_torch(e[3], e[1]), e[6])  # e3 e1 = e31
    assert torch.equal(gp_torch(e[7], e[1]), e[5])  # e123 e1 = e23
    assert torch.equal(gp_torch(e[4], e[7]), -e[3])  # e12 e123 = -e3
    # The pseudoscalar commutes with everything in Cl(3,0).
    for i in range(8):
        assert torch.equal(gp_torch(e[7], e[i]), gp_torch(e[i], e[7]))


def test_associative():
    a, b, c = rand(500, seed=1), rand(500, seed=2), rand(500, seed=3)
    assert torch.allclose(gp_torch(gp_torch(a, b), c), gp_torch(a, gp_torch(b, c)), atol=1e-10)


def test_kernel_formulas_match_table():
    a, b = rand(500, seed=4), rand(500, seed=5)
    assert torch.allclose(gp_formula(a, b), gp_torch(a, b), atol=1e-12)


def test_notebook_kernel_was_wrong():
    """Documents the bug: the notebook kernel had four wrong signs."""
    a, b, c = rand(200, seed=6), rand(200, seed=7), rand(200, seed=8)
    assert not torch.allclose(gp_formula_legacy(a, b), gp_torch(a, b))
    assoc = (gp_formula_legacy(gp_formula_legacy(a, b), c) - gp_formula_legacy(a, gp_formula_legacy(b, c))).abs().max()
    assert assoc > 1.0
    e = torch.eye(8, dtype=D)
    assert torch.equal(gp_formula_legacy(e[7], e[1]), -e[5])  # should be +e23


def test_rotate_matches_rotor_sandwich():
    rot, axis = axis_rotation([0.3, -0.5, 0.8], 0.7)
    bivector = torch.zeros(8, dtype=D)
    bivector[5], bivector[6], bivector[4] = axis  # dual of the axis
    rotor = -math.sin(0.35) * bivector
    rotor[0] = math.cos(0.35)
    x = rand(100, seed=9)
    assert torch.allclose(gp_torch(gp_torch(rotor, x), reverse(rotor)), rotate(x, rot), atol=1e-12)


def test_product_is_equivariant():
    rot, _ = axis_rotation([1.0, 2.0, -0.5], 1.3)
    a, b = rand(300, seed=10), rand(300, seed=11)
    assert torch.allclose(rotate(gp_torch(a, b), rot), gp_torch(rotate(a, rot), rotate(b, rot)), atol=1e-12)
    assert torch.allclose(grade_norms(rotate(a, rot)), grade_norms(a), atol=1e-10)


def test_reversion_gradient_rule():
    """The Triton backward uses dL/da = g b~, dL/db = a~ g; check it against autograd."""
    a, b, g = rand(50, seed=12).requires_grad_(), rand(50, seed=13).requires_grad_(), rand(50, seed=14)
    (gp_torch(a, b) * g).sum().backward()
    assert torch.allclose(a.grad, gp_torch(g, reverse(b.detach())), atol=1e-12)
    assert torch.allclose(b.grad, gp_torch(reverse(a.detach()), g), atol=1e-12)


def test_notebook_backward_was_not_the_gradient_of_its_forward():
    a, b, g = rand(50, seed=15).requires_grad_(), rand(50, seed=16), rand(50, seed=17)
    (gp_formula_legacy(a, b) * g).sum().backward()
    assert not torch.allclose(a.grad, gp_formula_legacy(g, reverse(b)), atol=1e-6)


def test_mean_gp_pairwise_matches_naive():
    q, k = rand(2, 7, 5, seed=18), rand(2, 7, 5, seed=19)
    naive = gp_torch(q.unsqueeze(2), k.unsqueeze(1)).mean(dim=3)
    assert torch.allclose(mean_gp_pairwise(q, k), naive, atol=1e-12)


def test_table_entries_are_signed_permutations():
    t = cayley_table(dtype=D)
    assert torch.equal(t.abs().sum(-1), torch.ones(8, 8, dtype=D))
