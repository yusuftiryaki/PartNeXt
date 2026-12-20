"""Cl(3,0) geometric algebra on 8-component multivectors.

Basis order (shared with the original Triton kernel):
    0: 1   1: e1   2: e2   3: e3   4: e12   5: e23   6: e31   7: e123

The Cayley table is built from blade bitmasks rather than typed by hand, so the
hand-written kernel formulas can be checked against it (tests/test_algebra.py).
"""

from __future__ import annotations

import functools

import torch

# (bitmask, sign) of each basis element relative to the canonical blade with
# ascending indices. e31 = e3 e1 = -e1 e3, so it carries sign -1.
_BASIS = [
    (0b000, 1),  # 1
    (0b001, 1),  # e1
    (0b010, 1),  # e2
    (0b100, 1),  # e3
    (0b011, 1),  # e12
    (0b110, 1),  # e23
    (0b101, -1),  # e31 = -e13
    (0b111, 1),  # e123
]
_MASK_TO_INDEX = {mask: (i, sign) for i, (mask, sign) in enumerate(_BASIS)}

GRADE_OF = (0, 1, 1, 1, 2, 2, 2, 3)
GRADE_SLICES = (slice(0, 1), slice(1, 4), slice(4, 7), slice(7, 8))
REVERSE_SIGNS = (1, 1, 1, 1, -1, -1, -1, -1)


def _reorder_sign(a: int, b: int) -> int:
    """Sign of the product of canonical blades a*b (Euclidean metric)."""
    a >>= 1
    swaps = 0
    while a:
        swaps += bin(a & b).count("1")
        a >>= 1
    return -1 if swaps & 1 else 1


@functools.lru_cache(maxsize=None)
def _cayley_list() -> tuple:
    table = [[[0] * 8 for _ in range(8)] for _ in range(8)]
    for i, (ma, sa) in enumerate(_BASIS):
        for j, (mb, sb) in enumerate(_BASIS):
            # All basis vectors square to +1, so no metric factor.
            k, sk = _MASK_TO_INDEX[ma ^ mb]
            table[i][j][k] = sa * sb * _reorder_sign(ma, mb) * sk
    return tuple(tuple(tuple(r) for r in row) for row in table)


def cayley_table(device=None, dtype=torch.float32) -> torch.Tensor:
    """T[i, j, k]: e_i e_j = sum_k T[i, j, k] e_k."""
    return torch.tensor(_cayley_list(), device=device, dtype=dtype)


@functools.lru_cache(maxsize=None)
def _cached_table(device: str, dtype: torch.dtype) -> torch.Tensor:
    return cayley_table(device=device, dtype=dtype)


def table_for(x: torch.Tensor) -> torch.Tensor:
    return _cached_table(str(x.device), x.dtype)


def reverse(x: torch.Tensor) -> torch.Tensor:
    return x * x.new_tensor(REVERSE_SIGNS)


def gp_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Geometric product with broadcasting, pure PyTorch (any device, autograd)."""
    a, b = torch.broadcast_tensors(a, b)
    t = table_for(a).reshape(64, 8)
    outer = (a.unsqueeze(-1) * b.unsqueeze(-2)).reshape(*a.shape[:-1], 64)
    return outer @ t


def gp_formula(a: torch.Tensor, b: torch.Tensor, legacy: bool = False) -> torch.Tensor:
    """The hand-written formulas of the Triton kernel, in PyTorch.

    Lets the tests check the kernel's algebra on a CPU. ``legacy=True`` gives
    the original notebook kernel, which had four wrong signs (e12*e123 and
    e123*e1, e123*e2, e123*e3) and so was neither associative nor rotation
    equivariant. ``gp_formula_legacy`` is that variant.
    """
    a, b = torch.broadcast_tensors(a, b)
    a0, a1, a2, a3, a4, a5, a6, a7 = a.unbind(-1)
    b0, b1, b2, b3, b4, b5, b6, b7 = b.unbind(-1)
    sl = 1.0 if legacy else -1.0
    return torch.stack(
        [
            a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3 - a4 * b4 - a5 * b5 - a6 * b6 - a7 * b7,
            a0 * b1 + a1 * b0 - a2 * b4 + a3 * b6 + a4 * b2 - a5 * b7 - a6 * b3 - a7 * b5,
            a0 * b2 + a1 * b4 + a2 * b0 - a3 * b5 - a4 * b1 + a5 * b3 - a6 * b7 - a7 * b6,
            a0 * b3 - a1 * b6 + a2 * b5 + a3 * b0 + sl * a4 * b7 - a5 * b2 + a6 * b1 - a7 * b4,
            a0 * b4 + a1 * b2 - a2 * b1 + a3 * b7 + a4 * b0 - a5 * b6 + a6 * b5 - sl * a7 * b3,
            a0 * b5 + a1 * b7 + a2 * b3 - a3 * b2 + a4 * b6 + a5 * b0 - a6 * b4 - sl * a7 * b1,
            a0 * b6 - a1 * b3 + a2 * b7 + a3 * b1 - a4 * b5 + a5 * b4 + a6 * b0 - sl * a7 * b2,
            a0 * b7 + a1 * b5 + a2 * b6 + a3 * b4 + a4 * b3 + a5 * b1 + a6 * b2 + a7 * b0,
        ],
        dim=-1,
    )


def gp_formula_legacy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return gp_formula(a, b, legacy=True)


# -----------------------------------------------------------------------------
# Triton kernel (CUDA only). Accumulates in fp32 whatever the input dtype.
# -----------------------------------------------------------------------------
try:  # pragma: no cover - exercised on GPU only
    import triton
    import triton.language as tl

    @triton.jit
    def _gp_kernel(a_ptr, b_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        in_dtype = a_ptr.dtype.element_ty
        a0 = tl.load(a_ptr + offs * 8 + 0, mask=mask, other=0.0).to(tl.float32)
        a1 = tl.load(a_ptr + offs * 8 + 1, mask=mask, other=0.0).to(tl.float32)
        a2 = tl.load(a_ptr + offs * 8 + 2, mask=mask, other=0.0).to(tl.float32)
        a3 = tl.load(a_ptr + offs * 8 + 3, mask=mask, other=0.0).to(tl.float32)
        a4 = tl.load(a_ptr + offs * 8 + 4, mask=mask, other=0.0).to(tl.float32)
        a5 = tl.load(a_ptr + offs * 8 + 5, mask=mask, other=0.0).to(tl.float32)
        a6 = tl.load(a_ptr + offs * 8 + 6, mask=mask, other=0.0).to(tl.float32)
        a7 = tl.load(a_ptr + offs * 8 + 7, mask=mask, other=0.0).to(tl.float32)
        b0 = tl.load(b_ptr + offs * 8 + 0, mask=mask, other=0.0).to(tl.float32)
        b1 = tl.load(b_ptr + offs * 8 + 1, mask=mask, other=0.0).to(tl.float32)
        b2 = tl.load(b_ptr + offs * 8 + 2, mask=mask, other=0.0).to(tl.float32)
        b3 = tl.load(b_ptr + offs * 8 + 3, mask=mask, other=0.0).to(tl.float32)
        b4 = tl.load(b_ptr + offs * 8 + 4, mask=mask, other=0.0).to(tl.float32)
        b5 = tl.load(b_ptr + offs * 8 + 5, mask=mask, other=0.0).to(tl.float32)
        b6 = tl.load(b_ptr + offs * 8 + 6, mask=mask, other=0.0).to(tl.float32)
        b7 = tl.load(b_ptr + offs * 8 + 7, mask=mask, other=0.0).to(tl.float32)
        r0 = a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3 - a4 * b4 - a5 * b5 - a6 * b6 - a7 * b7
        r1 = a0 * b1 + a1 * b0 - a2 * b4 + a3 * b6 + a4 * b2 - a5 * b7 - a6 * b3 - a7 * b5
        r2 = a0 * b2 + a1 * b4 + a2 * b0 - a3 * b5 - a4 * b1 + a5 * b3 - a6 * b7 - a7 * b6
        # r3..r6: four signs differ from the original notebook kernel, which had
        # e12*e123 and e123*e{1,2,3} wrong (see gp_formula_legacy).
        r3 = a0 * b3 - a1 * b6 + a2 * b5 + a3 * b0 - a4 * b7 - a5 * b2 + a6 * b1 - a7 * b4
        r4 = a0 * b4 + a1 * b2 - a2 * b1 + a3 * b7 + a4 * b0 - a5 * b6 + a6 * b5 + a7 * b3
        r5 = a0 * b5 + a1 * b7 + a2 * b3 - a3 * b2 + a4 * b6 + a5 * b0 - a6 * b4 + a7 * b1
        r6 = a0 * b6 - a1 * b3 + a2 * b7 + a3 * b1 - a4 * b5 + a5 * b4 + a6 * b0 + a7 * b2
        r7 = a0 * b7 + a1 * b5 + a2 * b6 + a3 * b4 + a4 * b3 + a5 * b1 + a6 * b2 + a7 * b0
        tl.store(out_ptr + offs * 8 + 0, r0.to(in_dtype), mask=mask)
        tl.store(out_ptr + offs * 8 + 1, r1.to(in_dtype), mask=mask)
        tl.store(out_ptr + offs * 8 + 2, r2.to(in_dtype), mask=mask)
        tl.store(out_ptr + offs * 8 + 3, r3.to(in_dtype), mask=mask)
        tl.store(out_ptr + offs * 8 + 4, r4.to(in_dtype), mask=mask)
        tl.store(out_ptr + offs * 8 + 5, r5.to(in_dtype), mask=mask)
        tl.store(out_ptr + offs * 8 + 6, r6.to(in_dtype), mask=mask)
        tl.store(out_ptr + offs * 8 + 7, r7.to(in_dtype), mask=mask)

    def _gp_triton_raw(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a = a.contiguous()
        b = b.contiguous()
        out = torch.empty_like(a)
        n = a.numel() // 8
        if n:
            grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)  # noqa: E731
            _gp_kernel[grid](a, b, out, n, BLOCK_SIZE=1024)
        return out

    class _GPTriton(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, b):
            ctx.save_for_backward(a, b)
            return _gp_triton_raw(a, b)

        @staticmethod
        def backward(ctx, g):
            # For c = a b in Cl(3,0) the coefficient inner product equals <A B~>_0,
            # so dL/da = g b~ and dL/db = a~ g (checked by gradcheck in the tests).
            a, b = ctx.saved_tensors
            g = g.contiguous()
            ga = _gp_triton_raw(g, reverse(b)) if ctx.needs_input_grad[0] else None
            gb = _gp_triton_raw(reverse(a), g) if ctx.needs_input_grad[1] else None
            return ga, gb

    HAS_TRITON = True
except Exception:  # noqa: BLE001 - triton missing or unusable on this machine
    HAS_TRITON = False

_USE_TRITON = True


def set_use_triton(flag: bool) -> None:
    global _USE_TRITON
    _USE_TRITON = flag


@torch.compiler.disable
def _gp_triton(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = torch.broadcast_tensors(a, b)
    return _GPTriton.apply(a, b)


def gp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Geometric product: Triton on CUDA when available, PyTorch otherwise."""
    if _USE_TRITON and HAS_TRITON and a.is_cuda:
        return _gp_triton(a, b)
    return gp_torch(a, b)


def mean_gp_pairwise(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """P[b, i, j] = mean_c q[b, i, c] * k[b, j, c] (geometric product).

    q, k: [B, N, C, 8] -> [B, N, N, 8]. Same value as materialising the
    [B, N, N, C, 8] product and averaging over C, but with memory O(B N C 64 + B N^2 8).
    """
    B, N, C, _ = q.shape
    t = table_for(q)  # [8(m), 8(n), 8(k)]
    qt = torch.einsum("bicm,mnk->bkicn", q, t).reshape(B, 8, N, C * 8)
    kk = k.reshape(B, 1, N, C * 8)
    p = qt @ kk.transpose(-1, -2)  # [B, 8, N, N]
    return p.permute(0, 2, 3, 1) / C


def grade_norms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Rotation invariants per multivector: [scalar, |vector|, |bivector|, pseudoscalar].

    The scalar and pseudoscalar parts are invariant under proper rotations; the
    norms of the vector and bivector parts as well. Output [..., 4].
    """
    x32 = x.float()
    s = x32[..., 0:1]
    v = torch.sqrt((x32[..., 1:4] ** 2).sum(-1, keepdim=True) + eps)
    bv = torch.sqrt((x32[..., 4:7] ** 2).sum(-1, keepdim=True) + eps)
    p = x32[..., 7:8]
    return torch.cat([s, v, bv, p], dim=-1).to(x.dtype)


def embed_vector(v: torch.Tensor) -> torch.Tensor:
    """[..., 3] -> [..., 8] with the vector in the grade-1 slots."""
    return torch.nn.functional.pad(v, (1, 4))


def rotate(x: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    """Apply a proper rotation matrix (3x3) to multivectors [..., 8].

    Vectors rotate with R; bivectors rotate as their dual (axial) vectors.
    e23 <-> e1, e31 <-> e2, e12 <-> e3.
    """
    out = x.clone()
    out[..., 1:4] = x[..., 1:4] @ rot.T
    axial = torch.stack([x[..., 5], x[..., 6], x[..., 4]], dim=-1) @ rot.T
    out[..., 5] = axial[..., 0]
    out[..., 6] = axial[..., 1]
    out[..., 4] = axial[..., 2]
    return out
