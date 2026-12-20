"""GPU checks: the Triton kernel against the PyTorch product, forward and backward."""

import json

import torch

from . import algebra


def main():
    assert torch.cuda.is_available(), "no CUDA"
    assert algebra.HAS_TRITON, "triton not importable"
    dev = "cuda"
    res = {}
    for dtype in (torch.float32, torch.float16):
        a = torch.randn(4096, 32, 8, device=dev, dtype=dtype, requires_grad=True)
        b = torch.randn(4096, 1, 8, device=dev, dtype=dtype, requires_grad=True)
        out_t = algebra.gp(a, b)
        out_r = algebra.gp_torch(a.float(), b.float())
        g = torch.randn_like(out_r)
        ga_t, gb_t = torch.autograd.grad((out_t.float() * g).sum(), (a, b))
        ga_r, gb_r = torch.autograd.grad((out_r * g).sum(), (a, b))
        res[str(dtype)] = {
            "forward_max_err": (out_t.float() - out_r).abs().max().item(),
            "grad_a_max_err": (ga_t.float() - ga_r.float()).abs().max().item(),
            "grad_b_rel_err": ((gb_t.float() - gb_r.float()).abs().max() / gb_r.float().abs().max()).item(),
        }
    print(json.dumps(res, indent=1))
    assert res["torch.float32"]["forward_max_err"] < 1e-4
    assert res["torch.float32"]["grad_a_max_err"] < 1e-4
    print("gpu_check OK")


if __name__ == "__main__":
    main()
