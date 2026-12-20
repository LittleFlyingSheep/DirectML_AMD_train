"""Numerical and state checks for the DirectML training fast paths."""
import copy
import pytest
import torch
from Direct_AMD_train.optim import PackedAdamW

try:
    import torch_directml
    from Direct_AMD_train import enable
    enable(framework="torch", verbose=False)
    DML = torch_directml.device()
except (ImportError, RuntimeError):
    DML = None

gpu = pytest.mark.skipif(DML is None, reason="Requires DirectML")


@gpu
@pytest.mark.parametrize("shape,affine,dx", [
    ((8, 33), "none", True), ((3, 5, 256), "weight", False),
    ((2, 3, 4, 64), "bias", True), ((4, 5, 32), "bias", False),
    ((20, 128), "both", True), ((3, 5, 5378), "both", False),
])
def test_layer_norm_affine(shape, affine, dx):
    gen = torch.Generator().manual_seed(103)
    x, g = [torch.randn(shape, generator=gen) for _ in range(2)]
    w, b = [torch.randn(shape[-1], generator=gen) for _ in range(2)]
    w[::3] = 0  # normalization cannot be reconstructed by dividing by weight

    def run(dev):
        a = x.to(dev).detach().requires_grad_(dx)
        weight = w.to(dev).detach().requires_grad_() if affine in ("both", "weight") else None
        bias = b.to(dev).detach().requires_grad_() if affine in ("both", "bias") else None
        args = [p for p in (a, weight, bias) if p is not None and p.requires_grad]
        y = torch.nn.functional.layer_norm(a, shape[-1:], weight, bias, eps=1e-4)
        grad = torch.autograd.grad(y, args, g.to(dev))
        return [t.detach().cpu() for t in (y, *grad)]

    for actual, ref in zip(run(DML), run("cpu")):
        torch.testing.assert_close(actual, ref, rtol=1e-4, atol=1e-4)


@gpu
def test_layer_norm_constant_and_strided():
    for x in (torch.full((3, 64), 2.), torch.randn(3, 2, 128)):
        def run(device):
            a = x.to(device).detach().requires_grad_()
            z = a if a.ndim == 2 else a.transpose(0, 1)[..., ::2]
            y = torch.nn.functional.layer_norm(z, (64,))
            y.square().sum().backward()
            return y.detach().cpu(), a.grad.cpu()
        for actual, ref in zip(run(DML), run("cpu")):
            torch.testing.assert_close(actual, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", ["cpu","dml"])
def test_packed_adamw_resume_and_skip(backend):
    if backend=="dml" and DML is None:
        pytest.skip("Requires DirectML")
    device = DML if backend=="dml" else "cpu"
    gen = torch.Generator().manual_seed(87)
    xs = [torch.nn.Parameter(torch.randn(i+1, 33, generator=gen).to(device)) for i in range(10)]
    ys = [torch.nn.Parameter(p.detach().clone()) for p in xs]
    opts = dict(lr=.003, weight_decay=.012, betas=(.92,.995), foreach=False)
    ref = torch.optim.AdamW(xs, **opts)
    opt = PackedAdamW(ys, **opts)
    for step in range(6):
        if step == 2:
            opt = PackedAdamW(ys, **opts)
            opt.load_state_dict(copy.deepcopy(ref.state_dict()))
        if step == 3:
            for o in (ref, opt):
                o.param_groups[0]["lr"] *= .1
            with torch.no_grad():
                for p in (xs[-1], ys[-1]):
                    p.add_(.5)
        for j,(x,y) in enumerate(zip(xs,ys)):
            if step == 4 and j == 2:
                x.grad = y.grad = None
            else:
                x.grad = torch.randn(x.shape, generator=gen).to(device)
                y.grad = x.grad.clone()
        ref.step()
        opt.step()
        for x,y in zip(xs,ys):
            torch.testing.assert_close(x.detach().cpu(),y.detach().cpu(),rtol=0,atol=0)
            for k,t in ref.state[x].items():
                torch.testing.assert_close(t.cpu(),opt.state[y][k].cpu(),rtol=0,atol=0)
