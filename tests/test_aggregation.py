import pytest
import torch
from Direct_AMD_train.aggregation import rbf_em

# Register PrivateUse1 before even the CPU tests initialize PyTorch's engine.
try:
    import torch_directml as dml
except ImportError:
    dml = None


def reference(mu, x, n):
    def norm(a):
        return a / (torch.norm(a, p=2, dim=-1, keepdim=True) + 1e-9)
    for _ in range(n):
        d = (norm(mu)[:, :, None] - norm(x)[:, None]).square().sum(-1)
        w = torch.softmax(-0.5 * d / 1.2**2, 1)
        mu = torch.einsum("nkt,ntd->nkd", w / (w.sum(-1, keepdim=True) + 1e-9), x)
    return mu


@pytest.mark.parametrize("device", ["cpu", "dml"])
@pytest.mark.parametrize("k,t,d,n", [(1, 1, 8, 0), (5, 21, 256, 5), (30, 75, 256, 5), (4, 8, 33, 1)])
def test_forward_and_backward(device, k, t, d, n):
    if device == "dml":
        if dml is None or not dml.device_count():
            pytest.skip("No DML device")
        from Direct_AMD_train import enable
        enable(framework="torch", verbose=False)
        device = dml.device()
    gen = torch.Generator().manual_seed(814)
    a, x, g = [torch.randn(2, m, d, generator=gen) for m in (k, t, k)]

    def run(fn, dev):
        c = a.to(dev).requires_grad_()
        y = x.transpose(0, 1).contiguous().to(dev).transpose(0, 1).requires_grad_()
        out = fn(c, y, n)
        grads = torch.autograd.grad(out, (c, y) if n else (c,), g.to(dev))
        return [v.detach().cpu() for v in (out, *grads)]

    for actual, expected in zip(run(rbf_em, device), run(reference, "cpu")):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)


def test_zero_rows_and_inputs():
    x = torch.tensor([[[1., 2.], [0., 0.], [1., 2.]]])
    mu = torch.tensor([[[0., 0.], [1., 2.], [1., 2.]]])
    torch.testing.assert_close(rbf_em(mu, x, 1), reference(mu, x, 1))
    assert rbf_em(mu, x, 0) is mu
    with pytest.raises(ValueError):
        rbf_em(mu, x[:, :, :1], 1)
    with pytest.raises(ValueError):
        rbf_em(mu, x, -1)
    with pytest.raises(TypeError):
        rbf_em(mu.half(), x.half(), 1)


def test_scalar_row_slice_offsets():
    if dml is None or not dml.device_count():
        pytest.skip("No DML device")
    from Direct_AMD_train import enable
    enable(framework="torch", verbose=False)
    a = torch.zeros(32, 75)
    b = a.to(dml.device())
    for i in range(32):
        left = i * 7 % 65
        for x in (a, b):
            x[i, left:left + 10] = 1
            x[i, left:left] = 9.
    for x in (a, b):
        x[-2, -7:] = -0.25
        x[1, 42:12] = 2
        x[0, :2] = True
    torch.testing.assert_close(a, b.cpu(), atol=0, rtol=0)
