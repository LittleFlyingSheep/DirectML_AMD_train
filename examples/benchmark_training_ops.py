"""Paired FP32 training benchmarks on a single DirectML device."""
import argparse
import statistics
import time

import torch
import torch.nn.functional as F
import torch_directml

from Direct_AMD_train import enable


def reference(x, shape, weight, bias):
    centered = x - x.mean(dim=-1, keepdim=True)
    y = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + 1e-5)
    return y * weight + bias


def bench(shape, train_input, device, rounds, inner):
    d = shape[-1]
    x = torch.randn(shape).to(device).requires_grad_(train_input)
    w = torch.randn(d).to(device).requires_grad_()
    b = torch.randn(d).to(device).requires_grad_()
    g = torch.randn(shape).to(device)
    params = (x, w, b) if train_input else (w, b)

    def step(fn):
        out = fn(x, (d,), w, b)
        return out, *torch.autograd.grad(out, params, g)

    old, new = reference, F.layer_norm
    for a, z in zip(step(old), step(new)):
        torch.testing.assert_close(z.cpu(), a.cpu(), rtol=3e-4, atol=5e-4)

    def timed(fn):
        start = time.perf_counter()
        for _ in range(inner):
            outputs = step(fn)
        # Synchronize all output dependencies, including the input gradient.
        torch.stack([v.detach().reshape(-1)[0] for v in outputs]).cpu()
        return (time.perf_counter()-start)*1000/inner

    for fn in (old, new):
        timed(fn)
    samples = {old: [], new: []}
    for i in range(rounds):
        for fn in ((old, new) if i%2 == 0 else (new, old)):
            samples[fn].append(timed(fn))
    before, after = (statistics.median(samples[f]) for f in (old, new))
    print(f"LayerNorm {shape} dx={train_input}: {before:.3f} -> {after:.3f} ms, {before/after:.2f}x",flush=True)


def bench_optimizer(device, rounds):
    from Direct_AMD_train.optim import PackedAdamW
    dims = [(256, 256), (256,), (256, 256), (256,)] * 64
    xs = [torch.nn.Parameter(torch.randn(shape).to(device)) for shape in dims]
    ys = [torch.nn.Parameter(p.detach().clone()) for p in xs]
    for p,q in zip(xs,ys):
        p.grad = torch.randn(p.shape).to(device)
        q.grad = p.grad.clone()
    old = torch.optim.AdamW(xs, lr=1e-4, foreach=False)
    new = PackedAdamW(ys, lr=1e-4, foreach=False)

    def timed(opt):
        start = time.perf_counter()
        opt.step()
        last = opt.param_groups[0]["params"][-1]
        opt.state[last]["exp_avg_sq"].cpu()
        return (time.perf_counter()-start)*1000

    for opt in (old, new):
        timed(opt)
        timed(opt)
    samples = {old: [], new: []}
    for i in range(rounds):
        for opt in ((old,new) if i%2 == 0 else (new,old)):
            samples[opt].append(timed(opt))
    for p,q in zip(xs,ys):
        torch.testing.assert_close(p.cpu(),q.cpu(),rtol=0,atol=0)
        for k,v in old.state[p].items():
            torch.testing.assert_close(v.cpu(),new.state[q][k].cpu(),rtol=0,atol=0)
    before, after = (statistics.median(samples[f]) for f in (old,new))
    print(f"AdamW {len(xs)} tensors: {before:.3f} -> {after:.3f} ms, {before/after:.2f}x")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--rounds", type=int, default=10)
    args.add_argument("--inner", type=int, default=6)
    cfg=args.parse_args()
    torch.manual_seed(1234)
    torch.set_num_threads(3)
    enable(framework="torch")
    dev = torch_directml.device()
    print(torch.__version__,torch_directml.device_name(dev.index or 0),cfg)
    for shape, dx in [((32,75,256),True),((128,75,256),True),
                      ((32,75,2818),False),((32,75,5378),False),
                      ((128,75,5378),False)]:
        bench(shape,dx,dev,cfg.rounds,cfg.inner)
    bench_optimizer(dev,cfg.rounds)
