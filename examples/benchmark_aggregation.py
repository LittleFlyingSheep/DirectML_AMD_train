"""Paired benchmark for normalized RBF aggregation, including DirectML synchronization."""
import argparse
import statistics
import time
import torch
from Direct_AMD_train import enable, resolve_device
from Direct_AMD_train.aggregation import rbf_em


def reference(centers, features, iterations):
    def norm(a):
        return a / (torch.norm(a, p=2, dim=-1, keepdim=True) + 1e-9)
    x = norm(features)
    for _ in range(iterations):
        d = (norm(centers)[:, :, None] - x[:, None]).square().sum(-1)
        w = torch.softmax(-0.5 * d / 1.2**2, 1)
        centers = torch.einsum("nkt,ntd->nkd", w / (w.sum(-1, keepdim=True) + 1e-9), features)
    return centers


def compare(device, b, k, t, training, rounds):
    gen = torch.Generator().manual_seed(407)
    a, x, g = [torch.randn(b, m, 256, generator=gen).to(device) for m in (k, t, k)]
    a.requires_grad_(training)
    x.requires_grad_(training)
    times = [[], []]
    for i in range(rounds + 2):
        pair = []
        for j in ((0, 1) if i % 2 else (1, 0)):
            start = time.perf_counter()
            y = (reference, rbf_em)[j](a, x, 5)
            grads = torch.autograd.grad(y, (a, x), g) if training else ()
            pair.append([z.detach().cpu() for z in (y, *grads)])
            if i >= 2:
                times[j].append((time.perf_counter() - start) * 1000)
        for u, v in zip(*pair):
            torch.testing.assert_close(u, v, atol=2e-5, rtol=2e-4)
    old, new = map(statistics.median, times)
    print(f"B={b} K={k} T={t} grad={training} reference={old:.3f}ms "
          f"batched={new:.3f}ms ratio={old/new:.2f}x", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args()
    enable(framework="torch")
    device = resolve_device("dml")
    for b, training in ((32, True), (100, False)):
        for k, t in ((5, 21), (30, 75)):
            compare(device, b, k, t, training, args.rounds)
