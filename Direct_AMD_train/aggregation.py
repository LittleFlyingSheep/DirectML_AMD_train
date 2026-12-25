"""Opt-in PyTorch operators for batched feature aggregation on DirectML."""
import torch


def rbf_em(centers, features, iterations, *, sigma=1.2, eps=1e-9):
    """Refine [B,K,D] centers from [B,T,D] features using normalized RBF weights.

    Both inputs are FP32 or FP64. Normalize by the L2 norm plus eps, softmax
    over K, then normalize over T and average the unnormalized features.
    Computation is differentiable and does not allocate a [B,K,T,D] buffer.
    Like other GEMM distance formulas, rounding can affect near-tied scores.
    """
    if centers.ndim != 3 or features.ndim != 3 or centers.shape[::2] != features.shape[::2]:
        raise ValueError("Expected [B,K,D] and [B,T,D] with matching batch and channels")
    if centers.device != features.device or centers.dtype != features.dtype:
        raise ValueError("Inputs must share a device and dtype")
    if centers.dtype not in (torch.float32, torch.float64):
        raise TypeError("Expected float32 or float64")
    if not isinstance(iterations, int) or iterations < 0 or not sigma > 0 or not eps > 0:
        raise ValueError("Expected nonnegative integer iterations and positive sigma, eps")
    if iterations == 0:
        return centers

    def normalize(x):
        return x / (torch.norm(x, p=2, dim=-1, keepdim=True) + eps)

    x = normalize(features)
    xt = x.transpose(1, 2)
    x2 = x.square().sum(-1).unsqueeze(1)
    for _ in range(iterations):
        mu = normalize(centers)
        # Keep both norm terms, including for zero rows and very small vectors.
        d2 = mu.square().sum(-1, keepdim=True) + x2 - 2 * torch.bmm(mu, xt)
        weights = torch.softmax(-0.5 * d2 / (sigma ** 2), dim=1)
        centers = torch.bmm(weights / (weights.sum(-1, keepdim=True) + eps), features)
    return centers
