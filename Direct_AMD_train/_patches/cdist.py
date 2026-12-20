"""Pairwise L1 distance for DirectML set matching."""
from functools import wraps


def patch_cdist() -> None:
    import torch
    from ._once import already_patched, mark

    if already_patched(torch.cdist):
        return
    original = torch.cdist

    @wraps(original)
    def cdist(x1, x2, p=2.0, compute_mode="use_mm_for_euclid_dist_if_necessary"):
        if (isinstance(x1, torch.Tensor) and isinstance(x2, torch.Tensor)
                and x1.device.type == "privateuseone" and x1.device == x2.device
                and p == 1 and x1.dtype == x2.dtype == torch.float32
                and x1.ndim == x2.ndim == 2 and x1.size(1) == x2.size(1)
                and compute_mode in ("use_mm_for_euclid_dist_if_necessary",
                                     "use_mm_for_euclid_dist", "donot_use_mm_for_euclid_dist")):
            # Limit the temporary [P, R, M] tensor. Transfers preserve autograd.
            if 0 < x1.numel() * x2.size(0) <= 2**23:
                return (x1.unsqueeze(1) - x2.unsqueeze(0)).abs().sum(-1)
            return original(x1.cpu(), x2.cpu(), p, compute_mode).to(x1.device)
        return original(x1, x2, p, compute_mode)

    torch.cdist = mark(cdist)
