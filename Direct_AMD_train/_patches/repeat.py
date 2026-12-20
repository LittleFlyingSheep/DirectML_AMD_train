"""Avoid the high-rank intermediate in DirectML repeat backward."""
from functools import wraps


def patch_repeat() -> None:
    import torch
    from ._once import already_patched, mark

    original = torch.Tensor.repeat
    if already_patched(original):
        return

    class Repeat(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, repeats):
            ctx.shape = tuple(x.shape)
            ctx.repeats = repeats
            return original(x, repeats)

        @staticmethod
        def backward(ctx, grad):
            # Undo each tiled axis independently, never creating a rank-8 view.
            for axis, count in enumerate(ctx.repeats):
                if count != 1:
                    n = ctx.shape[axis]
                    grad = grad.reshape(*grad.shape[:axis], count, n, *grad.shape[axis+1:]).sum(axis)
            return grad, None

    @wraps(original)
    def repeat(self, *sizes, **kwargs):
        dims = sizes[0] if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)) else sizes
        if (self.device.type == "privateuseone" and torch.is_grad_enabled()
                and self.requires_grad and self.ndim == len(dims) == 4 and not kwargs
                and all(type(n) is int and n > 0 for n in dims) and self.numel()):
            return Repeat.apply(self, tuple(dims))
        return original(self, *sizes, **kwargs)

    torch.Tensor.repeat = mark(repeat)
