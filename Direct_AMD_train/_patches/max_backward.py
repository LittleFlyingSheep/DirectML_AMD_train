"""Preserve the first-maximum gradient without DML's partial scatter."""
from functools import wraps


def patch_max_backward() -> None:
    import torch
    from ._once import already_patched, mark

    if already_patched(torch.max):
        return
    original = torch.max

    class MaxDim(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, dim, keepdim):
            values, indices = original(x, dim, keepdim)
            ctx.dim = dim % x.ndim
            ctx.length = x.shape[dim]
            ctx.keepdim = keepdim
            ctx.save_for_backward(indices)
            ctx.mark_non_differentiable(indices)
            return values, indices

        @staticmethod
        def backward(ctx, grad, unused):
            (indices,) = ctx.saved_tensors
            if not ctx.keepdim:
                grad = grad.unsqueeze(ctx.dim)
                indices = indices.unsqueeze(ctx.dim)
            shape = [1] * grad.ndim
            shape[ctx.dim] = ctx.length
            grid = torch.arange(ctx.length, device=grad.device).view(shape)
            return torch.where(indices == grid, grad, torch.zeros_like(grad)), None, None

    def wrap(fn):
        @wraps(fn)
        def maximum(input, *args, **kwargs):
            dim = args[0] if args else kwargs.get("dim")
            if (isinstance(input, torch.Tensor) and input.device.type == "privateuseone"
                    and torch.is_grad_enabled() and input.requires_grad and input.ndim
                    and type(dim) is int and len(args) <= 2 and "out" not in kwargs
                    and not (args and "dim" in kwargs) and not (len(args) == 2 and "keepdim" in kwargs)
                    and set(kwargs) <= {"dim", "keepdim"}):
                keep = args[1] if len(args) == 2 else kwargs.get("keepdim", False)
                return torch.return_types.max(MaxDim.apply(input, dim, keep))
            return fn(input, *args, **kwargs)
        return mark(maximum)

    torch.max = wrap(original)
    torch.Tensor.max = wrap(torch.Tensor.max)
