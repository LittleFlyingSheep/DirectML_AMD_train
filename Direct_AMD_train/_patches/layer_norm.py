"""DirectML single-axis FP32 LayerNorm with an explicit training backward."""
from functools import wraps


def patch_layer_norm() -> None:
    import torch
    from ._once import already_patched, mark

    original = torch.nn.functional.layer_norm
    if already_patched(original):
        return

    def normalize(x, eps):
        centered = x - x.mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + eps)
        return centered * inv, inv

    class LayerNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, bias, eps):
            # Use DirectML's forward primitive without affine parameters. Saving
            # the normalized output avoids dividing by a possibly zero weight.
            y, _, inv = torch.native_layer_norm(x, (x.shape[-1],), None, None, eps)
            need_x, need_w = ctx.needs_input_grad[:2]
            ctx.eps = eps
            ctx.save_for_backward(x if need_x else None, weight if need_x else None,
                                  y if need_x or need_w else None, inv if need_x else None)
            if weight is not None:
                y = y * weight
            return y if bias is None else y + bias

        @staticmethod
        def backward(ctx, grad):
            x, weight, y, inv = ctx.saved_tensors
            need_x, need_w, need_b = ctx.needs_input_grad[:3]
            axes = tuple(range(grad.ndim - 1))
            dx = None
            if need_x:
                if torch.is_grad_enabled():
                    # Rebuild the dependence on x for higher-order derivatives.
                    y, inv = normalize(x, ctx.eps)
                g = grad if weight is None else grad * weight
                dx = (g - g.mean(-1, keepdim=True)
                      - y * (g * y).mean(-1, keepdim=True)) * inv
            dw = (grad * y).sum(axes) if need_w else None
            db = grad.sum(axes) if need_b else None
            return dx, dw, db, None

    @wraps(original)
    def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
        if (isinstance(input, torch.Tensor) and input.device.type == "privateuseone"
                and torch.is_grad_enabled() and input.dtype == torch.float32
                and isinstance(normalized_shape, (list, tuple)) and len(normalized_shape) == 1
                and input.ndim >= 2 and tuple(input.shape[-1:]) == tuple(normalized_shape)
                and input.numel() and any(t is not None and t.requires_grad for t in (input, weight, bias))
                and all(t is None or (t.shape == input.shape[-1:] and t.dtype == input.dtype
                        and t.device == input.device) for t in (weight, bias))):
            if input.ndim <= 4 and input.is_contiguous() and input.size(-1) >= 32:
                return LayerNorm.apply(input, weight, bias, eps)
            y, _ = normalize(input, eps)
            if weight is not None:
                y = y * weight
            return y if bias is None else y + bias
        return original(input, normalized_shape, weight, bias, eps)

    torch.nn.functional.layer_norm = mark(layer_norm)
