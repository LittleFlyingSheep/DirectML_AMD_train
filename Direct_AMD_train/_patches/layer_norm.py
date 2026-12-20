"""FP32 LayerNorm for DirectML training, including frozen input features."""
from functools import wraps


def patch_layer_norm() -> None:
    import torch
    from ._once import already_patched, mark

    original = torch.nn.functional.layer_norm
    if already_patched(original):
        return

    @wraps(original)
    def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
        if (isinstance(input, torch.Tensor) and input.device.type == "privateuseone"
                and torch.is_grad_enabled() and input.dtype == torch.float32
                and isinstance(normalized_shape, (list, tuple)) and len(normalized_shape) == 1
                and input.ndim >= 2 and tuple(input.shape[-1:]) == tuple(normalized_shape)
                and input.numel() and any(t is not None and t.requires_grad for t in (input, weight, bias))
                and all(t is None or (t.shape == input.shape[-1:] and t.dtype == input.dtype
                        and t.device == input.device) for t in (weight, bias))):
            centered = input - input.mean(dim=-1, keepdim=True)
            y = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + eps)
            if weight is not None:
                y = y * weight
            return y if bias is None else y + bias
        return original(input, normalized_shape, weight, bias, eps)

    torch.nn.functional.layer_norm = mark(layer_norm)
