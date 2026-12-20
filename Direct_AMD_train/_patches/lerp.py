"""Keep AdamW's first moment update on DirectML."""
from functools import wraps


def patch_lerp() -> None:
    import torch
    from ._once import already_patched, mark

    original = torch.Tensor.lerp_
    if already_patched(original):
        return

    @wraps(original)
    def lerp_(self, end, weight):
        if (self.device.type == "privateuseone" and not torch.is_grad_enabled()
                and isinstance(end, torch.Tensor) and end.device == self.device
                and self.shape == end.shape and self.dtype == end.dtype == torch.float32
                and type(weight) is float and 0. < weight < .5
                and self.is_contiguous() and self.numel()):
            return self.add_((end - self) * weight)
        return original(self, end, weight)

    torch.Tensor.lerp_ = mark(lerp_)
