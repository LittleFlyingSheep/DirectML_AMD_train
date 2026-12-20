"""Fallback for torch-directml versions routing 5-D convolution to a 2-D kernel."""
from functools import wraps


def patch_conv3d() -> None:
    import torch
    from ._once import already_patched, mark

    if already_patched(torch.nn.functional.conv3d):
        return

    def wrap(original):
        @wraps(original)
        def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
            args = (stride, padding, dilation, groups)
            try:
                return original(input, weight, bias, *args)
            except RuntimeError as exc:
                if not (str(exc).startswith("input must be 4-dimensional")
                        and input.device.type == "privateuseone"
                        and input.ndim == weight.ndim == 5 and input.device == weight.device
                        and (bias is None or input.device == bias.device)):
                    raise
                # Keep transfers on the autograd tape for training.
                b = None if bias is None else bias.cpu()
                return original(input.cpu(), weight.cpu(), b, *args).to(input.device)
        return mark(conv3d)

    torch.nn.functional.conv3d = wrap(torch.nn.functional.conv3d)
    torch.conv3d = wrap(torch.conv3d)
