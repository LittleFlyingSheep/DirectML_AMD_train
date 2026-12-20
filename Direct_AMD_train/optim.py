"""Optional batched FP32 AdamW updates for DirectML, using public PyTorch APIs."""
import torch


class PackedAdamW(torch.optim.AdamW):
    """Batch a single homogeneous group; preserve per-parameter AdamW checkpoints.

    Optimized for many small dense DirectML tensors at the same step. Unsupported
    layouts, different step counts and other devices use the inherited optimizer.
    Parameters are read afresh each step, including after a checkpoint restore.
    """

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None or len(self.param_groups) != 1:
            return super().step(closure)
        group = self.param_groups[0]
        if (any(group.get(k) for k in ("amsgrad", "maximize", "capturable",
                                      "differentiable", "fused", "foreach"))
                or torch.is_tensor(group["lr"])
                or any(torch.is_tensor(b) for b in group["betas"])):
            return super().step()

        live = [p for p in group["params"] if p.grad is not None]
        if len(live) < 8 or live[0].device.type != "privateuseone":
            return super().step()
        device = live[0].device
        if any(p.device != device or p.dtype != torch.float32 or not p.numel()
               or not p.is_contiguous() or p.grad.layout != torch.strided for p in live):
            return super().step()

        states = [self.state.get(p) for p in live]
        steps = {float(s["step"]) if s else 0.0 for s in states}
        if len(steps) != 1 or (any(states) and not all(states)):
            return super().step()

        # Pack only active parameters. Missing gradients must skip weight decay
        # and must not increment that parameter's step counter.
        flat = torch.nn.Parameter(torch.cat([p.reshape(-1) for p in live]))
        flat.grad = torch.cat([p.grad.reshape(-1) for p in live])
        inner = torch.optim.AdamW([flat], lr=group["lr"], betas=group["betas"],
                                  eps=group["eps"], weight_decay=group["weight_decay"],
                                  foreach=False)
        keys = ("exp_avg", "exp_avg_sq")
        if states[0]:
            buf = inner.state[flat]
            buf["step"] = states[0]["step"].clone()
            for k in keys:
                buf[k] = torch.cat([s[k].reshape(-1) for s in states])
        inner.step()
        updated = inner.state[flat]
        offset = 0
        for p in live:
            n = p.numel()
            p.copy_(flat.narrow(0, offset, n).view_as(p))
            state = self.state[p]
            if not state:
                state["step"] = updated["step"].clone()
                for k in keys:
                    state[k] = updated[k].narrow(0, offset, n).view_as(p).clone()
            else:
                state["step"].copy_(updated["step"])
                for k in keys:
                    state[k].copy_(updated[k].narrow(0, offset, n).view_as(p))
            offset += n
