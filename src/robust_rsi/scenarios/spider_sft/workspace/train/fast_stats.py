"""Keep Spider's step diagnostics on-device until their single host transfer."""

from collections import defaultdict

import torch


def squared_norms(tensors):
    if not tensors:
        raise ValueError("No optimizer gradients were produced")
    norms = torch._foreach_norm([tensor.detach().float() for tensor in tensors], 2)
    return torch.stack(norms).square().double()


def tracked_values(parameters):
    return torch.cat([param.detach().flatten()[:64].float() for param in parameters])


def diagnostics(losses, gradient_sq, tracked, parameters, model):
    grouped = defaultdict(list)
    for name, param in model.named_parameters():
        if param.grad is not None:
            family = next((part for part in name.split(".") if part.endswith("_attn")), "feedforward")
            grouped[family].append(param.grad)
    families = [squared_norms(values).sum() for values in grouped.values()]
    parameter_delta = (tracked_values(parameters) - tracked).square().double().sum().sqrt()
    packed = torch.stack((torch.stack(losses).double().sum(), gradient_sq.sqrt(), parameter_delta, *families))
    loss, norm, delta, *values = packed.cpu().tolist()
    return loss, norm, delta, dict(zip(grouped, values, strict=True))
