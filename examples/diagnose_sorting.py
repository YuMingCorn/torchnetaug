"""Diagnose channel sorting across block boundaries on MobileNetV2 and TinyResNet.

    uv run python examples/diagnose_sorting.py [--model mbv2_035|mbv2_035_cifar] [--steps 10]

Prints:
- Group classification (inner, closed, residual, fixed) and block ownership.
- Max-width output invariance error vs base-width output shift caused by sorting.
- Overlap between top-base channels chosen by max-width reader L1 vs base-output reader L1.
"""

from __future__ import annotations

import argparse
import random
from collections import Counter

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from torchnetaug import NetAugModel, netaug_step


def build_mobilenet_v2_cifar(width_mult: float = 0.35, num_classes: int = 100) -> nn.Module:
    """Return torchvision MobileNetV2 adapted for 32x32 inputs with total stride 8."""
    model = torchvision.models.mobilenet_v2(width_mult=width_mult, num_classes=num_classes)
    first_conv = model.features[0][0]
    assert isinstance(first_conv, nn.Conv2d)
    first_conv.stride = (1, 1)
    for stage_idx in (2,):
        block = model.features[stage_idx]
        for submodule in block.modules():
            if isinstance(submodule, nn.Conv2d) and submodule.stride == (2, 2):
                submodule.stride = (1, 1)
    return model


def compute_base_output_importance(wrapped: NetAugModel) -> dict[int, torch.Tensor]:
    """Compute reader L1 importance summed only over base output channels."""
    parameters = dict(wrapped.model.named_parameters())
    result: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for group_id, perm_ops in wrapped._perm_ops().items():
            max_size = wrapped.max_sizes[group_id]
            importance: torch.Tensor | None = None
            for tensor_name, dim, offset in wrapped._importance_terms(group_id, perm_ops):
                layer_name = tensor_name.removesuffix(".weight")
                role = wrapped.graph.layers[layer_name]
                weight = parameters[tensor_name].detach()
                if dim == 1 and role.out_group is not None:
                    base_out = wrapped.base_sizes[role.out_group]
                    weight = weight[:base_out]
                sliced = weight.narrow(dim, offset, max_size).abs()
                sliced = sliced.to(torch.promote_types(sliced.dtype, torch.float32))
                reduce_dims = [idx for idx in range(sliced.dim()) if idx != dim]
                term = sliced.sum(dim=reduce_dims) if reduce_dims else sliced
                importance = term if importance is None else importance + term
            result[group_id] = importance if importance is not None else torch.zeros(max_size)
    return result


def diagnose_model(model_name: str, steps: int, scope: str) -> None:
    """Run a short synthetic training loop, sort once, and print diagnostic metrics."""
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_name == "mbv2_035":
        base_model = torchvision.models.mobilenet_v2(width_mult=0.35, num_classes=100)
    elif model_name == "mbv2_035_cifar":
        base_model = build_mobilenet_v2_cifar(width_mult=0.35, num_classes=100)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    example = torch.randn(2, 3, 32, 32, device=device)
    wrapped = NetAugModel(base_model.to(device), example, width_mults=(1.0, 2.0, 3.0)).to(device)
    optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.05, momentum=0.9)
    rng = random.Random(0)

    kinds = wrapped.group_kinds()
    kind_counts = Counter(info.kind for info in kinds.values())
    print(f"model={model_name} device={device} scope={scope} groups={dict(kind_counts)}")

    wrapped.train()
    for _ in range(steps):
        batch_inputs = torch.randn(32, 3, 32, 32, device=device)
        batch_targets = torch.randint(0, 100, (32,), device=device)
        netaug_step(wrapped, batch_inputs, batch_targets, F.cross_entropy, generator=rng)
        optimizer.step()
        optimizer.zero_grad()

    probe = torch.randn(16, 3, 32, 32, device=device)
    wrapped.eval()
    with torch.no_grad():
        with wrapped.mode_ctx("max"):
            max_before = wrapped(probe)
        with wrapped.mode_ctx("base"):
            base_before = wrapped(probe)

    max_importance = wrapped.channel_importance()
    base_importance = compute_base_output_importance(wrapped)

    overlap_by_kind: dict[str, list[float]] = {}
    for group_id, max_imp in max_importance.items():
        base_size = wrapped.base_sizes[group_id]
        max_top = set(torch.argsort(max_imp, descending=True, stable=True)[:base_size].tolist())
        base_top = set(torch.argsort(base_importance[group_id], descending=True, stable=True)[:base_size].tolist())
        overlap = len(max_top & base_top) / max(1, base_size)
        overlap_by_kind.setdefault(kinds[group_id].kind, []).append(overlap)

    perms = wrapped.sort_channels(optimizer=optimizer, scope=scope)
    with torch.no_grad():
        with wrapped.mode_ctx("max"):
            max_after = wrapped(probe)
        with wrapped.mode_ctx("base"):
            base_after = wrapped(probe)

    moved_by_kind: dict[str, int] = Counter()
    for group_id, perm in perms.items():
        base_size = wrapped.base_sizes[group_id]
        moved = int((perm[:base_size] >= base_size).sum().item())
        moved_by_kind[kinds[group_id].kind] += moved

    max_diff = (max_after - max_before).abs().max().item()
    base_diff = (base_after - base_before).abs().max().item()
    print(f"max_width_diff={max_diff:.3e} base_width_diff={base_diff:.3e}")
    print(f"moved_into_base_by_kind={dict(moved_by_kind)}")
    for kind_name, ratios in sorted(overlap_by_kind.items()):
        mean_overlap = sum(ratios) / len(ratios)
        print(f"top_base_overlap[{kind_name}]={mean_overlap:.3f} (groups={len(ratios)})")


def main() -> None:
    """Parse arguments and run sorting diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mbv2_035_cifar", choices=["mbv2_035", "mbv2_035_cifar"])
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--scope", default="all", choices=["all", "inner", "closed"])
    parsed_args = parser.parse_args()
    diagnose_model(parsed_args.model, parsed_args.steps, parsed_args.scope)


if __name__ == "__main__":
    main()
