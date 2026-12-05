"""Tests for inplace_distill_step and inner-scope sampling in netaug_step."""

from __future__ import annotations

import copy
import random

import pytest
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from torchnetaug import (
    DynamicBatchNorm,
    NetAugModel,
    inner_only_graph,
    inplace_distill_step,
    netaug_step,
    sort_channels_by_bn_gamma,
)


def build_tiny_mbv2() -> tuple[NetAugModel, torch.Tensor, torch.Tensor]:
    """Create a deterministic float64 MobileNetV2 wrapped with NetAugModel."""
    torch.manual_seed(0)
    base_model = torchvision.models.mobilenet_v2(width_mult=0.35, num_classes=10, dropout=0.0).double()
    inputs = torch.randn(4, 3, 32, 32, dtype=torch.float64)
    targets = torch.randint(0, 10, (4,))
    wrapped = NetAugModel(base_model, inputs[:2], width_mults=(1.0, 2.0)).double()
    return wrapped, inputs, targets


def test_inplace_distill_step_matches_manual_gradients() -> None:
    """Verify inplace_distill_step gradients match manual max CE plus KL passes in float64."""
    wrapped, inputs, targets = build_tiny_mbv2()
    reference = copy.deepcopy(wrapped)
    wrapped.train()
    reference.train()

    temperature = 2.0
    kd_weight = 0.7
    hard_weight = 0.3

    max_loss, base_loss = inplace_distill_step(
        wrapped,
        inputs,
        targets,
        F.cross_entropy,
        temperature=temperature,
        kd_weight=kd_weight,
        hard_weight=hard_weight,
        num_random=1,
        generator=random.Random(42),
    )
    assert wrapped.mode == "base"

    reference.set_max()
    ref_max_logits = reference(inputs)
    ref_max_loss = F.cross_entropy(ref_max_logits, targets)
    ref_max_loss.backward()
    soft_targets = F.softmax(ref_max_logits.detach() / temperature, dim=1)

    reference.set_base()
    ref_base_logits = reference(inputs)
    ref_base_kl = (
        F.kl_div(F.log_softmax(ref_base_logits / temperature, dim=1), soft_targets, reduction="batchmean")
        * (temperature * temperature)
    )
    ref_base_loss = kd_weight * ref_base_kl + hard_weight * F.cross_entropy(ref_base_logits, targets)
    ref_base_loss.backward()

    reference.set_random(random.Random(42))
    ref_sub_logits = reference(inputs)
    ref_sub_kl = (
        F.kl_div(F.log_softmax(ref_sub_logits / temperature, dim=1), soft_targets, reduction="batchmean")
        * (temperature * temperature)
    )
    (kd_weight * ref_sub_kl).backward()
    reference.set_base()

    assert torch.allclose(max_loss, ref_max_loss.detach(), rtol=1e-12, atol=1e-12)
    assert torch.allclose(base_loss, ref_base_loss.detach(), rtol=1e-12, atol=1e-12)
    for (name, param), (_, ref_param) in zip(wrapped.named_parameters(), reference.named_parameters()):
        if param.grad is None and ref_param.grad is None:
            continue
        assert param.grad is not None and ref_param.grad is not None, f"missing grad for {name}"
        assert torch.allclose(param.grad, ref_param.grad, rtol=1e-11, atol=1e-11), f"grad mismatch on {name}"


def test_inplace_distill_step_stops_teacher_gradient() -> None:
    """Confirm soft targets detach from max_logits so added channels only see max CE."""
    wrapped, inputs, targets = build_tiny_mbv2()
    max_only = copy.deepcopy(wrapped)
    wrapped.train()
    max_only.train()

    inplace_distill_step(
        wrapped,
        inputs,
        targets,
        F.cross_entropy,
        temperature=1.5,
        kd_weight=1.0,
        hard_weight=0.0,
        num_random=0,
    )
    max_only.set_max()
    F.cross_entropy(max_only(inputs), targets).backward()

    outer_conv = wrapped.model.get_submodule("features.18.0")
    ref_outer_conv = max_only.model.get_submodule("features.18.0")
    assert isinstance(outer_conv, nn.Conv2d) and isinstance(ref_outer_conv, nn.Conv2d)
    out_group = wrapped.graph.layers["features.18.0"].out_group
    assert out_group is not None
    base_out = wrapped.base_sizes[out_group]
    assert outer_conv.weight.grad is not None and ref_outer_conv.weight.grad is not None
    assert torch.allclose(
        outer_conv.weight.grad[base_out:],
        ref_outer_conv.weight.grad[base_out:],
        rtol=1e-12,
        atol=1e-12,
    )


def test_netaug_step_inner_sample_scope_freezes_outer_groups() -> None:
    """Verify sample_scope='inner' keeps all non-inner groups at their base widths."""
    wrapped, inputs, targets = build_tiny_mbv2()
    kinds = wrapped.group_kinds()
    inner_groups = {group_id for group_id, info in kinds.items() if info.kind == "inner"}
    seen_sizes: list[list[int]] = []

    def record_forward(mod: nn.Module, batch_inputs: torch.Tensor) -> torch.Tensor:
        assert isinstance(mod, NetAugModel)
        seen_sizes.append(list(mod.active_sizes))
        return mod(batch_inputs)

    netaug_step(
        wrapped,
        inputs,
        targets,
        F.cross_entropy,
        generator=random.Random(7),
        forward=record_forward,
        sample_scope="inner",
    )
    assert len(seen_sizes) == 2
    aug_sizes = seen_sizes[1]
    for group_id, size in enumerate(aug_sizes):
        if group_id not in inner_groups:
            assert size == wrapped.base_sizes[group_id]


def test_invalid_arguments_raise_value_error() -> None:
    """Reject non-positive temperature, negative num_random, or unknown sample_scope."""
    wrapped, inputs, targets = build_tiny_mbv2()
    with pytest.raises(ValueError, match="temperature"):
        inplace_distill_step(wrapped, inputs, targets, F.cross_entropy, temperature=0.0)
    with pytest.raises(ValueError, match="num_random"):
        inplace_distill_step(wrapped, inputs, targets, F.cross_entropy, num_random=-1)
    with pytest.raises(ValueError, match="sample_scope"):
        netaug_step(wrapped, inputs, targets, F.cross_entropy, sample_scope="invalid")


def test_inner_only_graph_freezes_trunks_and_head() -> None:
    """Confirm inner_only_graph widens only block-internal groups and preserves base export."""
    torch.manual_seed(0)
    base_model = torchvision.models.mobilenet_v2(width_mult=0.35, num_classes=10, dropout=0.0).double()
    inputs = torch.randn(2, 3, 32, 32, dtype=torch.float64)
    restricted = inner_only_graph(base_model, inputs)
    wrapped = NetAugModel(base_model, graph=restricted, width_mults=(1.0, 2.0)).double()

    kinds = wrapped.group_kinds()
    assert all(kinds[group_id].kind == "inner" for group_id in wrapped.graph.free_groups())
    assert len(wrapped.graph.free_groups()) == 16

    base_model.eval()
    wrapped.eval()
    exported = wrapped.export().eval()
    with torch.no_grad():
        assert torch.allclose(exported(inputs), base_model(inputs), rtol=1e-12, atol=1e-12)


def test_sort_channels_by_bn_gamma_keeps_max_function_and_orders_bn() -> None:
    """Verify BN-gamma sorting keeps max-width output invariant and orders gamma descending."""
    torch.manual_seed(1)
    base_model = torchvision.models.mobilenet_v2(width_mult=0.35, num_classes=10, dropout=0.0).double()
    inputs = torch.randn(4, 3, 32, 32, dtype=torch.float64)
    restricted = inner_only_graph(base_model, inputs[:2])
    wrapped = NetAugModel(base_model, graph=restricted, width_mults=(1.0, 2.0)).double()
    with torch.no_grad():
        for module in wrapped.modules():
            if isinstance(module, DynamicBatchNorm) and module.affine and module.weight is not None:
                module.weight.normal_(mean=1.0, std=0.5)

    wrapped.eval()
    with torch.no_grad(), wrapped.mode_ctx("max"):
        before = wrapped(inputs)
    perms = sort_channels_by_bn_gamma(wrapped, scope="inner")
    assert set(perms) == set(wrapped.graph.free_groups())
    with torch.no_grad(), wrapped.mode_ctx("max"):
        after = wrapped(inputs)
    assert torch.allclose(after, before, rtol=1e-10, atol=1e-10)

    kinds = wrapped.group_kinds()
    for group_id in perms:
        last_bn = next(
            wrapped.model.get_submodule(name)
            for name in reversed(kinds[group_id].members)
            if isinstance(wrapped.model.get_submodule(name), DynamicBatchNorm)
        )
        assert isinstance(last_bn, DynamicBatchNorm) and last_bn.weight is not None
        gammas = last_bn.weight.detach().abs()
        assert bool(torch.all(gammas[:-1] >= gammas[1:] - 1e-12))
