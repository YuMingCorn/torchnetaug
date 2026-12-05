"""Training helpers: NetAug step, inplace distillation step, and BN recalibration."""

from __future__ import annotations

import copy
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .graph import ChannelGraph
from .layers import DynamicBatchNorm
from .netaug import NetAugModel

__all__ = [
    "inner_only_graph",
    "inplace_distill_step",
    "netaug_step",
    "recalibrate_bn",
    "sort_channels_by_bn_gamma",
]


def inner_only_graph(model: nn.Module, example_inputs: Any) -> ChannelGraph:
    """Return a ChannelGraph where only block-internal (inner) groups stay augmentable.

    All stem, residual-trunk, concat, and head groups are frozen at their base widths so
    widening and channel sorting operate strictly inside residual or inverted blocks.
    """
    probe = NetAugModel(model, example_inputs, width_mults=(1.0,))
    kinds = probe.group_kinds()
    restricted = copy.deepcopy(probe.graph)
    for group_id, info in kinds.items():
        if info.kind != "inner":
            restricted.group_fixed[group_id] = True
            restricted.fixed_reasons.setdefault(group_id, []).append("frozen non-inner group")
    return restricted


@torch.no_grad()
def sort_channels_by_bn_gamma(
    model: NetAugModel,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    scope: str = "all",
) -> dict[int, torch.Tensor]:
    """Sort channels in ``scope`` by the absolute gamma of each group's last affine BN.

    Falls back to reader L1 importance for any group that has no affine DynamicBatchNorm
    member. Permutations are applied with ``apply_permutations`` so the max-width network
    function stays unchanged and optimizer state remains aligned.
    """
    target_groups = model._scope_groups(scope, None)
    kinds = model.group_kinds()
    fallback_importance = model.channel_importance()
    perms: dict[int, torch.Tensor] = {}
    for group_id, fallback_scores in fallback_importance.items():
        if target_groups is not None and group_id not in target_groups:
            continue
        bn_scores: torch.Tensor | None = None
        for member_name in reversed(kinds[group_id].members):
            member = model.model.get_submodule(member_name)
            if isinstance(member, DynamicBatchNorm) and member.affine and member.weight is not None:
                bn_scores = member.weight.detach().abs().to(torch.float32)
                break
        scores = bn_scores if bn_scores is not None else fallback_scores
        perms[group_id] = torch.argsort(scores, descending=True, stable=True)
    model.apply_permutations(perms, optimizer)
    return perms


def _sample_scoped_random(
    unwrapped: NetAugModel,
    generator: random.Random | None,
    granularity: str,
    sample_scope: str,
) -> None:
    """Sample an augmented sub-network within ``sample_scope`` ('all' or 'inner')."""
    if sample_scope == "all":
        unwrapped.set_random(generator, granularity)
        return
    if sample_scope != "inner":
        raise ValueError(f"sample_scope must be 'all' or 'inner', got {sample_scope!r}")
    rng = generator or random
    kinds = unwrapped.group_kinds()
    inner_groups = {group_id for group_id, info in kinds.items() if info.kind == "inner"}
    if granularity == "group":
        sizes = [
            rng.choice(unwrapped.choices[group_id]) if group_id in inner_groups else unwrapped.base_sizes[group_id]
            for group_id in range(unwrapped.graph.num_groups)
        ]
    elif granularity == "global":
        mult = rng.choice(unwrapped.width_mults)
        sizes = [
            max(1, round(unwrapped.base_sizes[group_id] * mult))
            if group_id in inner_groups
            else unwrapped.base_sizes[group_id]
            for group_id in range(unwrapped.graph.num_groups)
        ]
    else:
        raise ValueError("granularity must be 'group' or 'global'")
    depths = {path: rng.randint(0, max_depth) for path, max_depth in unwrapped.max_depths.items()}
    unwrapped.set_state((sizes, depths, "random"))


def netaug_step(
    model: NetAugModel,
    inputs: Any,
    targets: Any,
    criterion: Callable[[Any, Any], torch.Tensor],
    alpha: float = 1.0,
    augment: bool = True,
    generator: random.Random | None = None,
    granularity: str = "group",
    backward: Callable[[torch.Tensor], None] = lambda loss: loss.backward(),
    forward: Callable[[nn.Module, Any], Any] | None = None,
    sample_scope: str = "all",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the forward and backward passes of one NetAug step.

    The objective is ``L(base) + alpha * L(augmented)`` with one sampled augmented model,
    as in the NetAug paper. The two backward passes accumulate gradients into the shared
    weights; call ``optimizer.step()`` and ``optimizer.zero_grad()`` afterwards.

    Pass ``sample_scope="inner"`` to freeze outer groups at their base widths while still
    sampling block-internal groups, matching the second stage of the official schedule.
    """
    fwd = forward or (lambda mod, inp: mod(inp))
    inner = getattr(model, "module", model)
    unwrapped = inner if isinstance(inner, NetAugModel) else model

    unwrapped.set_base()
    base_loss = criterion(fwd(model, inputs), targets)
    backward(base_loss)

    aug_loss = None
    if augment and alpha != 0:
        _sample_scoped_random(unwrapped, generator, granularity, sample_scope)
        aug_loss = criterion(fwd(model, inputs), targets)
        backward(alpha * aug_loss)
        unwrapped.set_base()
        aug_loss = aug_loss.detach()
    return base_loss.detach(), aug_loss


def inplace_distill_step(
    model: NetAugModel,
    inputs: Any,
    targets: Any,
    criterion: Callable[[Any, Any], torch.Tensor],
    temperature: float = 1.0,
    kd_weight: float = 1.0,
    hard_weight: float = 0.0,
    num_random: int = 1,
    generator: random.Random | None = None,
    granularity: str = "group",
    backward: Callable[[torch.Tensor], None] = lambda loss: loss.backward(),
    forward: Callable[[nn.Module, Any], Any] | None = None,
    sample_scope: str = "all",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one Sandwich-Rule inplace distillation step with KL soft targets.

    The max-width network trains on ground-truth ``targets`` via ``criterion``. Its
    detached softmax probabilities then guide the base model and ``num_random`` sampled
    sub-networks via KL divergence scaled by ``temperature ** 2``. Set ``hard_weight > 0``
    to blend ground-truth supervision on the base model. Returns ``(max_loss, base_loss)``.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if num_random < 0:
        raise ValueError(f"num_random must be non-negative, got {num_random}")
    fwd = forward or (lambda mod, inp: mod(inp))
    inner = getattr(model, "module", model)
    unwrapped = inner if isinstance(inner, NetAugModel) else model

    unwrapped.set_max()
    max_logits = fwd(model, inputs)
    max_loss = criterion(max_logits, targets)
    backward(max_loss)
    calc_dtype = torch.promote_types(max_logits.dtype, torch.float32)
    soft_targets = F.softmax(max_logits.detach().to(calc_dtype) / temperature, dim=1)
    temp_scale = temperature * temperature

    unwrapped.set_base()
    base_logits = fwd(model, inputs)
    base_kl = (
        F.kl_div(
            F.log_softmax(base_logits.to(calc_dtype) / temperature, dim=1),
            soft_targets,
            reduction="batchmean",
        )
        * temp_scale
    )
    base_loss = kd_weight * base_kl
    if hard_weight != 0:
        base_loss = base_loss + hard_weight * criterion(base_logits, targets)
    backward(base_loss)

    for _ in range(num_random):
        _sample_scoped_random(unwrapped, generator, granularity, sample_scope)
        sub_logits = fwd(model, inputs)
        sub_kl = (
            F.kl_div(
                F.log_softmax(sub_logits.to(calc_dtype) / temperature, dim=1),
                soft_targets,
                reduction="batchmean",
            )
            * temp_scale
        )
        backward(kd_weight * sub_kl)

    unwrapped.set_base()
    return max_loss.detach(), base_loss.detach()


@torch.no_grad()
def recalibrate_bn(
    model: nn.Module,
    batches: Iterable[Any],
    num_batches: int | None = None,
    forward: Callable[[nn.Module, Any], Any] | None = None,
    sizes: Sequence[int] | None = None,
    depths: Mapping[str, int] | None = None,
) -> None:
    """Re-estimate batch-norm running statistics with exact averages over ``batches``.

    For a :class:`NetAugModel` this runs in base mode by default, so the statistics match
    the model that ``export()`` returns. Pass ``sizes`` and/or ``depths`` to calibrate
    another width or depth instead; what is not given stays at the base value. All widths
    share the same BN buffers, so calibrate other widths on a ``copy.deepcopy``.
    """
    inner = getattr(model, "module", model)
    netaug = inner if isinstance(inner, NetAugModel) else None
    if forward is None:

        def forward(mod: nn.Module, batch: Any) -> Any:
            batch_input = batch[0] if isinstance(batch, (list, tuple)) else batch
            return mod(batch_input)

    bns = [mod for mod in model.modules() if isinstance(mod, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return
    saved = [(mod, mod.momentum) for mod in bns]
    flags = [(mod, mod.training) for mod in model.modules()]
    previous = netaug.state() if netaug is not None else None
    try:
        if netaug is not None and previous is not None:
            netaug.set_base()
            if sizes is not None or depths is not None:
                netaug.set_state(
                    (
                        netaug.base_sizes if sizes is None else sizes,
                        {**netaug.base_depths, **(depths or {})},
                        "custom",
                    )
                )
            for bn_mod in bns:
                if isinstance(bn_mod, DynamicBatchNorm):
                    bn_mod.update_stats = True
        idle: set[int] = set()
        if netaug is not None and previous is not None:
            for path in netaug._depth_paths:
                stack = netaug._stack(path)
                for extra in stack.extra[stack.active :]:
                    idle.update(id(mod) for mod in extra.modules())
        for bn_mod in bns:
            if bn_mod.track_running_stats and id(bn_mod) not in idle:
                bn_mod.reset_running_stats()
                bn_mod.momentum = None
        model.train()
        for i, batch in enumerate(batches):
            if num_batches is not None and i >= num_batches:
                break
            forward(model, batch)
    finally:
        for bn_mod, momentum in saved:
            bn_mod.momentum = momentum
        for mod, flag in flags:
            mod.training = flag
        if netaug is not None and previous is not None:
            netaug.set_state(previous)
