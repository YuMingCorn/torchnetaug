"""Focused Colab GPU experiment runner for two-stage NetAug and inplace distillation.

    uv run python examples/colab_experiments.py --model mbv2_035_cifar --method inplace_distill --epochs 40 --seed 0 --out runs/colab/results.jsonl

Supports:
- Models: ``mbv2_035_cifar`` (stride-8 MobileNetV2 for 32x32 CIFAR), ``mbv2_035``, ``resnet_tiny``.
- Methods: ``baseline``, ``netaug`` (with optional ``--stop-outer-aug`` two-stage schedule and
  ``--label-smoothing``), and ``inplace_distill`` (Sandwich Rule + KL soft targets).
- Writes one JSON line per run to ``--out`` (default ``runs/colab/results.jsonl``), skipping
  already completed runs with matching configuration and seed.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision import datasets

from torchnetaug import (
    DynamicConv2d,
    DynamicLinear,
    NetAugModel,
    inner_only_graph,
    inplace_distill_step,
    netaug_step,
    recalibrate_bn,
    sort_channels_by_bn_gamma,
)

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


class BasicBlock(nn.Module):
    """Standard CIFAR ResNet basic residual block."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class TinyResNet(nn.Module):
    """CIFAR ResNet-18 at 1/8 base width scaled by ``width_mult``."""

    def __init__(self, num_classes: int = 100, width_mult: float = 1.0) -> None:
        super().__init__()
        channels = [max(1, round(base_ch * width_mult)) for base_ch in (8, 16, 32, 64)]
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(),
        )
        self.layers = nn.Sequential(
            BasicBlock(channels[0], channels[0], stride=1),
            BasicBlock(channels[0], channels[0], stride=1),
            BasicBlock(channels[0], channels[1], stride=2),
            BasicBlock(channels[1], channels[1], stride=1),
            BasicBlock(channels[1], channels[2], stride=2),
            BasicBlock(channels[2], channels[2], stride=1),
            BasicBlock(channels[2], channels[3], stride=2),
            BasicBlock(channels[3], channels[3], stride=1),
        )
        self.head = nn.Linear(channels[3], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.layers(self.stem(x))
        return self.head(features.mean((2, 3)))


def build_mobilenet_v2_cifar(width_mult: float = 0.35, num_classes: int = 100) -> nn.Module:
    """Build torchvision MobileNetV2 adapted to 32x32 inputs with total stride 8."""
    model = torchvision.models.mobilenet_v2(width_mult=width_mult, num_classes=num_classes)
    stem_conv = model.features[0][0]
    assert isinstance(stem_conv, nn.Conv2d)
    stem_conv.stride = (1, 1)
    for stage_idx in (2,):
        for submodule in model.features[stage_idx].modules():
            if isinstance(submodule, nn.Conv2d) and submodule.stride == (2, 2):
                submodule.stride = (1, 1)
    return model


def build_model(model_name: str, width_mult: float, num_classes: int) -> nn.Module:
    """Instantiate the requested base architecture."""
    if model_name == "mbv2_035_cifar":
        return build_mobilenet_v2_cifar(width_mult=0.35 * width_mult, num_classes=num_classes)
    if model_name == "mbv2_035":
        return torchvision.models.mobilenet_v2(width_mult=0.35 * width_mult, num_classes=num_classes)
    if model_name == "resnet_tiny":
        return TinyResNet(num_classes=num_classes, width_mult=width_mult)
    raise ValueError(f"Unsupported model: {model_name}")


def load_cifar100_tensors(data_dir: Path, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Load CIFAR-100 train and test sets directly onto ``device`` as normalized float32 tensors."""
    train_ds = datasets.CIFAR100(root=str(data_dir), train=True, download=True)
    test_ds = datasets.CIFAR100(root=str(data_dir), train=False, download=True)
    mean = torch.tensor(CIFAR100_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR100_STD, device=device).view(1, 3, 1, 1)
    train_x = torch.from_numpy(train_ds.data).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
    test_x = torch.from_numpy(test_ds.data).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
    train_x = (train_x - mean) / std
    test_x = (test_x - mean) / std
    train_y = torch.tensor(train_ds.targets, device=device, dtype=torch.long)
    test_y = torch.tensor(test_ds.targets, device=device, dtype=torch.long)
    return train_x, train_y, test_x, test_y


def augment_batch(batch_x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Apply vectorized CIFAR random crop (pad 4) and random horizontal flip on GPU."""
    batch_size, _, height, width = batch_x.shape
    padded = F.pad(batch_x, (4, 4, 4, 4), mode="reflect")
    top = torch.randint(0, 9, (batch_size,), device=batch_x.device, generator=generator)
    left = torch.randint(0, 9, (batch_size,), device=batch_x.device, generator=generator)
    row_idx = top[:, None, None] + torch.arange(height, device=batch_x.device)[None, :, None]
    col_idx = left[:, None, None] + torch.arange(width, device=batch_x.device)[None, None, :]
    batch_idx = torch.arange(batch_size, device=batch_x.device)[:, None, None]
    cropped = padded.permute(0, 2, 3, 1)[batch_idx, row_idx, col_idx].permute(0, 3, 1, 2).contiguous()
    flip_mask = torch.rand(batch_size, device=batch_x.device, generator=generator) < 0.5
    cropped[flip_mask] = cropped[flip_mask].flip(-1)
    return cropped


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor, batch_size: int) -> float:
    """Compute top-1 accuracy in eval mode."""
    model.eval()
    correct = 0
    total = inputs.shape[0]
    for start in range(0, total, batch_size):
        logits = model(inputs[start : start + batch_size])
        correct += int((logits.argmax(dim=1) == targets[start : start + batch_size]).sum().item())
    return correct / total


def make_run_signature(parsed_args: argparse.Namespace) -> dict[str, Any]:
    """Build the configuration dictionary used for deduplication and JSONL logging."""
    return {
        "dataset": "cifar100",
        "model": parsed_args.model,
        "method": parsed_args.method,
        "width": parsed_args.width,
        "epochs": parsed_args.epochs,
        "seed": parsed_args.seed,
        "lr": parsed_args.lr,
        "wd": parsed_args.wd,
        "warmup": parsed_args.warmup,
        "amp": parsed_args.amp,
        "init": parsed_args.init,
        "widen_scope": parsed_args.widen_scope,
        "width_mults": list(parsed_args.width_mults),
        "stop_outer_aug": parsed_args.stop_outer_aug,
        "sort_every": parsed_args.sort_every,
        "sort_scope": parsed_args.sort_scope,
        "sort_metric": parsed_args.sort_metric,
        "stop_sort": parsed_args.stop_sort,
        "label_smoothing": parsed_args.label_smoothing,
        "kd_temp": parsed_args.kd_temp,
        "kd_weight": parsed_args.kd_weight,
        "kd_hard_weight": parsed_args.kd_hard_weight,
        "sandwich_random": parsed_args.sandwich_random,
    }


def is_already_done(out_path: Path, signature: dict[str, Any]) -> bool:
    """Return True when ``out_path`` already contains a record matching ``signature``."""
    if not out_path.exists():
        return False
    with out_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if all(record.get(key) == val for key, val in signature.items()):
                return True
    return False


def run_experiment(parsed_args: argparse.Namespace) -> dict[str, Any] | None:
    """Run one training job and append its metrics to ``parsed_args.out``."""
    out_path = Path(parsed_args.out)
    signature = make_run_signature(parsed_args)
    if not parsed_args.force and is_already_done(out_path, signature):
        print(f"skipping completed run: {signature['model']} {signature['method']} seed={signature['seed']}")
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(parsed_args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(parsed_args.seed)
    rng = random.Random(parsed_args.seed)
    data_gen = torch.Generator(device=device).manual_seed(parsed_args.seed)

    if parsed_args.fake_data:
        train_x = torch.randn(256, 3, 32, 32, device=device)
        train_y = torch.randint(0, 100, (256,), device=device)
        test_x = torch.randn(128, 3, 32, 32, device=device)
        test_y = torch.randint(0, 100, (128,), device=device)
    else:
        train_x, train_y, test_x, test_y = load_cifar100_tensors(Path(parsed_args.data_dir), device)

    base_model = build_model(parsed_args.model, parsed_args.width, num_classes=100).to(device)
    base_params = sum(param.numel() for param in base_model.parameters())

    if parsed_args.method in ("netaug", "inplace_distill"):
        if parsed_args.widen_scope == "inner":
            restricted_graph = inner_only_graph(base_model, train_x[:2])
            wrapped = NetAugModel(
                base_model,
                graph=restricted_graph,
                width_mults=tuple(parsed_args.width_mults),
            ).to(device)
        else:
            wrapped = NetAugModel(base_model, train_x[:2], width_mults=tuple(parsed_args.width_mults)).to(device)
        if parsed_args.init == "max":
            for _, layer in wrapped.dynamic_layers():
                if isinstance(layer, (DynamicConv2d, DynamicLinear)):
                    layer.reset_parameters()
        active_model: nn.Module = wrapped
    else:
        wrapped = None
        active_model = base_model

    decay_params = [param for param in active_model.parameters() if param.ndim > 1]
    no_decay_params = [param for param in active_model.parameters() if param.ndim <= 1]
    optimizer = torch.optim.SGD(
        [
            {"params": decay_params, "weight_decay": parsed_args.wd},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=parsed_args.lr,
        momentum=0.9,
        nesterov=True,
    )

    steps_per_epoch = max(1, train_x.shape[0] // parsed_args.batch_size)
    total_steps = steps_per_epoch * parsed_args.epochs
    warmup_steps = steps_per_epoch * parsed_args.warmup

    def lr_factor(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return (step_idx + 1) / warmup_steps
        progress = (step_idx - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(parsed_args.amp)
    use_amp = amp_dtype is not None and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and parsed_args.amp == "fp16")

    def criterion(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.float(), targets, label_smoothing=parsed_args.label_smoothing)

    def forward_fn(mod: nn.Module, batch_inputs: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=use_amp):
            return mod(batch_inputs)

    def backward_fn(loss: torch.Tensor) -> None:
        scaler.scale(loss).backward()

    outer_stop_epoch = round(parsed_args.epochs * (1.0 - parsed_args.stop_outer_aug))
    sort_stop_epoch = round(parsed_args.epochs * (1.0 - parsed_args.stop_sort))
    start_time = time.time()

    for epoch in range(parsed_args.epochs):
        active_model.train()
        in_first_stage = epoch < outer_stop_epoch
        current_scope = "all" if in_first_stage else "inner"
        if (
            wrapped is not None
            and parsed_args.sort_every > 0
            and epoch >= max(1, parsed_args.warmup)
            and epoch < sort_stop_epoch
            and in_first_stage
            and (epoch - parsed_args.warmup) % parsed_args.sort_every == 0
        ):
            if parsed_args.sort_metric == "bn_gamma":
                sort_channels_by_bn_gamma(wrapped, optimizer=optimizer, scope=parsed_args.sort_scope)
            else:
                wrapped.sort_channels(optimizer=optimizer, scope=parsed_args.sort_scope)

        perm = torch.randperm(train_x.shape[0], device=device, generator=data_gen)
        loss_accum = 0.0
        for step_idx in range(steps_per_epoch):
            batch_ids = perm[step_idx * parsed_args.batch_size : (step_idx + 1) * parsed_args.batch_size]
            batch_inputs = augment_batch(train_x[batch_ids], data_gen)
            batch_targets = train_y[batch_ids]
            if wrapped is not None and parsed_args.method == "netaug":
                primary_loss, _ = netaug_step(
                    wrapped,
                    batch_inputs,
                    batch_targets,
                    criterion,
                    alpha=1.0,
                    generator=rng,
                    forward=forward_fn,
                    backward=backward_fn,
                    sample_scope=current_scope,
                )
            elif wrapped is not None and parsed_args.method == "inplace_distill":
                primary_loss, _ = inplace_distill_step(
                    wrapped,
                    batch_inputs,
                    batch_targets,
                    criterion,
                    temperature=parsed_args.kd_temp,
                    kd_weight=parsed_args.kd_weight,
                    hard_weight=parsed_args.kd_hard_weight,
                    num_random=parsed_args.sandwich_random,
                    generator=rng,
                    forward=forward_fn,
                    backward=backward_fn,
                    sample_scope=current_scope,
                )
            else:
                primary_loss = criterion(forward_fn(active_model, batch_inputs), batch_targets)
                backward_fn(primary_loss)
                primary_loss = primary_loss.detach()

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            loss_accum += float(primary_loss.item())

        if (epoch + 1) % max(1, parsed_args.epochs // 4) == 0 or epoch + 1 == parsed_args.epochs:
            elapsed = time.time() - start_time
            print(
                f"epoch {epoch + 1}/{parsed_args.epochs} loss={loss_accum / steps_per_epoch:.3f} elapsed={elapsed:.1f}s",
                flush=True,
            )

    calib_batches = [train_x[idx : idx + 256] for idx in range(0, min(10000, train_x.shape[0]), 256)]
    if wrapped is not None:
        recalibrate_bn(wrapped, calib_batches)
        exported_base = wrapped.export().eval()
        test_acc = evaluate_accuracy(exported_base, test_x, test_y, 256)
        train_acc = evaluate_accuracy(exported_base, train_x[:10000], train_y[:10000], 256)
        width_acc: dict[str, dict[str, Any]] = {}
        for eval_mult in parsed_args.eval_widths:
            sub_model = copy.deepcopy(wrapped)
            sub_model.set_width(eval_mult)
            recalibrate_bn(sub_model, calib_batches, sizes=list(sub_model.active_sizes))
            exported_sub = sub_model.export(sub_model.active_sizes).eval()
            width_acc[f"{eval_mult:g}"] = {
                "params": sum(param.numel() for param in exported_sub.parameters()),
                "export_test_acc": evaluate_accuracy(exported_sub, test_x, test_y, 256),
            }
    else:
        recalibrate_bn(active_model, calib_batches)
        test_acc = evaluate_accuracy(active_model, test_x, test_y, 256)
        train_acc = evaluate_accuracy(active_model, train_x[:10000], train_y[:10000], 256)
        width_acc = {}

    minutes = (time.time() - start_time) / 60.0
    record = {
        **signature,
        "params": base_params,
        "test_acc": test_acc,
        "train_acc": train_acc,
        "width_acc": width_acc,
        "minutes": round(minutes, 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    print(f"done: test_acc={test_acc * 100:.2f}% train_acc={train_acc * 100:.2f}% minutes={minutes:.2f}")
    return record


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mbv2_035_cifar", choices=["mbv2_035_cifar", "mbv2_035", "resnet_tiny"])
    parser.add_argument("--method", default="inplace_distill", choices=["baseline", "netaug", "inplace_distill"])
    parser.add_argument("--width", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "off"])
    parser.add_argument("--init", default="max", choices=["base", "max"])
    parser.add_argument("--widen-scope", default="inner", choices=["inner", "all"])
    parser.add_argument("--width-mults", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    parser.add_argument("--eval-widths", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    parser.add_argument("--stop-outer-aug", type=float, default=0.0)
    parser.add_argument("--sort-every", type=int, default=5)
    parser.add_argument("--sort-scope", default="inner", choices=["all", "inner", "closed"])
    parser.add_argument("--sort-metric", default="l1", choices=["l1", "bn_gamma"])
    parser.add_argument("--stop-sort", type=float, default=0.25)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--kd-temp", type=float, default=1.0)
    parser.add_argument("--kd-weight", type=float, default=1.0)
    parser.add_argument("--kd-hard-weight", type=float, default=0.0)
    parser.add_argument("--sandwich-random", type=int, default=1)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="runs/colab/results.jsonl")
    parser.add_argument("--fake-data", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    """Parse CLI arguments and run the requested experiment."""
    parsed_args = build_parser().parse_args()
    run_experiment(parsed_args)


if __name__ == "__main__":
    main()
