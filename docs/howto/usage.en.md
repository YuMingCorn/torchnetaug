# torchnetaug Usage Guide and API Reference

[繁體中文](usage.md) | **English**

This guide shows how to wrap models, train, sort channels, recalibrate BN, and export with `torchnetaug`. For conclusions and quickstart, see [README.en.md](../../README.en.md).

## Key points

1. **Wrap**: `NetAugModel` copies the original model and replaces the layers it can augment with dynamic layers. The base model output stays the same (Section 1).
2. **Train**: Call `netaug_step` at each step. It runs one backward pass for the base loss and one for the augmented loss times α. The gradients accumulate in the shared weights (Section 4).
3. **Sort**: `sort_channels` reorders channels by importance and keeps the function of the max-width network (Section 5).
4. **Deploy**: After training, run `recalibrate_bn` to estimate the BN statistics again. Then call `export` to get a plain PyTorch model (Section 6).
5. **Limits**: The model must contain only plain `torch.nn` layers. Section 8 lists the supported layers.

## 1. Wrap a model (`NetAugModel`)

`NetAugModel` copies the model and replaces augmentable layers with dynamic layers. Original weights go to the front, so base mode matches the original model.

```python
import random
import torch
import torch.nn as nn
import torchvision
from torchnetaug import NetAugModel, netaug_step, recalibrate_bn

tiny = torchvision.models.mobilenet_v2(width_mult=0.35, num_classes=10)
example = torch.randn(2, 3, 32, 32)
model = NetAugModel(
    tiny,
    example,
    width_mults=(1.0, 2.0, 3.0),
    update_bn_in_aug=False,
)
print(model.graph.summary())

tiny.eval(); model.eval()
with torch.no_grad():
    assert torch.allclose(model(example), tiny(example), atol=1e-5)

optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
criterion = nn.CrossEntropyLoss()
rng = random.Random(0)
fake_loader = [(torch.randn(8, 3, 32, 32), torch.randint(0, 10, (8,))) for _ in range(2)]
images, labels = fake_loader[0]
```

| Attribute | Meaning |
|---|---|
| `model.model` | Dynamic model copy with augmentable layers replaced |
| `model.graph` | Channel analysis result as a `ChannelGraph` |
| `model.base_sizes` / `model.max_sizes` / `model.choices` | Base width, max width, and width choices per group |
| `model.active_sizes` / `model.mode` | Current width and mode (`"base"`, `"max"`, `"random"`, `"custom"`) |
| `model.base_depths` / `model.max_depths` / `model.active_depths` | Extra blocks per depth point |

## 2. Compose a custom network

Write `__init__` and `forward` with standard `torch.nn` layers. Do not pass a model that already contains dynamic layers, or `NetAugModel` raises `TypeError`.

```python
class Branches(nn.Module):
    """Two branches concatenated along the channel dimension."""
    def __init__(self, c_in, c):
        super().__init__()
        self.a = nn.Sequential(nn.Conv2d(c_in, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.b = nn.Sequential(nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())

    def forward(self, x):
        return torch.cat([self.a(x), self.b(x)], dim=1)


class SepResidual(nn.Module):
    """Depthwise plus pointwise conv with a residual."""
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.pw = nn.Conv2d(c, c, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)

    def forward(self, x):
        return x + self.bn2(self.pw(torch.relu(self.bn1(self.dw(x)))))


class MyNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
        self.branches = Branches(16, 12)
        self.blocks = nn.Sequential(SepResidual(24), SepResidual(24))
        self.head = nn.Linear(24, num_classes)

    def forward(self, x):
        x = self.blocks(self.branches(self.stem(x)))
        return self.head(x.mean((2, 3)))


mine = MyNet()
my_model = NetAugModel(mine, example, width_mults=(1.0, 2.0))
my_model.sort_channels()
assert type(my_model.export()) is MyNet
```

## 3. Depth augmentation (`depth=`)

Depth augmentation appends `k` extra blocks after a chosen block. Augmented networks run `0..k` extra blocks, while the base model runs none. See [design.en.md Section 7](../explanation/design.en.md#7-depth-augmentation).

```python
res = torchvision.models.resnet18(num_classes=10)
deep = NetAugModel(res, example, width_mults=(1.0, 2.0), depth={"layer1": 1, "layer3": 2})
print(deep.max_depths)

deep.set_random(rng)
deep.set_depths({"layer3.1": 2})
deep.set_base()
assert type(deep.export()) is type(res)
```

- Each key names a module path. A plain `nn.Sequential` container selects its last block. You cannot repeat parameterless modules.
- Each target block must preserve input shape and run once per forward pass.

## 4. Switch widths and run one step (`netaug_step`)

```python
model.set_base()
model.set_max()
model.set_random(rng)
model.set_random(rng, granularity="global")
model.set_width(1.5)
n_params = model.num_active_params()
model.set_sizes(model.base_sizes)
assert model.mode == "custom"

model.set_base()
with model.mode_ctx("max"):
    wide_out = model(example)
assert model.mode == "base"

state = model.state()
```

For multi-GPU training, pass a `random.Random` with the same seed on each process. `netaug_step` runs forward and backward passes only; you call `optimizer.step()`.

```python
model.train()
base_loss, aug_loss = netaug_step(
    model, images, labels, criterion,
    alpha=1.0,
    augment=True,
    generator=rng,
    granularity="group",
)
optimizer.step()
optimizer.zero_grad()
```

## 5. Sort channels (`sort_channels`)

Call `sort_channels` between epochs to move important channels to the front. Pass `optimizer` to reorder momentum states, and pass `extra_models` for EMA copies. Continue training after sorting; do not sort right before export. See [design.en.md Section 5](../explanation/design.en.md#5-channel-sorting) and [official_diff.en.md](../reference/official_diff.en.md).

```python
import copy
from collections import Counter

ema = copy.deepcopy(model)
perms = model.sort_channels(optimizer=optimizer, extra_models=[ema])

kinds = model.group_kinds()
print(Counter(info.kind for info in kinds.values()))
perms = model.sort_channels(optimizer=optimizer, extra_models=[ema], scope="inner")
assert set(perms) == {g for g, info in kinds.items() if info.kind == "inner"}
```

## 6. Recalibrate BN and export (`recalibrate_bn`, `export`)

Re-estimate BN running statistics on unaugmented training data before evaluation or export. All widths share BN buffers, so calibrate other widths or depths on a copy.

```python
calib = [imgs for imgs, _ in fake_loader]
recalibrate_bn(model, calib, num_batches=100)

deploy = model.export().eval()
assert type(deploy) is type(tiny)

wide = copy.deepcopy(model)
wide.set_width(2.0)
recalibrate_bn(wide, calib, sizes=list(wide.active_sizes))
deploy_x2 = wide.export(wide.active_sizes).eval()

deep_eval = copy.deepcopy(deep)
recalibrate_bn(deep_eval, calib, depths=deep_eval.max_depths)
deploy_deep = deep_eval.export(deep_eval.base_sizes, deep_eval.max_depths).eval()
assert not any(type(m).__module__.startswith("torchnetaug") for m in deploy_deep.modules())
```

## 7. Build a manual channel graph (`analyze`, `ChannelGraph`)

When `torch.fx` cannot trace a model (`TraceError`), build a `ChannelGraph` manually and pass `graph=` to `NetAugModel`. See [design.en.md Section 2](../explanation/design.en.md#2-channel-groups).

```python
from torchnetaug import analyze, ChannelGraph, LayerRole

graph = analyze(tiny, example)
print(len(graph.free_groups()), "/", graph.num_groups, "groups can be augmented")

net = nn.Sequential(
    nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
    nn.Conv2d(8, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 10),
)
manual = ChannelGraph(
    group_sizes=[3, 8, 16, 10],
    group_fixed=[True, False, False, True],
    layers={
        "0": LayerRole("dense", in_groups=(0,), out_group=1),
        "1": LayerRole("member", in_groups=(1,)),
        "3": LayerRole("dense", in_groups=(1,), out_group=2),
        "4": LayerRole("member", in_groups=(2,)),
        "8": LayerRole("dense", in_groups=(2,), out_group=3),
    },
)
auto = analyze(net, torch.randn(1, 3, 16, 16))
assert (auto.group_sizes, auto.group_fixed, auto.layers) == (manual.group_sizes, manual.group_fixed, manual.layers)

wrapped = NetAugModel(net, graph=manual, width_mults=(1.0, 2.0))
print(wrapped.max_sizes)
```

## 8. Supported scope

| Item | Description |
|---|---|
| Augmented | `nn.Conv2d` (normal and depthwise), 2D `nn.Linear`, BatchNorm, and standard ops between them |
| Not augmented | Grouped conv, GroupNorm/LayerNorm, channel shuffle, `Conv1d`/`Conv3d`, and others; channels keep original width ([design.en.md Section 2.2](../explanation/design.en.md#22-whitelist-analysis)) |
| Memory | Max-width parameters scale by about `max(width_mults)²` (about 9× for `(1.0, 2.0, 3.0)`) |

## 9. Other public functions

| Function | Purpose |
|---|---|
| `check_plain(model)` | Raises `TypeError` when the model already holds torchnetaug dynamic layers. `NetAugModel` and `analyze` call it first |
| `inner_only_graph(model, example_inputs)` | Returns a `ChannelGraph` where only `inner` groups stay augmentable. Other groups keep their base width |
| `inplace_distill_step(model, inputs, targets, criterion)` | Runs one inplace distillation step with Sandwich sampling. The max-width network trains on labels, and the base model and random augmented networks train on its KL soft targets. Returns `(max_loss, base_loss)` |
| `sort_channels_by_bn_gamma(model, optimizer)` | Sorts channels by the absolute gamma of the last BN in each group. Groups without a BN use the L1 importance of their readers |
