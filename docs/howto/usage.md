# torchnetaug 操作指南與 API 參考

**繁體中文** | [English](usage.en.md)

本文件說明如何在實際 PyTorch 專案中使用 `torchnetaug` 包裝模型、訓練、排序、校正 BN 與匯出。專案結論與快速開始見 [README.md](../../README.md)。

## 重點

1. **包裝**：`NetAugModel` 複製原始模型，把可增強的層換成動態層，base 模型的輸出不變（第 1 節）。
2. **訓練**：每一步呼叫 `netaug_step`，它對 base loss 與乘上 α 的增強 loss 各做一次反向傳播，梯度累加到共用權重（第 4 節）。
3. **排序**：`sort_channels` 依重要度重排通道，不改變最大寬度網路的函數（第 5 節）。
4. **部署**：訓練後先用 `recalibrate_bn` 重新估計 BN 統計值，再用 `export` 取得普通 PyTorch 模型（第 6 節）。
5. **限制**：只接受普通 `torch.nn` 層組成的模型，支援的層見第 8 節。

## 1. 包裝模型（`NetAugModel`）

`NetAugModel` 會複製原始模型並將可增強的層替換為動態層，原始權重放在前段。因此在 base 模式下，輸出與原始模型完全一致。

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

| 屬性 | 意義 |
|---|---|
| `model.model` | 動態模型（原始模型的副本，部分層換成動態層） |
| `model.graph` | 通道分析結果 `ChannelGraph` |
| `model.base_sizes` / `model.max_sizes` / `model.choices` | 每個群組的原始寬度、最大寬度、可選寬度 |
| `model.active_sizes` / `model.mode` | 目前的寬度與模式（`"base"`、`"max"`、`"random"`、`"custom"`） |
| `model.base_depths` / `model.max_depths` / `model.active_depths` | 每個深度增強點的額外 block 數 |

## 2. 自行組合網路

用普通的 `torch.nn` 層照常撰寫 `__init__` 與 `forward` 即可，不需手寫排序或寬度切換邏輯。不要傳入已含動態層的模型，否則會得到 `TypeError`。

```python
class Branches(nn.Module):
    """兩條分支在通道維度 concat。"""
    def __init__(self, c_in, c):
        super().__init__()
        self.a = nn.Sequential(nn.Conv2d(c_in, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.b = nn.Sequential(nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())

    def forward(self, x):
        return torch.cat([self.a(x), self.b(x)], dim=1)


class SepResidual(nn.Module):
    """depthwise + pointwise，加上殘差。"""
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

## 3. 深度增強（`depth=`）

在指定的 block 後加入 `k` 個額外 block。增強網路隨機執行前 `0..k` 個，base 模型一個都不執行。原理見 [design.md 第 7 節](../explanation/design.md#7-深度增強)。

```python
res = torchvision.models.resnet18(num_classes=10)
deep = NetAugModel(res, example, width_mults=(1.0, 2.0), depth={"layer1": 1, "layer3": 2})
print(deep.max_depths)

deep.set_random(rng)
deep.set_depths({"layer3.1": 2})
deep.set_base()
assert type(deep.export()) is type(res)
```

- 鍵為模組路徑；指向 `nn.Sequential` 容器時代表最後一個 block。無參數模組不能重複。
- 目標 block 必須維持輸入形狀且每次 forward 只執行一次，否則拋出 `ValueError`。

## 4. 切換寬度與單步訓練（`netaug_step`）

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

多 GPU 訓練時，各行程傳入**相同種子**的 `random.Random` 即可抽到相同增強網路。`netaug_step` 只負責 forward 與 backward，由你呼叫 `optimizer.step()`。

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

## 5. 通道排序（`sort_channels`）

在 epoch 之間將重要通道移至前段。傳入 `optimizer` 會同步重排動量狀態；`extra_models`（如 EMA）套用同一組排列。排序後請繼續訓練，不要在匯出前才排序。原理見 [design.md 第 5 節](../explanation/design.md#5-通道排序)，官方對照見 [official_diff.md](../reference/official_diff.md)。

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

## 6. BN 重新校正與匯出（`recalibrate_bn`、`export`）

評估或匯出前，在關掉資料增強的訓練資料上重新估計 BN 統計值。所有寬度共用 BN 緩衝區，評估其他寬度或深度時請在副本上校正。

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

## 7. 手動建立通道圖（`analyze`、`ChannelGraph`）

若模型無法被 `torch.fx` 追蹤（`TraceError`），可手動建立 `ChannelGraph` 傳給 `NetAugModel(graph=...)`。定義見 [design.md 第 2 節](../explanation/design.md#2-通道群組)。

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

## 8. 支援範圍

| 項目 | 說明 |
|---|---|
| 會被增強 | `nn.Conv2d`（一般與 depthwise）、2D 輸入的 `nn.Linear`、BatchNorm，以及它們之間的常見運算 |
| 不會被增強 | 分組卷積、GroupNorm/LayerNorm、channel shuffle、`Conv1d`/`Conv3d` 等；對應通道維持原寬度（完整清單見 [design.md 第 2.2 節](../explanation/design.md#22-白名單分析)） |
| 記憶體 | 最大寬度網路的參數量約為 base 模型的 `max(width_mults)²` 倍，例如 `(1.0, 2.0, 3.0)` 約 9 倍 |

## 9. 其他公開函式

| 函式 | 用途 |
|---|---|
| `check_plain(model)` | 模型已含 torchnetaug 的動態層時丟出 `TypeError`。`NetAugModel` 與 `analyze` 會先呼叫它 |
| `inner_only_graph(model, example_inputs)` | 回傳只保留 `inner` 群組可增強的 `ChannelGraph`，其他群組固定在 base 寬度 |
| `inplace_distill_step(model, inputs, targets, criterion)` | 執行一步原位蒸餾（三明治取樣規則）：最大寬度網路用標籤訓練，base 模型與隨機子網路用它的 KL 軟目標訓練。回傳 `(max_loss, base_loss)` |
| `sort_channels_by_bn_gamma(model, optimizer)` | 依每個群組最後一個 BN 的 gamma 絕對值排序通道；沒有 BN 的群組改用讀取者的 L1 重要度 |
