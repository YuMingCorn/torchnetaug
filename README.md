# torchnetaug

**繁體中文** | [English](README.en.md)

以純 PyTorch 實作 [Network Augmentation（NetAug）](https://arxiv.org/abs/2110.08890)（Cai et al., ICLR 2022）。訓練時把 base 模型放進共用權重的較寬網路，推論時匯出原模型類別且零額外成本。本專案實驗研究已於 2026-12-13 收尾封存。

## 結論與適用邊界

1. **實作符合論文定義。** 正確性與文件測試驗證前向、梯度（論文 Eq. 2）、通道排序與匯出皆符合論文規格。
2. **本專案 CIFAR 實驗未見淨增益。** 在 CIFAR-10（3 seed）與 CIFAR-100（8 seed，TinyResNet 40 epoch）中，沒有任何 NetAug 設定在 95% 信賴區間勝過同 seed baseline；baseline 多訓 40 epoch 反而提升 +1.54 個百分點且計算量更低。在收尾的步幅 8 MobileNetV2 聚焦實驗（seed 0）中，110 epoch 等時 baseline（71.87%、18.80 分鐘）也高於所有 NetAug 與原位蒸餾實驗組（68.71% 至 71.02%）。
3. **適用邊界限於 CIFAR 短訓與小型架構。** 結論僅涵蓋 CIFAR、40 至 110 epoch、TinyResNet 與 32×32 MobileNetV2。論文增益來自 ImageNet 150 epoch 的 MobileNet 類模型，本專案未重現該規模。

## 30 秒上手

```python
import random, torch, torch.nn as nn, torchvision
from torchnetaug import NetAugModel, netaug_step, recalibrate_bn

tiny = torchvision.models.mobilenet_v2(width_mult=0.35, num_classes=10)
example = torch.randn(2, 3, 32, 32)
model = NetAugModel(tiny, example, width_mults=(1.0, 2.0, 3.0))
optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
criterion, rng = nn.CrossEntropyLoss(), random.Random(0)
loader = [(torch.randn(8, 3, 32, 32), torch.randint(0, 10, (8,))) for _ in range(2)]

model.train()
for images, labels in loader:
    netaug_step(model, images, labels, criterion, alpha=1.0, generator=rng)
    optimizer.step()
    optimizer.zero_grad()

recalibrate_bn(model, [imgs for imgs, _ in loader])
deploy = model.export().eval()
assert type(deploy) is torchvision.models.MobileNetV2
```

## 主要實驗結果

以下列出 base 模型相對同 seed baseline 的測試準確率差異（百分點）。完整數據、聚焦實驗圖表與重現指令見 [experiments.md](docs/explanation/experiments.md)。

| 設定 | 差異（百分點） | 判讀 |
|---|---|---|
| CIFAR-10 寬度增強（3 seed） | +0.15 ± 0.74 | 雜訊內 |
| CIFAR-10 深度增強（3 seed） | −0.05 ± 0.29 | 雜訊內 |
| CIFAR-100 ×0.25 NetAug（8 seed） | −0.14 [−0.76, +0.49] | 沒有實質增益 |
| CIFAR-100 ×0.5 NetAug（8 seed） | +0.46 [−0.61, +1.52] | 無法判定 |
| CIFAR-100 ×1 NetAug（8 seed） | −0.10 [−0.90, +0.69] | 無法判定 |
| CIFAR-100 ×0.25 baseline 80 epoch（8 seed） | **+1.54 [+0.85, +2.24]** | 有增益 |
| CIFAR-100 步幅 8 MobileNetV2 最佳 NetAug `inner_nosort`（seed 0） | +0.27（對等時 baseline −1.19） | 單 seed 觀察，低於等時 baseline |
| CIFAR-100 步幅 8 MobileNetV2 原位蒸餾 `distill`（seed 0） | +0.61（對等時 baseline −0.85） | 單 seed 觀察，低於等時 baseline |

## 文件導覽（Diátaxis）

| 類別 | 文件 | 內容 |
|---|---|---|
| 操作指南（How-to） | [usage.md](docs/howto/usage.md) | 完整 API、自訂網路、深度增強、通道排序、BN 校正與匯出 |
| 原理與分析（Explanation） | [experiments.md](docs/explanation/experiments.md) | CIFAR-10、CIFAR-100、排序消融與步幅 8 聚焦實驗結果、圖表與重現指令 |
| 原理與分析（Explanation） | [experiment_plan.md](docs/explanation/experiment_plan.md) | 步幅 8 MobileNetV2 聚焦實驗事前協議、實驗組設計與歸檔紀錄 |
| 原理與分析（Explanation） | [audit_and_improvements.md](docs/explanation/audit_and_improvements.md) | 程式碼稽核、官方差異摘要與原位蒸餾收尾分析 |
| 原理與分析（Explanation） | [design.md](docs/explanation/design.md) | 通道群組分析、排序數學證明與正確性測試鏈 |
| 參考資料（Reference） | [official_diff.md](docs/reference/official_diff.md) | 與官方實作（`tinyml`）的 20 項逐行對照 |
| 參考資料（Reference） | [glossary.md](docs/reference/glossary.md) / [netaug_paper.md](docs/reference/netaug_paper.md) | 中英術語表、論文與官方實作筆記 |

## 安裝與驗證

需要 Python 3.10 以上與 PyTorch 2.4 以上。

```bash
uv sync
pip install -e .
uv run pytest
uv run python scripts/check_standards.py --changed --with-ruff
```

## 引用與授權

```bibtex
@inproceedings{cai2022network,
    title={Network Augmentation for Tiny Deep Learning},
    author={Han Cai and Chuang Gan and Ji Lin and Song Han},
    booktitle={International Conference on Learning Representations},
    year={2022},
    url={https://openreview.net/forum?id=TYw3-OlrRm-}
}
```

本套件採 MIT 授權（見 [LICENSE](LICENSE)）。論文 PDF 副本在 [docs/reference/papers/](docs/reference/papers/)；官方實作見 <https://github.com/mit-han-lab/tinyml/tree/master/netaug>。
