# torchnetaug

[繁體中文](README.md) | **English**

Pure PyTorch implementation of [Network Augmentation (NetAug)](https://arxiv.org/abs/2110.08890) (Cai et al., ICLR 2022). It trains a base model inside wider shared-weight networks and exports the original model class with zero inference overhead. The experimental study closed on 2026-12-13.

## Conclusion and scope

1. **Implementation matches the paper.** Correctness and doc tests verify forward outputs, gradients (Eq. 2), channel sorting, and export against plain PyTorch models.
2. **CIFAR experiments show no net gain.** Across CIFAR-10 (3 seeds) and CIFAR-100 (8 seeds, TinyResNet, 40 epochs), no NetAug setting beats the baseline. Training the baseline for 40 more epochs gains +1.54 points with less compute. On the stride-8 MobileNetV2 focused suite (seed 0), the 110-epoch equal-time baseline reaches 71.87% in 18.80 minutes. Every NetAug and inplace distillation arm scores 68.71% to 71.02%.
3. **Findings stay bounded to short CIFAR runs.** Results cover CIFAR, 40 to 110 epochs, TinyResNet, and 32×32 MobileNetV2 only. The paper's gains come from 150-epoch ImageNet runs on MobileNet-class models.

## 30-second quickstart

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

## Main results

Base model test-accuracy difference against the same-seed baseline (percentage points). See [experiments.en.md](docs/explanation/experiments.en.md) for full tables, focused suite figures, and reproduction commands.

| Setting | Difference (points) | Reading |
|---|---|---|
| CIFAR-10, width augmentation (3 seeds) | +0.15 ± 0.74 | Within noise |
| CIFAR-10, depth augmentation (3 seeds) | −0.05 ± 0.29 | Within noise |
| CIFAR-100 ×0.25, NetAug (8 seeds) | −0.14 [−0.76, +0.49] | No material gain |
| CIFAR-100 ×0.5, NetAug (8 seeds) | +0.46 [−0.61, +1.52] | Inconclusive |
| CIFAR-100 ×1, NetAug (8 seeds) | −0.10 [−0.90, +0.69] | Inconclusive |
| CIFAR-100 ×0.25, baseline 80 epochs (8 seeds) | **+1.54 [+0.85, +2.24]** | Gain |
| CIFAR-100 stride-8 MobileNetV2 best NetAug `inner_nosort` (seed 0) | +0.27 (−1.19 vs equal-time baseline) | Single-seed reading, below equal-time baseline |
| CIFAR-100 stride-8 MobileNetV2 inplace distillation `distill` (seed 0) | +0.61 (−0.85 vs equal-time baseline) | Single-seed reading, below equal-time baseline |

## Documentation map (Diátaxis)

| Category | Document | Content |
|---|---|---|
| How-to | [usage.en.md](docs/howto/usage.en.md) | Full API, custom networks, depth aug, channel sorting, BN calibration, and export |
| Explanation | [experiments.en.md](docs/explanation/experiments.en.md) | CIFAR-10, CIFAR-100, sorting ablation, and stride-8 focused suite results, figures, and commands |
| Explanation | [experiment_plan.en.md](docs/explanation/experiment_plan.en.md) | Archived pre-registered protocol and arm design for the stride-8 MobileNetV2 focused suite |
| Explanation | [audit_and_improvements.en.md](docs/explanation/audit_and_improvements.en.md) | Code audit, official parity gaps, and inplace distillation closeout analysis |
| Explanation | [design.en.md](docs/explanation/design.en.md) | Channel-group analysis, sorting proofs, and correctness test chain |
| Reference | [official_diff.en.md](docs/reference/official_diff.en.md) | 20-item line-by-line comparison with MIT HAN Lab's `tinyml` |
| Reference | [glossary.md](docs/reference/glossary.md) / [netaug_paper.md](docs/reference/netaug_paper.md) | Bilingual glossary and paper/official-code notes |

## Install and verify

Requires Python 3.10+ and PyTorch 2.4+.

```bash
uv sync
pip install -e .
uv run pytest
uv run python scripts/check_standards.py --changed --with-ruff
```

## Citation and license

```bibtex
@inproceedings{cai2022network,
    title={Network Augmentation for Tiny Deep Learning},
    author={Han Cai and Chuang Gan and Ji Lin and Song Han},
    booktitle={International Conference on Learning Representations},
    year={2022},
    url={https://openreview.net/forum?id=TYw3-OlrRm-}
}
```

MIT license (see [LICENSE](LICENSE)). Local paper PDF: [docs/reference/papers/](docs/reference/papers/). Official code: <https://github.com/mit-han-lab/tinyml/tree/master/netaug>.
