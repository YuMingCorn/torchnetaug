# torchnetaug

[繁體中文](README.md) | **English**

Pure PyTorch implementation of [Network Augmentation (NetAug)](https://arxiv.org/abs/2110.08890) (Cai et al., ICLR 2022). It embeds the base model in wider shared-weight networks during training and exports the original model class with zero inference overhead.

## Conclusion and scope

1. **Correct implementation**: Correctness and doc tests verify forward outputs, gradients (Eq. 2), channel sorting, and export against plain PyTorch models.
2. **No material gain on our CIFAR setup**: across CIFAR-10 (3 seeds) and CIFAR-100 (8 seeds, TinyResNet, 40 epochs), no NetAug setting beats the baseline. Training the baseline for 40 more epochs gains +1.54 percentage points with less compute. On stride-8 MobileNetV2 (seed 0), the equal-time 110-epoch baseline (71.87%) also beats every NetAug and inplace distillation setting (68.71%–71.02%).
3. **Scope boundary**: results cover CIFAR, 40 epochs, TinyResNet, and 32×32 MobileNetV2 only. The paper's gains come from 150-epoch ImageNet training on MobileNet-class models.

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

Paired test-accuracy difference of the base model against the same-seed baseline (percentage points). See [experiments.en.md](docs/explanation/experiments.en.md).

| Setting | Paired difference | Reading |
|---|---|---|
| CIFAR-10, width augmentation (3 seeds) | +0.15 ± 0.74 | Within noise |
| CIFAR-10, depth augmentation (3 seeds) | −0.05 ± 0.29 | Within noise |
| CIFAR-100 ×0.25, NetAug (8 seeds) | −0.14 [−0.76, +0.49] | No material gain |
| CIFAR-100 ×0.5, NetAug (8 seeds) | +0.46 [−0.61, +1.52] | Inconclusive |
| CIFAR-100 ×1, NetAug (8 seeds) | −0.10 [−0.90, +0.69] | Inconclusive |
| CIFAR-100 ×0.25, baseline 80 epochs (8 seeds) | **+1.54 [+0.85, +2.24]** | Gain |

## Documentation map (Diátaxis)

| Category | Document | Content |
|---|---|---|
| How-to | [usage.en.md](docs/howto/usage.en.md) | Full API, custom networks, depth aug, channel sorting, BN calibration, and export |
| Explanation | [audit_and_improvements.en.md](docs/explanation/audit_and_improvements.en.md) | Code audit, official parity gaps, and KL-loss inplace distillation analysis |
| Explanation | [experiments.en.md](docs/explanation/experiments.en.md) | Full CIFAR-10/100 results, sorting ablation figures, and reproduction commands |
| Explanation | [experiment_plan.en.md](docs/explanation/experiment_plan.en.md) | Stride-8 MobileNetV2 focused suite plan and seed 0 results |
| Explanation | [design.en.md](docs/explanation/design.en.md) | Channel-group analysis, sorting proofs, and correctness test chain |
| Reference | [official_diff.en.md](docs/reference/official_diff.en.md) | 20-item line-by-line comparison with MIT HAN Lab's `tinyml` |
| Reference | [glossary.md](docs/reference/glossary.md) / [netaug_paper.md](docs/reference/netaug_paper.md) | Bilingual glossary and paper/official-code notes |

## Install and verify

Requires Python 3.10+ and PyTorch 2.4+.

```bash
uv sync                                                       # Dev environment
pip install -e .                                              # Package only
uv run pytest                                                 # correctness, doc-example, and standards tests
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
