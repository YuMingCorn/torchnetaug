# Code Audit, Official Parity Gaps, and Improvement Directions

[繁體中文](audit_and_improvements.md) | **English**

This document reports the final code audit of `torchnetaug`, the key behavioral gaps against MIT HAN Lab's `tinyml`, and an analysis of KL-loss inplace distillation.

## Key points

1. **Correct code**: Static checks and all tests pass. The audit found no critical defect that violates the paper definition (Section 1).
2. **Speed bottleneck**: Each NetAug step takes 2.6 to 4.3 times as long as baseline. GPU compute on the wide network causes this (Section 1).
3. **Official gaps**: Four gaps matter most for training: the two-stage schedule, separate multiplier lists, whole-network initialization, and the BN statistics policy (Section 2).
4. **Inplace distillation**: It needs the Sandwich Rule. It cannot replace random sampling alone (Section 3).
5. **Next step**: Compare inplace distillation with longer baseline training under the same GPU time (Section 4).

## 1. Code defect audit

The audit covers `src/torchnetaug/` and `examples/`. Static checks (`uvx ruff check src examples tests`, `uvx ty check`) and all tests (`uv run pytest`) pass. We found no critical defect that violates the NetAug paper definition.

The audit identified these minor issues and design boundaries:

| Area | Location | Finding and impact | Status |
|---|---|---|---|
| Static typing | `tests/test_standards.py:11` | Runtime `sys.path.insert` hid `check_standards` from `ty check`. Adding `extra-paths = ["scripts"]` in `pyproject.toml` fixed the diagnostic. | Fixed |
| Init scale | `src/torchnetaug/netaug.py:250-265` | `_widen()` initializes dynamic layers with max-width fan-in and copies base weights to the front. New channels start smaller by about `sqrt(max_mult)`, so TinyResNet sorting rarely moves them into base. | Design boundary (`--init max` overrides) |
| Single-stage sampling | `src/torchnetaug/netaug.py:181-188, 391-409` | All free groups share one `width_mults` list. `netaug_step(..., sample_scope="inner")` and `inner_only_graph()` now freeze outer groups when needed. | Supported via helpers |
| DDP sync | `src/torchnetaug/train.py:132`, `src/torchnetaug/netaug.py:809-822` | `netaug_step` unwraps `.module`, but sampling sync relies on matched RNG seeds. `sort_channels` does not broadcast permutations across ranks, and DDP remains untested. | Unverified limit |
| Supported layers | `src/torchnetaug/graph.py:438-473` | Only dense or depthwise `nn.Conv2d`, 2D `nn.Linear`, and BatchNorm widen. Other ops stay conservatively fixed, which preserves correctness but narrows augmentation. | Design boundary |

### Per-step GPU compute breakdown

We benchmarked 20 steps on a local CUDA GPU with MobileNetV2 width 0.35, batch 128, and 32×32 inputs:

- `baseline`: 10.12 ms per step.
- `netaug_step`: 43.64 ms per step, or 4.31× slower.
- Width switching (`set_base`, `set_random`, `set_base`): 2.56 ms per step, or 5.9% of total step time.

The slowdown comes from GPU compute on 2×–3× wider layers, not from Python wrapper overhead. The paper's +16.7% figure reflects 16-GPU ImageNet training with heavier data loading, communication, and a smaller 2.6× width cap.

## 2. Key gaps against the official implementation

See [official_diff.en.md](../reference/official_diff.en.md) for the 20-item line-by-line table. Four recipe and structural gaps affect training behavior the most:

1. **Two-stage augmentation schedule**: the official code freezes outer widths in the second half (`stop_aug_w_epoch: 75`), keeps sampling expand ratios, and stops sorting. Our experiments sample all groups throughout training by default.
2. **Separate width and expand lists**: the official code uses distinct multiplier lists for trunk widths and expand ratios. `torchnetaug` applies one `width_mults` list to all free groups.
3. **Max-width initialization**: the official code applies `kaiming_uniform` to the full max-width model. Our wrapper preserves original base weights by default unless you pass `--init max`.
4. **BN running-stats policy**: the official code updates BN running stats during augmented passes and recalibrates before every epoch validation. Our wrapper pauses BN stat updates in augmented passes by default (`update_bn_in_aug=False`).

## 3. Improvement directions and KL-loss inplace distillation

### Should extra supervision use KL loss?

First, separate the two methods. The NetAug paper ([arXiv:2110.08890](https://arxiv.org/abs/2110.08890)) uses a **joint hard-label loss** `L(base, y) + alpha * L(aug, y)` with no KL divergence. Guiding the base model with KL divergence from a wider sub-network is **Inplace Distillation**. Universally Slimmable Networks ([arXiv:1903.05134](https://arxiv.org/abs/1903.05134)) and BigNAS ([arXiv:2003.11142](https://arxiv.org/abs/2003.11142)) introduced that method.

We ran an initial-weight gradient probe on MobileNetV2 width 0.35 on CUDA:

| Extra gradient source | Cosine vs base gradient | Norm ratio vs base | Interpretation |
|---|---|---|---|
| Random wide hard-label loss (current NetAug) | 0.055 | 1.36 | Pulls base weights nearly orthogonally at 1.36× scale, destabilizing early MobileNetV2 training |
| Max-width KL divergence (inplace distillation) | −0.029 | 0.06 | Untrained max-width logits stay near uniform, so KL gradients stay tiny and non-destructive early |

Inplace distillation cannot simply replace random sampling on its own. It requires the **Sandwich Rule** for three reasons:

- Under per-group random sampling, exported ×3 models trail standalone models by 7.0 to 20.5 percentage points (see [experiments.en.md](experiments.en.md#43-exported-wide-models)).
- An under-trained wide model produces weak soft targets, so KL divergence passes noise instead of useful dark knowledge.
- The Sandwich Rule updates the max-width model, the base model, and random sub-networks at every step. That makes the max-width teacher reliable, but raises compute to at least 3 forward-backward passes per step.

### Comparison of four improvement routes

| Route | Core change | Problem addressed | Compute cost | Main risk |
|---|---|---|---|---|
| 1. Match official two-stage recipe | Separate `inner` and trunk schedules, stop outer width aug halfway, add label smoothing and 150 epochs | Tests whether short training and single-stage sampling caused the null CIFAR result | Medium (faster second half) | May still show no gain on 32×32 CIFAR and TinyResNet |
| 2. Inplace distillation + Sandwich Rule | Train max-width on hard labels and distill soft targets via KL loss into base and random sub-networks | Reduces MobileNetV2 gradient conflict and turns wide capacity into explicit soft supervision | High (3+ passes per step) | Departs from pure NetAug and increases wall-clock cost |
| 3. NetAug + external teacher KD | Keep hard-label NetAug and add temperature-scaled KL loss from a converged external teacher | Paper Table 2 shows external KD and NetAug stack additively | High (requires teacher forward) | Needs a strong external teacher and may hurt transfer tasks |
| 4. Fix architecture and scale match | Adjust MobileNetV2 initial strides for 32×32 inputs or test on ImageNet-scale data | Removes stride-32 collapse to 1×1 feature maps | Scales with dataset | Full 150-epoch ImageNet exceeds a single 8 GB GPU |

## 4. Recommended discussion order

1. We implemented `inplace_distill_step()` and stride-8 MobileNetV2, and ran the seed 0 suite in [experiment_plan.en.md](experiment_plan.en.md).
2. In that run, `distill` reached 71.02% in 29.14 minutes, while 110-epoch `baseline_long` reached 71.87% in 18.80 minutes. The main conclusion stays unchanged.
