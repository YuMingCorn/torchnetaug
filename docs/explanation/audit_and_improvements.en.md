# Code audit, official parity gaps, and improvement routes

[繁體中文](audit_and_improvements.md) | **English**

This document reports the code audit of `torchnetaug`, the key behavioral gaps against MIT HAN Lab's `tinyml`, and the final evaluation of inplace distillation. The study closed on 2026-12-13. See [Section 5 of experiments.en.md](experiments.en.md#5-stride-8-mobilenetv2-focused-suite-seed-0-colab-l4) for focused suite results and [glossary.md](../reference/glossary.md) for terms.

## Key points

1. **Core code matches the paper definition.** Static checks and automated tests pass, with no critical defect against the paper (Section 1).
2. **Wide-network GPU compute causes the slowdown.** Each NetAug step takes 2.6 to 4.3 times a baseline step, while width switching takes 5.9% (Section 1).
3. **Four official recipe gaps drive training behavior.** They are the two-stage schedule, separate multiplier lists, full max-width initialization, and the BN running statistics policy (Section 2).
4. **Inplace distillation requires Sandwich sampling.** Replacing random sampling with KL loss alone produces unreliable soft targets (Section 3).
5. **The equal-time baseline wins at closeout.** On stride-8 MobileNetV2 (seed 0), the 110-epoch equal-time baseline reaches 71.87% in 18.80 minutes. It beats every NetAug and inplace distillation arm (Section 4).

## 1. Code defect audit

The audit covers `src/torchnetaug/` and `examples/`. `uvx ruff check src examples tests`, `uvx ty check`, and `uv run pytest` all pass without critical defects against the NetAug paper.

Minor items and design boundaries from the audit:

| Area | Location | Finding and impact | Status |
|---|---|---|---|
| Static typing | `tests/test_standards.py:11` | Runtime `sys.path.insert` hid `check_standards` from `ty check`. Adding `extra-paths = ["scripts"]` in `pyproject.toml` fixed it. | Fixed |
| Init scale | `src/torchnetaug/netaug.py:250-265` | `_widen()` initializes dynamic layers at max fan-in and copies base weights to the front. Added channels start smaller by about `sqrt(max_mult)`, so TinyResNet sorting rarely moves them into base. | Design boundary (`--init max` overrides) |
| Single-stage sampling | `src/torchnetaug/netaug.py:181-188, 391-409` | All free groups share one `width_mults` list. `netaug_step(..., sample_scope="inner")` and `inner_only_graph()` now fix outer groups when needed. | Supported via helpers |
| DDP sync | `src/torchnetaug/train.py:132`, `src/torchnetaug/netaug.py:809-822` | `netaug_step` unwraps `.module`, but sampling sync relies on matched RNG seeds. `sort_channels` does not broadcast permutations across ranks, and DDP remains untested. | Unverified limit |
| Supported layers | `src/torchnetaug/graph.py:438-473` | Only dense or depthwise `nn.Conv2d`, 2D `nn.Linear`, and BatchNorm widen. Other operations stay fixed to preserve correctness. | Design boundary |

### Per-step GPU compute breakdown

We measured 20 steps on a local CUDA GPU using MobileNetV2 width 0.35, batch 128, and 32×32 inputs:

- `baseline` takes 10.12 ms per step.
- `netaug_step` takes 43.64 ms per step (4.31× slower).
- Width switching (`set_base`, `set_random`, `set_base`) takes 2.56 ms per step, or 5.9% of step time.

GPU compute on 2× to 3× wider layers causes the 2.6× to 4.3× slowdown, not Python wrapper overhead. The paper's +16.7% overhead reflects 16-GPU ImageNet runs with heavier data loading, communication, and a 2.6× width cap.

## 2. Key gaps against the official implementation

See [official_diff.en.md](../reference/official_diff.en.md) for the 20-item comparison. Four gaps affect training behavior most:

1. **Two-stage augmentation schedule.** Official training fixes outer widths in the second half (`stop_aug_w_epoch: 75`), keeps sampling expand channels, and stops sorting. Our earlier experiments sampled all groups throughout by default.
2. **Separate width and expand lists.** Official configs split trunk widths and expand multipliers (such as `[1.0, 1.8, 2.6]` and `[1.0, 1.6, 2.2, 2.8]` in `tinymbv2.sh`). `torchnetaug` applies one `width_mults` list by default.
3. **Full max-width initialization.** Official code applies `kaiming_uniform` to the full max-width network. `torchnetaug` keeps original base weights unless you pass `--init max`.
4. **BN running statistics policy.** Official code updates BN running statistics during augmented passes and recalibrates before every validation epoch. `torchnetaug` skips BN updates in augmented passes by default (`update_bn_in_aug=False`).

## 3. Improvement routes and KL inplace distillation

### Should extra supervision use KL loss?

The NetAug paper ([arXiv:2110.08890](https://arxiv.org/abs/2110.08890)) uses joint hard-label loss `L(base, y) + alpha * L(aug, y)` with no KL term. Universally Slimmable Networks ([arXiv:1903.05134](https://arxiv.org/abs/1903.05134)) and BigNAS ([arXiv:2003.11142](https://arxiv.org/abs/2003.11142)) introduced inplace distillation. That method distills soft targets from the max-width network into the base model and augmented networks.

We measured initial-weight gradients on MobileNetV2 width 0.35 on CUDA:

| Extra gradient source | Cosine vs base gradient | Norm ratio vs base | Interpretation |
|---|---|---|---|
| Random augmented network hard-label loss (NetAug) | 0.055 | 1.36 | Pulls base weights nearly orthogonally at 1.36× scale, destabilizing early MobileNetV2 steps |
| Max-width network KL divergence (inplace distillation) | −0.029 | 0.06 | Untrained max-width logits stay near uniform, keeping early KL gradients small |

Inplace distillation cannot replace random sampling alone. It requires Sandwich sampling for three reasons:

- Under per-group random sampling, exported ×3 models trail standalone models by 7.0 to 20.5 points. See [Section 4.3 of experiments.en.md](experiments.en.md#43-exported-wide-models).
- An under-trained wide network outputs weak class probabilities, so KL divergence passes noise instead of useful signal.
- Sandwich sampling trains the max-width network, the base model, and random augmented networks every step. That yields a reliable teacher, but raises compute to at least 3 forward-backward passes per step.

### Comparison of four improvement routes

| Route | Core change | Problem addressed | Compute cost | Main risk |
|---|---|---|---|---|
| 1. Match official two-stage recipe | Separate `inner` and trunk schedules, stop outer width aug halfway, add label smoothing and 150 epochs | Tests whether short training and single-stage sampling caused null CIFAR results | Medium (faster second half) | May still yield no gain on 32×32 CIFAR and TinyResNet |
| 2. Inplace distillation with Sandwich sampling | Train max-width network on hard labels and distill KL soft targets (`stop_gradient`) to base and random augmented networks | Reduces early MobileNetV2 gradient conflict and adds soft supervision | High (3+ passes per step) | Departs from pure NetAug and raises wall-clock cost |
| 3. NetAug with external teacher KD | Keep hard-label NetAug and add temperature-scaled KL loss from a converged external teacher | Paper Table 2 shows external KD and NetAug stack | High (adds external teacher forward) | Needs a strong external teacher and may hurt transfer tasks |
| 4. Fix architecture stride and scale | Adapt MobileNetV2 strides for 32×32 inputs or test on ImageNet | Removes stride-32 collapse to 1×1 feature maps | Scales with dataset | Full 150-epoch ImageNet exceeds a single 8 GB GPU |

## 4. Closeout outcome

1. We implemented `inplace_distill_step()`, `sort_channels_by_bn_gamma()`, and stride-8 MobileNetV2, then ran all 8 arms for seed 0 on Colab L4 under [experiment_plan.en.md](experiment_plan.en.md).
2. Full results and `focused_suite.png` live in [Section 5 of experiments.en.md](experiments.en.md#5-stride-8-mobilenetv2-focused-suite-seed-0-colab-l4). `distill` reached 71.02% in 29.14 minutes, beating 40-epoch `baseline` (70.41%), while 110-epoch `baseline_long` reached 71.87% in 18.80 minutes. The study closes here without stage 2, and [README.en.md](../../README.en.md) stays unchanged.
