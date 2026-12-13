# torchnetaug experiment results and observations

[繁體中文](experiments.md) | **English**

Dates: 2026-11-19 (CIFAR-10), 2026-11-23 to 24 (CIFAR-100), 2026-11-27 (sorting ablation, Section 4.7), and 2026-12-11 (stride-8 MobileNetV2 focused suite, Section 5). This study closed on 2026-12-13 without stage 2. See [design.en.md](design.en.md) for code design and [experiment_plan.en.md](experiment_plan.en.md) for the pre-registered protocol. See [README.en.md](../../README.en.md) for the project conclusion and [glossary.md](../reference/glossary.md) for terms.

## 1. Key points

1. **NetAug did not raise base model test accuracy.** On CIFAR-10, the gain stays within +0.34 points, below seed noise. Across 8 seeds on CIFAR-100, no NetAug configuration has a 95% confidence interval above 0.
2. **Longer baseline training beats NetAug.** On TinyResNet ×0.25, an 80-epoch baseline gains +1.54 points (95% CI [+0.85, +2.24]) at 2× compute, below NetAug's 2.6× here. On stride-8 MobileNetV2 (seed 0), the 110-epoch equal-time baseline reaches 71.87% and beats every NetAug and inplace distillation arm (68.71% to 71.02%).
3. **Training accuracy rises without matching test gains.** Training accuracy rises by +0.7 to +1.3 points on CIFAR-10 and +1.16 points on CIFAR-100 ×1. Depth augmentation, channel sorting, official recipe options, and inplace distillation do not beat the equal-time baseline.
4. **Exported wide models trail standalone models of the same width.** On TinyResNet, exported wide models drop by 1.3 to 20.5 points. Stride-32 MobileNetV2 degrades under NetAug. Switching to stride 8 and inner-only widening removes severe collapse, yet results still trail the equal-time baseline.
5. **The implementation shows no defect against the paper.** Every exported model matches the dynamic model with zero output difference. In float64, channel sorting shifts max-width outputs by at most 5.6e-12.

```mermaid
flowchart LR
    Q["Why does NetAug not help?"] --> A["Unsuitable setup?<br/>Sections 4.1, 4.2, 5: underfitting and stride 8 still trail equal-time baseline"]
    Q --> B["Implementation error?<br/>Tests and Sections 4.3 to 4.5: no error found"]
    Q --> C["Method ineffective in this scope?<br/>Section 4.8: possible, untested on ImageNet"]
```

## 2. Common setup

| Item | Setting |
|---|---|
| Code | Branch `feat/torchnetaug`: CIFAR-10 width `941b37a`, depth `83e5073`, CIFAR-100 `f81bdfc`, sorting ablation `13a9f0e`, focused suite `06c8fdf` |
| Environment | Python 3.14.3, PyTorch 2.11.0+cu128, Windows 10, RTX 3060 Ti 8 GB (bf16); Colab Tesla T4 15 GB (CIFAR-100 second batch, fp16); Colab L4 (focused suite seed 0, fp16) |
| Model | TinyResNet (CIFAR ResNet-18 at 1/8 width: 8, 16, 32, 64 channels, 176,402 parameters, scaled by `--width`); MobileNetV2 0.35 (stride 32 in Sections 4.6 and 4.7, stride 8 in Section 5) |
| Training | 40 epochs, batch 128, Nesterov SGD (momentum 0.9), lr 0.1 cosine, weight decay 5e-4 (excluding BN and bias), random crop, horizontal flip, 16-bit autocast |
| NetAug | `width_mults=(1.0, 2.0, 3.0)`, `alpha=1.0`, per-group width sampling; Section 5 adds inner-only widening and inplace distillation |
| Evaluation | Re-estimate BN running statistics on 10,000 unaugmented training images before evaluation. Measure test accuracy on 10,000 test images and train accuracy on the first 10,000 training images |
| Comparison | Same-seed runs share base initialization and data order, so each run pairs with its same-seed baseline |

## 3. CIFAR-10

### 3.1 Width augmentation

Each setting runs 3 seeds. `+sort10` sorts channels every 10 epochs.

| Method | test acc (%) | train acc (%) | Paired difference (points) |
|---|---|---|---|
| baseline | 86.92 ± 0.35 | 91.90 ± 0.23 | — |
| netaug | 87.07 ± 0.39 | 92.70 ± 0.20 | +0.15 ± 0.74 (s0 +0.83, s1 +0.27, s2 −0.64) |
| netaug+sort10 | 87.26 ± 0.09 | 92.81 ± 0.23 | +0.34 ± 0.44 (s0 +0.76, s1 +0.37, s2 −0.11) |

Exported widths from NetAug compared with standalone models of the same width (test acc %):

| Width | Parameters | Trained alone | netaug export | netaug+sort10 export |
|---|---|---|---|---|
| ×1.0 | 176,402 | 86.92 ± 0.35 | 87.07 ± 0.39 | 87.26 ± 0.09 |
| ×1.5 | 395,350 | 89.27 ± 0.11 | 87.48 ± 0.25 | 88.00 ± 0.13 |
| ×2.0 | 701,466 | 90.46 ± 0.27 | 88.22 ± 0.16 | 88.48 ± 0.21 |
| ×2.5 | 1,094,750 | 91.27 ± 0.33 | 88.32 ± 0.31 | 88.49 ± 0.23 |
| ×3.0 | 1,575,202 | 91.62 ± 0.30 | 88.44 ± 0.18 | 88.50 ± 0.27 |

Key observations:

- The base gain stays below the standard deviation of the paired difference. One of the 3 seeds is negative for each method.
- Training accuracy rises by 0.7 to 1.3 percentage points in every seed. That fits reduced underfitting, yet test accuracy does not follow.
- Exported wide models from ×1.5 upward trail standalone models by 1.3 to 3.2 points, and the gap grows with width. Added channels get gradients only when sampling selects them.
- We did not reproduce the paper's +1.6-point gain on ImageNet MobileNetV2-Tiny at 150 epochs. The dataset, model, and length all differ. The official default stops outer width augmentation in the last 75 epochs and sorts every epoch. This run augments throughout and sorts every 10 epochs.

### 3.2 Channel sorting

- Across 9 sorts (3 seeds at epochs 10, 20, and 30), the largest max-width output change is 8.6e-6 against logits of 20 to 31. Sorting preserves the function on trained weights.
- **None of the 9 sorts moved any channel into the base model.** PyTorch default initialization scales added channels by max input width, so new weights start smaller. In `layers.0.conv1`, weight standard deviation is 0.070 in base channels and 0.039 in added channels. Before training, minimum base importance already equals 1.06 to 1.19 times maximum added importance, and base channels receive gradients every step.
- Sorting only changes which channels intermediate widths keep (168 to 188 of 720 channels at ×2 swap before training). Thus `+sort10` slightly helps wider exports (×1.5 +0.52, ×2.0 +0.26), while the base difference stays within seed noise.

### 3.3 Depth augmentation

We add one extra block after the last block of each stage (`--depth 1`) across 3 seeds per setting.

| Method | test acc (%) | train acc (%) | Paired difference (points) |
|---|---|---|---|
| baseline | 86.92 ± 0.35 | 91.90 ± 0.23 | — |
| Depth augmentation | 86.87 ± 0.20 | 92.28 ± 0.16 | −0.05 ± 0.29 |
| Width + depth augmentation | 86.96 ± 0.05 | 92.77 ± 0.21 | +0.04 ± 0.34 |

- Depth augmentation shows no measurable effect on the base model and does not improve width augmentation.
- Exporting all extra blocks adds 56% more parameters (274,802 versus 176,402) with the same accuracy (86.92 ± 0.17%). Extra blocks start as identity residuals and update only when sampled, so they learn little in 40 epochs.

## 4. CIFAR-100 diagnosis

Because CIFAR-10 effects stay small, this section tests three causes: unsuitable setup, implementation defect, or no effect in this regime.

### 4.1 Design

- **Underfitting setup.** We test TinyResNet at base width ×0.25 (2, 4, 8, 16 channels) on CIFAR-100, where baseline training accuracy reaches only 33.8%. We also test ×0.5 and ×1.
- **Pre-registered decision rule.** We compute the 95% Student t confidence interval of paired differences. A lower bound above 0 means "gain", an upper bound below +0.5 points means "no real gain", and other intervals mean "inconclusive".
- **Controls.** We run lr 0.2 with weight decay 2.5e-4 to test gradient scaling from two losses. We also run an 80-epoch baseline (2× compute, below NetAug's 2.6× here) and standalone ×2 and ×3 models.

### 4.2 Base model

| Setting | n | test acc (%) | Test difference [95% CI] | Train difference [95% CI] | Reading |
|---|---|---|---|---|---|
| ×0.25 baseline | 8 | 32.54 | — | — | — |
| ×0.25 NetAug | 8 | 32.41 | −0.14 [−0.76, +0.49] | +0.08 [−0.43, +0.58] | No real gain |
| ×0.25 NetAug, full max-width init (`--init max`) | 8 | 32.61 | +0.07 [−0.73, +0.87] | −0.17 [−1.00, +0.65] | Inconclusive |
| ×0.25 NetAug, stop aug halfway (`--stop-aug 0.5`) | 8 | 32.22 | −0.33 [−1.06, +0.40] | −0.27 [−0.87, +0.32] | No real gain |
| ×0.25 NetAug, sort every epoch + `--init max` | 8 | 32.09 | −0.46 [−1.23, +0.32] | −0.51 [−1.47, +0.46] | No real gain |
| ×0.25 NetAug, global ×1/×2 (`x(1/2) global`) | 8 | 32.04 | −0.50 [−1.31, +0.31] | −0.61 [−1.45, +0.24] | No real gain |
| ×0.25 NetAug, weight decay 5e-5 (vs same wd baseline) | 8 | 30.76 | −0.41 [−1.64, +0.82] | −0.28 [−1.52, +0.97] | Inconclusive |
| ×0.5 NetAug | 8 | 47.50 | +0.46 [−0.61, +1.52] | +0.67 [−0.24, +1.58] | Inconclusive |
| ×1 NetAug | 8 | 59.53 | −0.10 [−0.90, +0.69] | +1.16 [+0.00, +2.32] | Inconclusive |
| Control: ×0.25 baseline, lr 0.2, weight decay 2.5e-4 | 8 | 32.48 | −0.06 [−1.17, +1.04] | +0.02 [−1.34, +1.38] | Inconclusive |
| Control: ×0.25 baseline, weight decay 5e-5 | 8 | 31.17 | −1.37 [−2.19, −0.55] | −1.60 [−2.47, −0.74] | No real gain |
| Control: ×0.25 baseline, 80 epochs | 8 | 34.09 | **+1.54 [+0.85, +2.24]** | +1.58 [+0.97, +2.19] | Gain |

![Paired differences](../figures/paired_diff.png)

- No NetAug setting achieves a test gain. Four ×0.25 settings read as "no real gain": default NetAug, halfway stop, per-epoch sorting, and global ×1/×2. Default NetAug reaches an upper bound of +0.49, 0.01 below the threshold.
- Training the baseline for 40 more epochs yields a clear gain. Because NetAug takes 2.6× per step here versus +16.7% in the paper, this compute comparison applies only to this environment.
- The training-accuracy gap grows with base width (×0.25 +0.08, ×0.5 +0.67, ×1 +1.16). At ×1 the 95% CI sits above 0, yet test accuracy stays at −0.10, matching ResNet50 in the paper.
- The paper claims smaller models gain more, yet our most underfitting ×0.25 model gains the least.

### 4.3 Exported wide models

![Width multiplier](../figures/acc_vs_width_mult.png)

![Parameter count](../figures/acc_vs_params.png)

| Base width | Exported ×2 | Exported ×3 | Same width trained alone |
|---|---|---|---|
| ×0.25 | 39.04 | 40.47 | 47.04 (×2), 55.25 (×3) |
| ×0.25, stop augmentation 0.5 | 34.33 | 34.73 | Same as above |
| ×0.5 | 52.61 | 53.43 | 59.64 (×2) |

- Exported wide models trail standalone models by 7.0 to 20.5 percentage points. Per-group sampling rarely picks the full ×3 network. Exported sampled networks (19k to 92k parameters) average 36.97 ± 2.41%, while a standalone 47.6k model reaches 47.04%.
- **Wide-path check.** Under global ×1/×2 sampling, exported ×2 reaches 41.39 ± 1.19% (n=8) and updates in roughly half the steps. A post-hoc standalone 20-epoch ×2 model reaches 43.23 ± 0.90% (n=8), 1.84 points higher. Because we added this control post hoc, the reading stays "inconclusive".

### 4.4 Gradients

![Gradients](../figures/gradient.png)

We log cosine similarity and norm ratio between augmented and base gradients every 20 steps. Across all three widths, cosine stays between 0.82 and 0.93 and norm ratio stays between 0.87 and 0.97. At cosine 0.82 to 0.92, the orthogonal component still equals 40% to 57% of base gradient length, so augmented gradients carry new directions. The result fits a larger effective step size, yet the lr 0.2 control stays "inconclusive".

### 4.5 Sorting

Under per-epoch sorting, 39 sorts per seed move only 0 to 4 channels into the base model in total. This matches Section 3.2.

### 4.6 Stride-32 MobileNetV2 preliminary check (1 seed)

Because the paper's gains come from MobileNet architectures, we tested torchvision MobileNetV2 (width 0.35, total stride 32, 520,000 parameters).

| Setting | baseline | NetAug |
|---|---|---|
| 40 epochs | 41.61% | 36.50% (exported ×2 38.3%, ×3 38.6%) |
| 40 epochs + 5 epochs warmup | 44.86% | 40.80% (exported ×2 42.27%, ×3 42.46%) |
| 10 epochs | 20.7% | 13.0% |

- NetAug base loss exceeds baseline from epoch 1. Epoch-1 gradient cosine is 0.25 with length ratio 3.1. Later epochs reach 0.4 to 0.64, while TinyResNet reaches 0.8 to 0.93.
- In 10-epoch ablations, NetAug lr 0.05 reaches 18.2% and NetAug `alpha=0` reaches 19.6%. Baseline lr 0.2 with weight decay 2.5e-4 reaches 20.8%. Neither wrapper forward passes nor doubled step size explain the drop. The augmented-loss gradient causes it.
- Fan-out initialization of added channels dropped 10-epoch accuracy to 10.0%, so we reverted it. Warmup cuts epoch-1 length ratio to 1.2, yet cosine stays 0.12 and NetAug still trails by 4.1 points.
- This stride-32 setup cannot support a final conclusion because 32×32 inputs shrink to 1×1, leaving baseline at 41.61%. Section 5 reports the stride-8 fix.
- Section 4.7 reports 3-seed 40-epoch runs: baseline reaches 41.08% to 41.81%, and unsorted NetAug drops to 13.46% to 36.50%. Raw data lives in `runs/diag/mbv2_default_init/`.

### 4.7 Sorting ablation (3 seeds)

This section tests three channel-sorting choices: sort scope, importance aggregation, and optimizer state handling. The official implementation sorts only inner groups, uses one reader, and leaves momentum unpermuted. By default, `torchnetaug` sorts every free group, sums all dense readers, and permutes optimizer state. See [official_diff.en.md](../reference/official_diff.en.md) for the line-by-line table and [Section 5 of design.en.md](design.en.md#5-channel-sorting) for design details.

Each setting changes one factor against reference `all`. Every setting except `none` sorts once per epoch (`--sort-every 1`). We run CIFAR-100 for 40 epochs across seeds 0, 1, and 2 on `mbv2_035` and `resnet_tiny`, totaling 45 runs in bf16 on RTX 3060 Ti. `resnet_tiny` has no closed groups, so we skip `closed`.

| Setting | Options | What it tests |
|---|---|---|
| `none` | `--sort-every 0` | No sorting: effect of sorting itself |
| `inner` | `--sort-scope inner` | Official sort scope: inner groups only |
| `closed` | `--sort-scope closed` | Inner and closed groups (`mbv2_035` only) |
| `all` | `--sort-every 1` | Reference: all free groups, summed importance, permuted optimizer state |
| `all-mean` | `--sort-agg mean` | Divide each reader's L1 by weights per channel before summing |
| `all-single` | `--sort-agg single` | First reader's L1 only, matching the official implementation |
| `all-keep` | `--sort-opt keep` | Keep optimizer state unpermuted, matching the official implementation |
| `all-rebuild` | `--sort-opt rebuild` | Clear optimizer state after each sort while keeping the lr schedule |

Each sort writes four diagnostics to `sort_log` in the jsonl record:

- The group count in scope and how many groups changed order (`groups`, `sorted_groups`).
- The number of groups whose permutation differs from the default sort (`diff_from_default`).
- The number of channels entering the base width from outside it (`moved_into_base`).
- The largest max-width network output change across 500 test images (`max_abs_diff`, next to `max_abs_logit`), verifying function preservation.

`examples/sort_report.py` writes the table below (Section 7), using the Section 4.1 decision rule. Values show 3-seed means, and differences show paired per-seed means with 95% Student t confidence intervals.

| model | setting | n | test acc (%) | vs all (points) | vs none (points) | exported ×1.5 | exported ×2 | exported ×2.5 | exported ×3 | sorts | groups reordered per sort | groups different from the default sort, per sort | channels moved into base (all sorts) | max change of the max-width output | minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mbv2_035 | `none` | 3 | 26.01 | −7.11 [−19.67, +5.44] | — | 26.58 | 27.71 | 27.82 | 27.97 | 0 | — | — | — | — | 10.2 |
| mbv2_035 | `inner` | 3 | 30.78 | −2.34 [−4.43, −0.25] | +4.78 [−8.88, +18.43] | 31.04 | 31.98 | 32.31 | 32.29 | 39 | 16 / 16 | 9 | 1222.7 | 4.3e-04 | 9.9 |
| mbv2_035 | `closed` | 3 | 33.18 | +0.06 [−5.20, +5.32] | +7.17 [−4.93, +19.28] | 33.41 | 33.93 | 34.14 | 34.03 | 39 | 19.8 / 20 | 5 | 3824.3 | 9.8e-04 | 9.9 |
| mbv2_035 | `all` | 3 | 33.12 | — | +7.11 [−5.44, +19.67] | 33.53 | 33.79 | 33.96 | 33.87 | 39 | 24.4 / 25 | 0 | 3544.7 | 1.3e-03 | 10.2 |
| mbv2_035 | `all-mean` | 3 | 33.10 | −0.02 [−0.08, +0.03] | +7.09 [−5.43, +19.61] | 33.48 | 33.83 | 33.92 | 33.98 | 39 | 24.4 / 25 | 0.1 | 3584.7 | 1.3e-03 | 9.7 |
| mbv2_035 | `all-single` | 3 | 32.41 | −0.71 [−4.89, +3.47] | +6.41 [−6.03, +18.84] | 33.05 | 33.14 | 33.18 | 33.23 | 39 | 24.5 / 25 | 5 | 3854.3 | 7.9e-03 | 10.3 |
| mbv2_035 | `all-keep` | 3 | 33.04 | −0.08 [−2.79, +2.62] | +7.03 [−8.01, +22.07] | 33.45 | 34.00 | 34.12 | 34.21 | 39 | 24.4 / 25 | 0 | 3660.3 | 1.2e-03 | 10.2 |
| mbv2_035 | `all-rebuild` | 3 | 31.64 | −1.48 [−5.92, +2.96] | +5.63 [−11.11, +22.37] | 32.10 | 32.46 | 32.53 | 32.49 | 39 | 24.3 / 25 | 0 | 3590 | 9.9e-04 | 10.2 |
| resnet_tiny | `none` | 3 | 59.80 | +0.09 [−0.42, +0.60] | — | 60.53 | 62.54 | 62.84 | 63.10 | 0 | — | — | — | — | 5.3 |
| resnet_tiny | `inner` | 3 | 59.65 | −0.06 [−0.91, +0.79] | −0.15 [−0.55, +0.24] | 60.79 | 62.71 | 62.86 | 63.11 | 39 | 7.8 / 8 | 4 | 0.7 | 2.3e-05 | 5.4 |
| resnet_tiny | `all` | 3 | 59.71 | — | −0.09 [−0.60, +0.42] | 61.03 | 62.53 | 62.84 | 62.99 | 39 | 11.6 / 12 | 0 | 0 | 4.6e-05 | 5.3 |
| resnet_tiny | `all-mean` | 3 | 58.77 | −0.93 [−2.56, +0.69] | −1.03 [−2.78, +0.73] | 60.38 | 62.30 | 62.75 | 62.86 | 39 | 11.7 / 12 | 4 | 0.3 | 6.1e-05 | 5.2 |
| resnet_tiny | `all-single` | 3 | 59.92 | +0.22 [−1.22, +1.66] | +0.12 [−1.60, +1.85] | 60.73 | 62.44 | 62.76 | 62.97 | 39 | 11.6 / 12 | 4 | 1 | 6.1e-05 | 5.1 |
| resnet_tiny | `all-keep` | 3 | 58.27 | −1.43 [−4.89, +2.02] | −1.53 [−5.46, +2.40] | 59.65 | 61.30 | 61.72 | 61.75 | 39 | 11.6 / 12 | 0 | 0 | 6.1e-05 | 5.3 |
| resnet_tiny | `all-rebuild` | 3 | 58.40 | −1.31 [−3.53, +0.92] | −1.40 [−3.70, +0.90] | 59.83 | 61.33 | 61.78 | 62.00 | 39 | 11.6 / 12 | 0 | 0.7 | 9.2e-05 | 5.4 |

![Sorting ablation](../figures/sort_ablation.png)

Key observations:

1. **MobileNetV2 varies widely across seeds, and sorting reduces the drop in all 3 seeds.** Unsorted NetAug gives 36.50%, 28.06%, and 13.46%. Same-seed baselines give 41.61%, 41.81%, and 41.08%. Seed 0 lives in `runs/diag/mbv2_default_init/`, and seeds 1 and 2 live in `runs/sort_ablation_baseline.jsonl`. `all` beats `none` in every seed (+3.41, +5.06, +12.87 points), yet the CI includes 0. Against baseline, `none` is −15.49 [−43.70, +12.72] and `all` is −8.38 [−24.60, +7.84]. Exported ×3 reaches at most 34.21% as a 3-seed mean.
2. **Official scope (`inner`) trails `all` on MobileNetV2.** The paired difference is −2.34 [−4.43, −0.25], negative across all 3 seeds. This is 1 of 13 comparisons against `all` without multiple-comparison adjustment. `closed` versus `all` is +0.06 [−5.20, +5.32], which stays inconclusive.
3. **Sorting gives no real gain on TinyResNet.** `all` versus `none` is −0.09 [−0.60, +0.42], and `inner` versus `none` is −0.15 [−0.55, +0.24]. Both upper bounds sit below +0.5, and other settings stay inconclusive.
4. **Only `all-mean` on MobileNetV2 yields a clear decision among aggregation and optimizer options.** It matches `all` within 0.1 groups per sort with difference −0.02 [−0.08, +0.03]. Other settings have CI widths of 2.9 to 8.9 points. On TinyResNet, `all-mean`, `all-keep`, and `all-rebuild` trail `all` in all 3 seeds. Both `all-keep` and `all-rebuild` also lose 1.0 to 1.4 points across exported widths.
5. **Sorting preserves the max-width network function.** Relative to the largest logit, output changes stay within 6.7e-7 on TinyResNet and 7.3e-4 on MobileNetV2 (7.9e-3 against 10.8). Rerunning `all-single` seed 2 up to epoch 7 in float64 (`runs/diag/sort_fp64/`) lowers the difference to 2.6e-13, with all first 7 sorts within 5.6e-12. Float32 rounding causes the 7.9e-3 drift. Channels moving into base total 0 to 2 on TinyResNet versus 931 to 4,500 on MobileNetV2.

### 4.8 Possible causes (unproven)

The paper's gains come from MobileNet-class models on ImageNet over 150 epochs with 5 warmup epochs, widening inverted-block expand channels. Our architecture, dataset resolution, and training length all differ.

## 5. Stride-8 MobileNetV2 focused suite (seed 0, Colab L4)

To rule out the stride-32 collapse in Section 4.6 and outer-group interference, we ran the focused suite on CIFAR-100. The model is stride-8 MobileNetV2 0.35 (`mbv2_035_cifar`, 4×4 final feature map, 524,228 parameters). See [experiment_plan.en.md](experiment_plan.en.md) for the pre-registered protocol, recipe, and decision rules.

The final run used `SEEDS="0"`, `AMP=fp16`, and `LONG_EPOCHS=110` on Colab L4. All 8 arms finished in 153.40 minutes (2.56 hours) and wrote to `runs/colab/focused_suite.jsonl`. Because one seed gives no 95% confidence interval, `examples/summarize_suite.py` prints `n/a` for verdicts. The tables below report seed 0 differences for directional reading.

| Arm | Epochs | Test acc (%) | Train acc (%) | Minutes | Against `baseline` | Against `baseline_long` | Export ×2 / ×3 (%) |
|---|---|---|---|---|---|---|---|
| `baseline` | 40 | 70.41 | 86.01 | 6.83 | +0.00 | −1.46 | — |
| `baseline_long` | 110 | **71.87** | 96.39 | 18.80 | +1.46 | +0.00 | — |
| `inner_nosort` | 40 | 70.68 | 86.60 | 19.98 | +0.27 | −1.19 | 71.05 / 70.96 |
| `inner_l1` | 40 | 70.33 | 86.90 | 19.36 | −0.08 | −1.54 | 71.26 / 71.36 |
| `inner_gamma` | 40 | 68.71 | 83.51 | 19.49 | −1.70 | −3.16 | 70.04 / 69.88 |
| `all_nosort` | 40 | 69.57 | 84.53 | 19.99 | −0.84 | −2.30 | 70.96 / 70.84 |
| `all_l1` | 40 | 69.70 | 85.26 | 19.81 | −0.71 | −2.17 | 70.90 / 71.37 |
| `distill` | 40 | 71.02 | 85.39 | 29.14 | +0.61 | −0.85 | 71.71 / 72.52 |

![Stride-8 MobileNetV2 focused suite](../figures/focused_suite.png)

Seed 0 ablation differences (percentage points):

| Comparison | Difference (points) | Observation |
|---|---|---|
| `inner_l1` against `inner_nosort` | −0.35 | L1 sorting on inner groups trails no sorting |
| `inner_gamma` against `inner_nosort` | −1.97 | BN γ sorting drops base model accuracy sharply |
| `inner_gamma` against `inner_l1` | −1.62 | BN γ sorting trails L1 sorting |
| `all_nosort` against `inner_nosort` | −1.11 | Widening all free groups trails inner-only widening |
| `all_l1` against `inner_l1` | −0.63 | Widening and sorting all free groups still trails inner-only |
| `distill` against `inner_l1` | +0.69 | Inplace distillation raises base and ×3 accuracy at the highest GPU cost |

Key observations:

1. **Stride 8 and inner-only widening remove collapse, yet still lose to the equal-time baseline.** Changing total stride to 8 raises the 40-epoch baseline from 41.61% to 70.41%, and `inner_nosort` reaches 70.68%. The 110-epoch equal-time baseline `baseline_long` reaches 71.87% in 18.80 minutes, beating every NetAug arm by at least 1.19 points.
2. **Inplace distillation leads the 40-epoch arms but uses more time for lower accuracy.** `distill` reaches 71.02% (+0.61 against `baseline`, +0.69 against `inner_l1`) and exports ×3 at 72.52%. It spends 29.14 minutes and still trails 18.80-minute `baseline_long` by 0.85 points.
3. **Inner-only widening outperforms widening all free groups.** `all_nosort` (69.57%) and `all_l1` (69.70%) trail the matching inner arms by 0.63 to 1.11 points.
4. **BN γ importance performs worst.** `inner_gamma` drops to 68.71%, trailing `inner_nosort` by 1.97 points and `inner_l1` by 1.62 points.
5. **The study closes here.** Because every augmented arm trails the equal-time baseline on seed 0, we skip stage 2 and keep the conclusion in [README.en.md](../../README.en.md).

## 6. Limitations

- Seed counts remain small across runs. We ran 3 seeds on CIFAR-10, 8 on TinyResNet CIFAR-100, 3 in sorting ablation, and 1 in Sections 4.6 and 5. Eight seeds cannot separate effects below 0.5 points from noise, and 1 seed gives no confidence interval.
- Runs cover only 32×32 CIFAR images, 40 to 110 epochs, and two architectures, with no 150-epoch ImageNet test.
- Earlier local runs shared the GPU with other workloads, the CIFAR-100 completion batch used Colab T4, and the focused suite used Colab L4. Do not compare wall-clock minutes across sections.

## 7. Reproduction

Put the CIFAR archives in `data/` (use `curl -L` if the official host SSL certificate expires). Each run appends one JSON line to its output file.

```bash
uv run python examples/check_widths_fake_data.py
bash examples/run_cifar10_compare.sh
bash examples/run_cifar10_depth.sh
uv run python examples/summarize.py runs/cifar10_compare.jsonl runs/cifar10_depth.jsonl

bash examples/run_diagnosis.sh
uv run python examples/summarize.py --ref-epochs 40 runs/diag/method_*.jsonl
uv run python examples/plot_results.py --out docs/figures --ref-epochs 40 runs/diag/method_*.jsonl

uv run python examples/sort_ablation.py --amp bf16
uv run python examples/sort_report.py runs/sort_ablation.jsonl --lang en --plot docs/figures

SEEDS="0" AMP=fp16 LONG_EPOCHS=110 bash examples/run_colab_suite.sh runs/colab/focused_suite.jsonl
uv run python examples/summarize_suite.py runs/colab/focused_suite.jsonl --plot docs/figures
```

- `run_diagnosis.sh` runs 7 stages (`main`, `dose`, `controls`, `alone`, `ablations`, `sanity`, `recipe`) and skips finished runs.
- Main options of `cifar_netaug.py` include `--width`, `--depth`, `--init`, `--stop-aug`, `--sort-every`, `--granularity`, `--grad-log-every`, `--amp`, and `--warmup`.
- `sort_report.py` prints the Section 4.7 table and writes `docs/figures/sort_ablation.png` with `--plot docs/figures`.
- `summarize_suite.py` prints the Section 5 summary tables and writes `docs/figures/focused_suite.png` with `--plot docs/figures`.
- `examples/run_cifar100_regime.sh` is an earlier script whose results this document omits.
