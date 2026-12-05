# torchnetaug experiment results and observations

[繁體中文](experiments.md) | **English**

Dates: 2026-11-19 (CIFAR-10), 2026-11-23–24 (CIFAR-100), 2026-11-27 (sorting ablation, Section 4.7). For the code design and correctness verification, see [design.en.md](design.en.md). For the project conclusion, see [README.en.md](../../README.en.md). For terms, see [glossary.md](../reference/glossary.md).

## 1. Key points

1. **NetAug did not significantly improve the test accuracy of the base model.** On CIFAR-10 the gain is at most +0.34 percentage points, smaller than the seed noise. On CIFAR-100 (8 seeds per setting), no NetAug setting has a 95% confidence interval with a lower bound above 0.
2. **A baseline trained for 40 more epochs gives a significant gain**: +1.54 percentage points (95% CI [+0.85, +2.24]). It uses about 2 times the compute, still less than the 2.6 times of NetAug in this environment.
3. **Training accuracy rises, but test accuracy does not.** Training accuracy rises by +0.7 to +1.3 points on CIFAR-10 and +1.16 points on CIFAR-100 ×1. Depth augmentation, sorting, and official recipe options did not change the outcome. On MobileNetV2, sorting reduced the NetAug loss in every seed, but NetAug stayed below baseline (Section 4.7).
4. **Exported wide models are 1.3 to 20.5 percentage points below models of the same width trained alone.** MobileNetV2 is worse with NetAug (below the baseline in all 3 seeds). The cause is not known.
5. **No implementation error was found.** For all exported models, the output difference from the dynamic model is 0.

```mermaid
flowchart LR
    Q["Why does NetAug not help?"] --> A["Unsuitable setup?<br/>→ Sections 4.1, 4.2: no gain even in an underfitting setup"]
    Q --> B["Implementation error?<br/>→ Tests and Sections 4.3–4.5: no error found"]
    Q --> C["Method does not work in this scope?<br/>→ Section 4.8: possible, not proven"]
```

## 2. Common setup

| Item | Setting |
|---|---|
| Code | Branch `feat/torchnetaug`: CIFAR-10 width `941b37a`, depth `83e5073`, CIFAR-100 `f81bdfc`, sorting ablation `13a9f0e` |
| Environment | Python 3.14.3, PyTorch 2.11.0+cu128, Windows 10, RTX 3060 Ti 8 GB (bf16); Colab Tesla T4 15 GB (second batch completing 8 seeds on CIFAR-100, fp16) |
| Model | TinyResNet: CIFAR ResNet-18 at 1/8 width (8, 16, 32, 64 channels, 176,402 parameters); `--width` multiplies this by a base width multiplier |
| Training | 40 epochs, batch 128, Nesterov SGD (momentum 0.9), lr 0.1 cosine, weight decay 5e-4 (not on BN and bias), random crop and horizontal flip, 16-bit autocast (bf16 on 3060 Ti, fp16 on T4) |
| NetAug | `width_mults=(1.0, 2.0, 3.0)`, `alpha=1.0`, each channel group samples its own width, augmentation for the whole run |
| Evaluation | Before evaluation, the BN statistics of each model are re-estimated on 10,000 training images (no data augmentation). Test accuracy uses the 10,000 test images; training accuracy uses the first 10,000 training images |
| Comparison | Runs with the same seed have the same base initialization and data order, so each run is paired with the baseline of the same seed and subtracted |

## 3. CIFAR-10

### 3.1 Width augmentation

3 seeds per setting. `+sort10` sorts channels every 10 epochs.

| Method | test acc (%) | train acc (%) | Paired difference (points) |
|---|---|---|---|
| baseline | 86.92 ± 0.35 | 91.90 ± 0.23 | — |
| netaug | 87.07 ± 0.39 | 92.70 ± 0.20 | +0.15 ± 0.74 (s0 +0.83, s1 +0.27, s2 −0.64) |
| netaug+sort10 | 87.26 ± 0.09 | 92.81 ± 0.23 | +0.34 ± 0.44 (s0 +0.76, s1 +0.37, s2 −0.11) |

Each width exported from the NetAug model, compared with a model of the same width trained alone (test acc %):

| Width | Parameters | Trained alone | netaug export | netaug+sort10 export |
|---|---|---|---|---|
| ×1.0 | 176,402 | 86.92 ± 0.35 | 87.07 ± 0.39 | 87.26 ± 0.09 |
| ×1.5 | 395,350 | 89.27 ± 0.11 | 87.48 ± 0.25 | 88.00 ± 0.13 |
| ×2.0 | 701,466 | 90.46 ± 0.27 | 88.22 ± 0.16 | 88.48 ± 0.21 |
| ×2.5 | 1,094,750 | 91.27 ± 0.33 | 88.32 ± 0.31 | 88.49 ± 0.23 |
| ×3.0 | 1,575,202 | 91.62 ± 0.30 | 88.44 ± 0.18 | 88.50 ± 0.27 |

Observations:

- The base gain stays below the standard deviation of the paired difference. One of the 3 seeds is negative for each method.
- The training accuracy goes up by 0.7 to 1.3 percentage points for every seed. This agrees with the mechanism "reduce underfitting", but the test accuracy does not go up with it.
- From ×1.5 up, the exported wide models are 1.3 to 3.2 percentage points lower, and the gap grows with the width. Added channels get gradients only when sampling selects them.
- We did not reproduce the paper's gain (ImageNet, MobileNetV2-Tiny, 150 epochs, +1.6 points). The dataset, model, and training length all differ. The official default stops width augmentation for the last 75 epochs and sorts every epoch. This experiment augments throughout training and sorts every 10 epochs.

### 3.2 Channel sorting

- Across 9 sorts (3 seeds at epochs 10, 20, and 30), the largest max-width output change is 8.6e-6 against logits of 20 to 31. So sorting keeps the function on really trained weights.
- **None of the 9 sorts moved any channel into the base.** Added channels use default PyTorch initialization, which scales by input channel count, so new weights start smaller. For example, in `layers.0.conv1` the weight standard deviation is 0.070 in the base channels and 0.039 in the new channels. Before training, the minimum base-channel importance already equals 1.06 to 1.19 times the maximum new-channel importance. During training, base channels receive gradients at every step, so the gap stays.
- Sorting changes only which channels middle widths keep (168 to 188 of 720 channels at ×2 swap before training). Thus `+sort10` helps wider models slightly (×1.5 +0.52, ×2.0 +0.26). Treat the base difference as seed noise.

### 3.3 Depth augmentation

One extra block after the last block of each stage (`--depth 1`), 3 seeds per setting.

| Method | test acc (%) | train acc (%) | Paired difference (points) |
|---|---|---|---|
| baseline | 86.92 ± 0.35 | 91.90 ± 0.23 | — |
| Depth augmentation | 86.87 ± 0.20 | 92.28 ± 0.16 | −0.05 ± 0.29 |
| Width + depth augmentation | 86.96 ± 0.05 | 92.77 ± 0.21 | +0.04 ± 0.34 |

- Depth augmentation has no measurable effect on the base, and it does not make width augmentation better.
- The exported network with all extra blocks on has 56% more parameters (274,802 versus 176,402) but the same accuracy (86.92 ± 0.17). Extra blocks start as identity residual copies and train only when sampled, so they learn almost nothing in 40 epochs.

## 4. CIFAR-100 diagnosis

The effect on CIFAR-10 is small. This section checks why: the setup does not suit NetAug, the implementation has a problem, or NetAug has no effect in this kind of setup.

### 4.1 Design

- **An underfitting setup.** CIFAR-100, TinyResNet at base width ×0.25 (2, 4, 8, 16 channels), with a training accuracy of only 33.8%. ×0.5 and ×1 are also tested.
- **Reading rules fixed in advance.** We use the 95% t-distribution confidence interval of the paired difference. A lower bound above 0 means "gain"; an upper bound below +0.5 points means "no real gain"; otherwise "inconclusive".
- **Controls.** We run lr 0.2 with weight decay 2.5e-4 because adding two losses scales the gradient. We also run an 80-epoch baseline (2× compute, below NetAug's 2.6× here) and standalone ×2 and ×3 models.

### 4.2 Base model

| Setting | n | test acc (%) | Test difference [95% CI] | Train difference [95% CI] | Reading |
|---|---|---|---|---|---|
| ×0.25 baseline | 8 | 32.54 | — | — | — |
| ×0.25 NetAug | 8 | 32.41 | −0.14 [−0.76, +0.49] | +0.08 [−0.43, +0.58] | No real gain |
| ×0.25 NetAug, initialize the whole max-width network (`--init max`) | 8 | 32.61 | +0.07 [−0.73, +0.87] | −0.17 [−1.00, +0.65] | Inconclusive |
| ×0.25 NetAug, stop augmentation for the second half (`--stop-aug 0.5`) | 8 | 32.22 | −0.33 [−1.06, +0.40] | −0.27 [−0.87, +0.32] | No real gain |
| ×0.25 NetAug, sort every epoch + `--init max` | 8 | 32.09 | −0.46 [−1.23, +0.32] | −0.51 [−1.47, +0.46] | No real gain |
| ×0.25 NetAug, sample ×1 or ×2 for the whole model (`x(1/2) global`) | 8 | 32.04 | −0.50 [−1.31, +0.31] | −0.61 [−1.45, +0.24] | No real gain |
| ×0.25 NetAug, weight decay 5e-5 (against the baseline with the same weight decay) | 8 | 30.76 | −0.41 [−1.64, +0.82] | −0.28 [−1.52, +0.97] | Inconclusive |
| ×0.5 NetAug | 8 | 47.50 | +0.46 [−0.61, +1.52] | +0.67 [−0.24, +1.58] | Inconclusive |
| ×1 NetAug | 8 | 59.53 | −0.10 [−0.90, +0.69] | +1.16 [+0.00, +2.32] | Inconclusive |
| Control: ×0.25 baseline, lr 0.2, weight decay 2.5e-4 | 8 | 32.48 | −0.06 [−1.17, +1.04] | +0.02 [−1.34, +1.38] | Inconclusive |
| Control: ×0.25 baseline, weight decay 5e-5 | 8 | 31.17 | −1.37 [−2.19, −0.55] | −1.60 [−2.47, −0.74] | No real gain |
| Control: ×0.25 baseline, 80 epochs | 8 | 34.09 | **+1.54 [+0.85, +2.24]** | +1.58 [+0.97, +2.19] | Gain |

![Paired differences](../figures/paired_diff.png)

- No NetAug setting gives a test gain. At ×0.25, default NetAug, second-half stop, per-epoch sorting, and global ×1/×2 all read as "no real gain". Default NetAug has upper bound +0.49, just 0.01 below the threshold.
- 40 more epochs of training give a significant gain. Here one NetAug step takes 2.6× a baseline step (the paper reports +16.7%). Thus this compute comparison applies only to this environment.
- The training-accuracy gap grows with base width (×0.25 +0.08, ×0.5 +0.67, ×1 +1.16). At ×1 the 95% CI lies above 0, yet test accuracy shows no gain (−0.10), matching ResNet50 in the paper.
- The paper says smaller models gain more. Here the most underfitting model, ×0.25, gains the least.

### 4.3 Exported wide models

![Width multiplier](../figures/acc_vs_width_mult.png)

![Parameter count](../figures/acc_vs_params.png)

| Base width | Exported ×2 | Exported ×3 | Same width trained alone |
|---|---|---|---|
| ×0.25 | 39.04 | 40.47 | 47.04 (×2), 55.25 (×3) |
| ×0.25, stop augmentation 0.5 | 34.33 | 34.73 | Same as above |
| ×0.5 | 52.61 | 53.43 | 59.64 (×2) |

- Exported wide models lag standalone models by 7.0 to 20.5 percentage points. Per-group sampling almost never samples the full ×3 network. Exported sampled networks (19k to 92k parameters) average 36.97 ± 2.41%, while a standalone 47.6k model reaches 47.04%.
- **Wide-path check**: under global ×1/×2 sampling, exported ×2 reaches 41.39 ± 1.19% (n=8). The ×2 path updates in about half the steps. A post-hoc standalone 20-epoch ×2 model reaches 43.23 ± 0.90% (n=8), or 1.84 points higher. Because we added this control post hoc, the reading stays "inconclusive". It shows no clear defect, nor does it prove the wide path works cleanly.

### 4.4 Gradients

![Gradients](../figures/gradient.png)

We log cosine similarity and norm ratio between the augmented and base gradients every 20 steps. Across all three widths, cosine stays between 0.82 and 0.93 and norm ratio stays between 0.87 and 0.97. At cosine 0.82 to 0.92, the orthogonal component still reaches 40% to 57% of base gradient length. So the augmented gradient still carries new directions. The result fits "NetAug acts mostly like a larger step size here", but the lr 0.2 control stays "inconclusive".

### 4.5 Sorting

With per-epoch sorting, 39 sorts per seed move only 0 to 4 channels into base in total. This matches Section 3.2.

### 4.6 MobileNetV2 (preliminary, 1 seed)

The gains of the paper come from MobileNet-class models, so we also tested torchvision MobileNetV2 (width 0.35, 520,000 parameters).

| Setting | baseline | NetAug |
|---|---|---|
| 40 epochs | 41.61% | 36.50% (exported ×2 38.3%, ×3 38.6%) |
| 40 epochs + 5 epochs warmup | 44.86% | 40.80% (exported ×2 42.27%, ×3 42.46%) |
| 10 epochs | 20.7% | 13.0% |

- The base loss of NetAug exceeds baseline from epoch 1. In epoch 1, gradient cosine is only 0.25 with length ratio 3.1. Later epochs reach 0.4 to 0.64 (TinyResNet reaches 0.8 to 0.93).
- 10-epoch ablations: NetAug lr 0.05 gives 18.2%, NetAug α=0 gives 19.6%, and baseline lr 0.2 gives 20.8%. Thus the wrapper forward pass does not cause the drop, and doubling lr does not hurt baseline. The problem comes from the augmented-loss gradient.
- Fan-out initialization of added channels performed worse (10.0% at 10 epochs), so we reverted it. Warmup lowers epoch-1 length ratio to 1.2, yet cosine stays 0.12 and NetAug still trails by 4.1 points.
- This model cannot support a direct conclusion: total stride 32 shrinks 32×32 inputs to 1×1, leaving baseline at 41.6%. Width still helps: standalone width 0.5 reaches 45.02% (816,000 parameters).
- For 40-epoch results with 3 seeds, see Section 4.7: baseline 41.08% to 41.81%, NetAug (no sorting) 13.46% to 36.50%.

The raw data is in `runs/diag/mbv2_default_init/`.

### 4.7 Sorting ablation (3 seeds)

This section checks three channel-sorting choices: sort scope, importance aggregation, and optimizer state handling. The official implementation sorts only inner groups, uses one reader, and leaves momentum unpermuted. By default this package sorts every free group, sums all dense readers, and permutes optimizer state. For the differences, see [official_diff.en.md](../reference/official_diff.en.md). For sorting design, see [Section 5 of design.en.md](design.en.md#5-channel-sorting).

Each setting changes one factor against reference `all`. Every setting except `none` sorts once per epoch (`--sort-every 1`). We run CIFAR-100 for 40 epochs across seeds 0, 1, and 2 on `mbv2_035` and `resnet_tiny`. That totals 45 runs in bf16 on RTX 3060 Ti. `resnet_tiny` has no closed groups, so we skip `closed`.

| Setting | Options | What it tests |
|---|---|---|
| `none` | `--sort-every 0` | No sorting: the effect of sorting itself |
| `inner` | `--sort-scope inner` | The sort scope of the official implementation: inner groups only |
| `closed` | `--sort-scope closed` | Sorts inner groups and closed groups (`mbv2_035` only) |
| `all` | `--sort-every 1` | Reference setting: every free group, summed importance, permuted optimizer state |
| `all-mean` | `--sort-agg mean` | The L1 of each reader is divided by that reader's weights per channel, then summed |
| `all-single` | `--sort-agg single` | Only the L1 of the first reader (the official implementation uses one reader) |
| `all-keep` | `--sort-opt keep` | The optimizer state is not permuted (as in the official implementation), so the channels of the momentum and the parameters no longer match |
| `all-rebuild` | `--sort-opt rebuild` | The optimizer state is cleared after each sort, so the momentum starts again from 0; the lr schedule does not change |

Each sort records these values in `sort_log` of the jsonl file:

- The number of groups in the scope, and the number of groups whose order this sort changed (`groups`, `sorted_groups`).
- The number of groups whose permutation differs from the default sort (summed importance, every free group) (`diff_from_default`). It confirms that the setting really changed the permutation.
- The number of channels moved into the base (`moved_into_base`): channels inside the base width after the sort that were outside it before.
- The largest change of the max-width network output on 500 test images (`max_abs_diff`, next to the largest logit `max_abs_logit`). A sort must keep the function the same, so this value must be close to 0.

`examples/sort_report.py` writes the results (see Section 6). The decision rule is the one of Section 4.1.

CIFAR-100, 40 epochs, seed 0, 1, 2.
Values are means over 3 seeds; differences are means of the per-seed paired differences, with the 95% confidence interval (t distribution).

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

Observations:

1. **On MobileNetV2, NetAug varies widely across seeds, and sorting reduced the loss in all 3 seeds.** Without sorting, seeds give 36.50%, 28.06%, and 13.46%. Same-seed baselines give 41.61%, 41.81%, and 41.08% (seed 0 in `runs/diag/mbv2_default_init/`, seeds 1 and 2 in `runs/sort_ablation_baseline.jsonl`). `all` beats `none` in every seed (+3.41, +5.06, +12.87 points), yet the CI includes 0. Against baseline, `none` is −15.49 [−43.70, +12.72] and `all` is −8.38 [−24.60, +7.84]. Even exported ×3 (3.72M parameters) reaches at most 34.21% as a 3-seed mean.
2. **On MobileNetV2, official scope (`inner`) trails `all`** by −2.34 [−4.43, −0.25], negative across all 3 seeds. This is 1 of 13 comparisons against `all` without multiple-comparison adjustment. `closed` versus `all` is +0.06 [−5.20, +5.32]: inconclusive.
3. **On TinyResNet, sorting gives no real gain.** `all` versus `none` is −0.09 [−0.60, +0.42], and `inner` versus `none` is −0.15 [−0.55, +0.24]. Both upper bounds sit below +0.5. Other settings stay inconclusive against `none`.
4. **For importance aggregation and optimizer state, only `all-mean` (MobileNetV2) gives a clear decision.** It picks nearly the same order as `all` (0.1 groups different per sort) with difference −0.02 [−0.08, +0.03]. Other settings stay inconclusive with CI widths of 2.9 to 8.9 points. On TinyResNet, `all-mean`, `all-keep`, and `all-rebuild` trail `all` in all 3 seeds. Exported widths of `all-keep` and `all-rebuild` also drop by 1.0 to 1.4 points.
5. **Sorting keeps the function unchanged.** Relative to the largest logit, max-width output change stays within 6.7e-7 on TinyResNet and 7.3e-4 on MobileNetV2 (7.9e-3 vs 10.8). We rechecked the MobileNetV2 case in float64 (`runs/diag/sort_fp64/`) by rerunning `all-single` seed 2 up to epoch 7. The pre-sort max logit matched the original run, confirming the same weights. In float64, output difference drops to 2.6e-13, with the first 7 sorts all within 5.6e-12. Thus float32 rounding error causes the 7.9e-3 difference, not a function change. Channels moved into base differ sharply: 0 to 2 on TinyResNet versus 931 to 4,500 on MobileNetV2 across 39 sorts. That may explain why sorting shifts only MobileNetV2 clearly (unproven).

### 4.8 Possible causes (not proven)

The paper's gains come from MobileNet-class models on ImageNet trained for 150 epochs with 5 warmup epochs. There, augmentation widens inverted-block expand channels. Our architecture, dataset, and training length all differ.

## 5. Limitations

- Sample sizes remain small: 3 seeds on CIFAR-10, 8 seeds on CIFAR-100, 1 seed in Section 4.6, and 3 seeds in sorting ablation. With 8 seeds on TinyResNet, effects below 0.5 points merge into seed noise. The 3-seed sorting ablation has CI half-widths up to 3.9 points on TinyResNet and 16.7 on MobileNetV2.
- We ran only 40 epochs (80 for one control), 32×32 images, and two architectures, with no ImageNet runs.
- Other GPU workloads overlapped some runs, and the second batch ran in fp16 on Colab Tesla T4. Treat run times as approximate.

## 6. Reproduction

Put the data in `data/` (if the SSL certificate of the official CIFAR host has expired, download with `curl -L`). Each run appends one line of results to a jsonl file.

```bash
uv run python examples/check_widths_fake_data.py       # fake data: size and computation at each width are correct
bash examples/run_cifar10_compare.sh                   # Section 3.1
bash examples/run_cifar10_depth.sh                     # Section 3.3
uv run python examples/summarize.py runs/cifar10_compare.jsonl runs/cifar10_depth.jsonl

bash examples/run_diagnosis.sh                         # Section 4 (all 7 stages, 8 seeds each)
uv run python examples/summarize.py --ref-epochs 40 runs/diag/method_*.jsonl
uv run python examples/plot_results.py --out runs/plots --ref-epochs 40 runs/diag/method_*.jsonl

uv run python examples/sort_ablation.py --amp bf16     # Section 4.7 (45 runs, results in runs/sort_ablation.jsonl)
uv run python examples/sort_report.py runs/sort_ablation.jsonl --lang en --plot docs/figures
```

- The stages of `run_diagnosis.sh`: `main` (8 seeds), `dose` (base width 0.5, 1.0), `controls`, `alone`, `ablations`, `sanity`, `recipe`. The script skips finished runs.
- Main options of `cifar_netaug.py`: `--width` (base width multiplier), `--depth`, `--init {base,max}`, `--stop-aug`, `--sort-every`, `--granularity {group,global}`, `--grad-log-every N`, `--amp {bf16,fp16,off}`, `--warmup N`.
- `sort_report.py` prints the results table of Section 4.7 to standard output (`--lang zh` gives the Chinese header row); `--plot` writes `sort_ablation.png`.
- `examples/run_cifar100_regime.sh` is an earlier CIFAR-100 control script. This document does not use its results.
- MobileNetV2: `uv run python examples/cifar_netaug.py --model {mbv2_035,mbv2_050} --method {baseline,netaug} --dataset cifar100 --epochs 40 --seed {0,1,2} --eval-widths 1.0 2.0 3.0 --out <file>`, optionally with `--warmup 5`, `--grad-log-every 20`, `--alpha 0`, or `--lr 0.05 --wd 1e-3`.
