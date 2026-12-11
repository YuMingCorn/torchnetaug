# torchnetaug focused experiment plan

[繁體中文](experiment_plan.md) | **English**

Date: 2026-12-11. Status: completed seed 0 single-seed run on Colab L4 (Section 8). See [experiments.en.md](experiments.en.md) for the earlier results, [audit_and_improvements.en.md](audit_and_improvements.en.md) for the improvement routes, and [glossary.md](../reference/glossary.md) for the terms.

## 1. Key points

1. **Scope:** We ran 8 configurations on CIFAR-100 with MobileNetV2 0.35 (total stride 8) for seed 0 on Colab L4 (fp16), without stage 2.
2. **Equal-time control won:** `baseline_long` (110 epochs, 18.80 minutes) reached 71.87% test accuracy and beat every NetAug and inplace distillation setting.
3. **Pure NetAug:** `inner_nosort` reached 70.68% (+0.27 points against 40-epoch `baseline`) and `inner_l1` reached 70.33%. Widening all free groups or sorting by BN γ dropped accuracy to 68.71%–69.70%.
4. **Inplace distillation:** `distill` reached 71.02% (+0.61 points against `baseline`, +0.69 points against `inner_l1`). It took 29.14 minutes and trailed `baseline_long` by 0.85 points.
5. **Statistical boundary:** One seed gives no 95% confidence interval under Section 5. Thus the multi-seed conclusion in [README.en.md](../../README.en.md) stays unchanged.

```mermaid
flowchart LR
    S0["Stage 0<br/>Colab smoke test and timing"] --> S1["Stage 1<br/>8 configurations × 3 seeds"]
    S1 --> D{"Does a configuration<br/>pass the screening rule?"}
    D -- "Yes" --> S2["Stage 2<br/>at most 2 configurations get 8 seeds"]
    D -- "No" --> W["Update the documents<br/>the conclusion stays"]
    S2 --> W2["Update the documents<br/>apply section 5"]
```

## 2. Basis

The earlier diagnosis (2026-11-29) found no implementation error. It found 4 default settings that do not fit. This plan examines each one.

| Earlier setting | Observation | Setting in this plan |
|---|---|---|
| Widen and sort all free groups | Sorting the group before the classifier moves 538 channels into the base model and changes its output by 0.582. Sorting only inner groups changes it by 5.25e-6 | Widen and sort only inner groups. Keep "all free groups" configurations as a control |
| Keep the base model weights and initialize only the new channels | The new channels have a smaller weight standard deviation, and channel sorting moved no channel | Initialize the full max-width network again (`--init max`) |
| Sort during all of training, or never | The earlier experiments did not test a schedule that sorts only in the first part of training | Sort every 5 epochs after warmup. Do not sort in the last 25% of the epochs |
| MobileNetV2 with total stride 32 | A 32×32 input becomes 1×1 at the end, and the baseline reaches only 41.6% | Total stride 8. The last feature map is 4×4 |

## 3. Configurations

Shared recipe: 40 epochs, batch 128, Nesterov SGD, lr 0.1 cosine, 5 warmup epochs, weight decay 5e-4, label smoothing 0.1, fp16 autocast. The script is `examples/run_colab_suite.sh`. The name in parentheses is the name in the script.

| Configuration | Method | Widened groups | Channel sorting | Local minutes per epoch |
|---|---|---|---|---|
| Baseline (`baseline`) | Train only the base model | None | None | 0.13 |
| Long baseline (`baseline_long`) | Train only the base model, 110 epochs | None | None | 0.13 |
| NetAug inner (`inner_nosort`) | NetAug | Inner groups | None | 0.36 |
| NetAug inner + L1 sorting (`inner_l1`) | NetAug | Inner groups | Inner groups, L1 importance | 0.36 |
| NetAug inner + BN γ sorting (`inner_gamma`) | NetAug | Inner groups | Inner groups, absolute BN γ | 0.36 |
| NetAug all (`all_nosort`) | NetAug | All free groups | None | 0.39 |
| NetAug all + L1 sorting (`all_l1`) | NetAug | All free groups | All free groups, L1 importance | 0.39 |
| Inplace distillation (`distill`) | Sandwich sampling with KL inplace distillation | Inner groups | Inner groups, L1 importance | 0.63 |

Inplace distillation trains 3 networks in each step. The max-width network learns from the labels. The base model and 1 random augmented network learn from the output of the max-width network (temperature 2.0). The base model also gets a label loss with weight 0.5.

## 4. Comparisons

Each comparison uses the paired difference of the same seed. The metric is the test accuracy of the base model.

| Comparison | Question |
|---|---|
| `inner_nosort` against `baseline` | Does NetAug give a gain when it widens only inner groups? |
| `inner_l1` and `inner_gamma` against `inner_nosort` | Does channel sorting help? Which importance is better? |
| `all_nosort` and `all_l1` against `inner_nosort` and `inner_l1` | Is it worse to widen and sort all free groups than only inner groups? |
| `distill` against `inner_l1` | Is KL inplace distillation better than the augmented loss of NetAug? |
| Each configuration against `baseline_long` | At equal GPU time, is NetAug better than a longer baseline? |

## 5. Decision rules

The plan fixes these rules before the runs. They do not change afterwards. `examples/summarize_suite.py` prints the verdict for each configuration.

1. **Verdict.** The lower bound of the 95% confidence interval (Student t) of the paired difference is above 0: "gain". The upper bound is below +0.5 points: "no practical gain". Otherwise: "undecided". [experiments.en.md](experiments.en.md) uses the same rule. The ablation comparisons of section 4 also use this rule. They do not affect the selection for stage 2.
2. **Screening (3 seeds).** A configuration goes to stage 2 when its verdict against `baseline` is "gain". It also goes to stage 2 when the verdict is "undecided" and the mean paired difference is at least +0.3 points. Select at most the 2 configurations with the highest mean.
3. **Confirmation (8 seeds).** Stage 2 runs the selected configurations, `baseline`, and `baseline_long` up to 8 seeds. The conclusion uses only seeds 3 to 7, because seeds 0 to 2 selected the configurations. The table also shows the result for all 8 seeds.
4. **Conclusion.** A configuration has "gain" against `baseline` and against `baseline_long`: the conclusion becomes "NetAug is effective in this scope". It has "gain" only against `baseline`: the conclusion is "a gain, but a longer baseline uses the same time better".
5. **All other results.** The conclusion in [README.en.md](../../README.en.md) stays. The documents only add the results of this experiment.

## 6. Cost

The local times are the measured times of the second epoch of the runner (RTX 3060 Ti, fp16). They do not include the fixed time for data loading and evaluation. The T4 times use the ratio from the earlier TinyResNet runs: a T4 is about 1.8 times slower. Stage 0 measures 1 epoch of each configuration on the T4. Then this table gets the measured values.

The epoch count of `baseline_long` is 40 times the epoch time ratio of NetAug inner to the baseline. Round it to a multiple of 10. The local ratio is 2.8, which gives 110. Stage 0 measures this ratio again on the machine that runs the suite.

| Stage | Content | Local | Colab T4 (estimate) |
|---|---|---|---|
| 0 | Smoke test and 1 timed epoch of each configuration | 5 minutes | 10 to 15 minutes |
| 1 | 8 configurations × 3 seeds | About 6 hours | 11 to 13 hours |
| 2 | At most 2 configurations and 2 baselines, 5 more seeds | 4 to 7 hours | 7 to 15 hours |

- The 8 training runs of one seed take about 2 hours locally and about 3.6 to 4.3 hours on a T4.
- Inplace distillation uses about 4.9 times the GPU time of the baseline locally, or 4.0 times on Colab L4. If it enters stage 2, add a 200-epoch baseline (`LONG_EPOCHS=200`).
- We ran the suite on Colab L4 (fp16). Stage 0 measured second-epoch times of 10.4 seconds for `baseline` and 28.9 seconds for `netaug` inner and all. Inplace distillation took 41.8 seconds per epoch. The 2.78 ratio keeps `LONG_EPOCHS=110`, and all 8 seed 0 runs took 153.40 minutes (about 2.56 hours).
- All configurations of one comparison must run on the same GPU type and with the same autocast precision.

## 7. Procedure

```mermaid
flowchart TD
    A["Create a Colab T4 session"] --> B["Get the code and install the package"]
    B --> C["Upload CIFAR-100 and check the MD5"]
    C --> D["Smoke test: 1 epoch for each of the 3 methods"]
    D --> E["Run run_colab_suite.sh in the background on the virtual machine"]
    E --> F["Download the result file every 10 minutes"]
    F --> G{"Is the suite complete, or<br/>did Colab reclaim the session?"}
    G -- "Complete" --> H["Stop the session<br/>run summarize_suite.py"]
    G -- "Reclaimed" --> A
```

- The result file is `runs/colab/focused_suite.jsonl`. Write smoke tests and timing runs to a different file. The script skips training runs that the result file already contains. Thus a new session continues after Colab reclaims the old one.
- The script runs seed by seed: all 8 configurations of seed 0 first, then seed 1. An interrupted suite still has complete paired data.
- The free Colab quota has no fixed reset time. If Colab cannot assign a T4, run the suite locally in batches of 1 seed. All 8 runs of one seed must run on the same machine. Write local results to a different result file.
- The environment variables `ARMS`, `SEEDS`, `EPOCHS`, and `LONG_EPOCHS` select the configurations, the seeds, and the number of epochs. Example for stage 2:

```bash
SEEDS="3 4 5 6 7" ARMS="baseline baseline_long inner_l1" bash examples/run_colab_suite.sh
```

## 8. Measured results (seed 0, Colab L4)

We executed the final run with `SEEDS="0"`, `AMP=fp16`, and `LONG_EPOCHS=110`. The 8 records live in `runs/colab/focused_suite.jsonl`. Because one seed cannot produce a 95% confidence interval, `examples/summarize_suite.py` prints `n/a` for verdicts. The tables below report the seed 0 differences for directional reading.

| Configuration | Epochs | Test acc (%) | Train acc (%) | Minutes | Against `baseline` | Against `baseline_long` | Export ×2 / ×3 (%) |
|---|---|---|---|---|---|---|---|
| `baseline` | 40 | 70.41 | 86.01 | 6.83 | +0.00 | −1.46 | — |
| `baseline_long` | 110 | **71.87** | 96.39 | 18.80 | +1.46 | +0.00 | — |
| `inner_nosort` | 40 | 70.68 | 86.60 | 19.98 | +0.27 | −1.19 | 71.05 / 70.96 |
| `inner_l1` | 40 | 70.33 | 86.90 | 19.36 | −0.08 | −1.54 | 71.26 / 71.36 |
| `inner_gamma` | 40 | 68.71 | 83.51 | 19.49 | −1.70 | −3.16 | 70.04 / 69.88 |
| `all_nosort` | 40 | 69.57 | 84.53 | 19.99 | −0.84 | −2.30 | 70.96 / 70.84 |
| `all_l1` | 40 | 69.70 | 85.26 | 19.81 | −0.71 | −2.17 | 70.90 / 71.37 |
| `distill` | 40 | 71.02 | 85.39 | 29.14 | +0.61 | −0.85 | 71.71 / 72.52 |

Ablation differences for seed 0 (percentage points):

| Comparison | Difference (points) | Observation |
|---|---|---|
| `inner_l1` against `inner_nosort` | −0.35 | L1 sorting on inner groups does not beat no sorting |
| `inner_gamma` against `inner_nosort` | −1.97 | BN γ sorting drops base-model accuracy clearly |
| `inner_gamma` against `inner_l1` | −1.62 | BN γ sorting trails L1 sorting |
| `all_nosort` against `inner_nosort` | −1.11 | Widening all free groups trails inner-only widening |
| `all_l1` against `inner_l1` | −0.63 | Widening and sorting all free groups still trails inner-only |
| `distill` against `inner_l1` | +0.69 | Inplace distillation lifts base and ×3 accuracy, at the highest compute cost |

Summary: changing the total stride to 8 lifts the 40-epoch baseline from 41.61% to 70.41%, and inner-only widening avoids outer-group interference. Still, spending the same GPU time on 110-epoch `baseline_long` (18.80 minutes, 71.87%) beats every NetAug and inplace distillation setting. The conclusion in [README.en.md](../../README.en.md) stays unchanged.
