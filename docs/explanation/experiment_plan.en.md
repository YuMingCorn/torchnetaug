# torchnetaug focused suite protocol

[繁體中文](experiment_plan.md) | **English**

Date: 2026-12-11 (execution), 2026-12-13 (archived at closeout). This document records the pre-registered protocol, arms, decision rules, and execution workflow for the stride-8 MobileNetV2 focused suite. See [Section 5 of experiments.en.md](experiments.en.md#5-stride-8-mobilenetv2-focused-suite-seed-0-colab-l4) for measured results and `focused_suite.png`. See [audit_and_improvements.en.md](audit_and_improvements.en.md) for the improvement analysis and [glossary.md](../reference/glossary.md) for terms.

## 1. Key points

1. **This protocol is now archived at project closeout.** We ran all 8 arms for seed 0 on Colab L4 (fp16) and stopped without stage 2.
2. **The protocol targets four unsuitable earlier defaults.** Changes include stride-8 MobileNetV2, inner-only widening, full max-width initialization, and early-training sorting.
3. **An equal-time baseline anchors the compute comparison.** Stage-0 timing set `baseline_long` to 110 epochs to match NetAug GPU time.
4. **Decision rules stay fixed before execution.** `examples/summarize_suite.py` computes 95% confidence interval verdicts and prints `n/a` for single-seed runs.
5. **All measured results live in the main experiment report.** See [Section 5 of experiments.en.md](experiments.en.md#5-stride-8-mobilenetv2-focused-suite-seed-0-colab-l4) for tables and charts. The conclusion in [README.en.md](../../README.en.md) stays unchanged.

```mermaid
flowchart LR
    S0["Stage 0<br/>Colab smoke test and timing"] --> S1["Stage 1<br/>8 arms × 3 seeds"]
    S1 --> D{"Does any arm pass<br/>the screening rule?"}
    D -- "Yes" --> S2["Stage 2<br/>at most 2 arms get 8 seeds"]
    D -- "No" --> W["Update docs<br/>keep conclusion"]
    S2 --> W2["Update docs<br/>apply Section 5"]
```

## 2. Basis

The 2026-11-29 diagnosis found no implementation error, but it identified four unsuitable defaults. This protocol tests each fix.

| Earlier setting | Observation | Protocol setting |
|---|---|---|
| Widen and sort all free groups | Sorting the pre-classifier group moves 538 channels into base and shifts output by 0.582; inner-only sorting shifts output by 5.25e-6 | Widen and sort inner groups only, and keep all-group arms as controls |
| Keep base weights and initialize only new channels | New channels have smaller weight standard deviation, so sorting moves no channel | Re-initialize the full max-width network (`--init max`) |
| Sort every epoch, or never | Earlier runs did not test sorting only in early training | Sort every 5 epochs after warmup and stop in the last 25% of epochs |
| MobileNetV2 with total stride 32 | A 32×32 input shrinks to 1×1 and baseline reaches only 41.61% | Total stride 8 with a 4×4 final feature map |

## 3. Arms

Shared recipe: 40 epochs, batch 128, Nesterov SGD, lr 0.1 cosine, 5 warmup epochs, weight decay 5e-4, label smoothing 0.1, and fp16 autocast. `examples/run_colab_suite.sh` runs each arm under the script name in parentheses.

| Arm | Method | Widen scope | Channel sorting | Local minutes per epoch |
|---|---|---|---|---|
| Baseline (`baseline`) | Train only the base model | None | None | 0.13 |
| Equal-time baseline (`baseline_long`) | Train only the base model, 110 epochs | None | None | 0.13 |
| NetAug inner (`inner_nosort`) | NetAug | Inner groups | None | 0.36 |
| NetAug inner + L1 sorting (`inner_l1`) | NetAug | Inner groups | Inner groups, L1 importance | 0.36 |
| NetAug inner + BN γ sorting (`inner_gamma`) | NetAug | Inner groups | Inner groups, absolute BN γ | 0.36 |
| NetAug all (`all_nosort`) | NetAug | All free groups | None | 0.39 |
| NetAug all + L1 sorting (`all_l1`) | NetAug | All free groups | All free groups, L1 importance | 0.39 |
| Inplace distillation (`distill`) | Sandwich sampling with KL inplace distillation | Inner groups | Inner groups, L1 importance | 0.63 |

Inplace distillation trains 3 networks per step. The max-width network trains on hard labels. The base model and 1 random augmented network train on max-width logits (temperature 2.0), and the base model adds a 0.5-weighted label loss.

## 4. Comparisons

Each comparison computes the paired same-seed difference of base model test accuracy.

| Comparison | Question |
|---|---|
| `inner_nosort` against `baseline` | Does inner-only NetAug improve accuracy? |
| `inner_l1` and `inner_gamma` against `inner_nosort` | Does channel sorting help, and which importance metric works better? |
| `all_nosort` and `all_l1` against `inner_nosort` and `inner_l1` | Does widening and sorting all free groups trail inner-only? |
| `distill` against `inner_l1` | Does KL inplace distillation beat NetAug's augmented loss? |
| Each arm against `baseline_long` | At equal GPU time, does NetAug beat the equal-time baseline? |

## 5. Decision rules

We fixed these rules before running any job. `examples/summarize_suite.py` prints each verdict automatically.

1. **Paired verdict.** A 95% Student t confidence interval with lower bound above 0 reads as "gain". An upper bound below +0.5 points reads as "no practical gain". All other intervals read as "undecided". Section 4 ablations share this rule without affecting stage-2 selection.
2. **Stage-1 screening (3 seeds).** An arm advances to stage 2 when its verdict against `baseline` reads as "gain". It also advances when the verdict reads as "undecided" with mean gain at least +0.3 points. Keep at most the top 2 arms.
3. **Stage-2 confirmation (8 seeds).** Extend selected arms, `baseline`, and `baseline_long` to 8 seeds. Judge the final outcome on seeds 3 to 7 because seeds 0 to 2 selected the arms.
4. **Conclusion update threshold.** If an arm gains against both `baseline` and `baseline_long`, conclude that NetAug works in this scope. If it gains only against `baseline`, note that the equal-time baseline uses compute better.
5. **Other outcomes and closeout.** Otherwise keep the conclusion in [README.en.md](../../README.en.md). We closed the study after Colab L4 seed 0 without running stage 2.

## 6. Cost

Local times measure epoch 2 of the runner (RTX 3060 Ti, fp16) without data loading or evaluation. T4 estimates scale local times by 1.8× from earlier TinyResNet runs. `baseline_long` epochs equal 40 times the NetAug-inner-to-baseline epoch ratio, rounded to a multiple of 10.

| Stage | Content | Local | Colab T4 (estimate) |
|---|---|---|---|
| 0 | Smoke test and 1 timed epoch per arm | 5 minutes | 10 to 15 minutes |
| 1 | 8 arms × 3 seeds | About 6 hours | 11 to 13 hours |
| 2 | At most 2 arms plus 2 baselines, 5 more seeds | 4 to 7 hours | 7 to 15 hours |

- One full seed (8 runs) takes about 2 hours locally and 3.6 to 4.3 hours on a T4.
- Inplace distillation takes about 4.9× baseline time locally, or 4.0× on Colab L4. Stage 2 would add a 200-epoch baseline (`LONG_EPOCHS=200`).
- We ran seed 0 on Colab L4 (fp16). Stage-0 epoch-2 times were 10.4 seconds for `baseline`, 28.9 seconds for both `netaug` scopes, and 41.8 seconds for `distill`. The 2.78 ratio set `LONG_EPOCHS=110`, and all 8 seed-0 runs took 153.40 minutes (2.56 hours).
- Run every arm of one comparison on the same GPU type and autocast precision.

## 7. Procedure

```mermaid
flowchart TD
    A["Start a Colab GPU session"] --> B["Fetch code and install package"]
    B --> C["Upload CIFAR-100 and verify MD5"]
    C --> D["Smoke test: 1 epoch for each of 3 methods"]
    D --> E["Run run_colab_suite.sh in the background"]
    E --> F["Download the result file every 10 minutes"]
    F --> G{"Did the focused suite finish,<br/>or did Colab reclaim the session?"}
    G -- "Finished" --> H["Stop the session<br/>run summarize_suite.py"]
    G -- "Reclaimed" --> A
```

- Save results to `runs/colab/focused_suite.jsonl`, and write smoke tests to a separate file. The runner skips completed arms so a new session resumes cleanly.
- The script finishes all 8 arms of one seed before starting the next seed, keeping paired data intact after interruptions.
- If Colab cannot allocate a GPU, run single-seed batches locally into a separate file. Never mix machines inside one paired comparison.
- Use `ARMS`, `SEEDS`, `EPOCHS`, and `LONG_EPOCHS` to select arms, seeds, and epochs. To reproduce seed 0 and regenerate the figure, run:

```bash
SEEDS="0" AMP=fp16 LONG_EPOCHS=110 bash examples/run_colab_suite.sh runs/colab/focused_suite.jsonl
uv run python examples/summarize_suite.py runs/colab/focused_suite.jsonl --plot docs/figures
```
