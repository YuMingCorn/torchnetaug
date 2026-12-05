#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-runs/colab/focused_suite.jsonl}"
AMP="${AMP:-fp16}"
EPOCHS="${EPOCHS:-40}"
LONG_EPOCHS="${LONG_EPOCHS:-110}"
SEEDS="${SEEDS:-0 1 2}"
ARMS="${ARMS:-baseline inner_nosort inner_l1 inner_gamma all_nosort all_l1 distill baseline_long}"
PYTHON_CMD="${PYTHON_CMD:-uv run python}"
LABEL_SMOOTHING="${LABEL_SMOOTHING:-0.1}"

echo "Writing results to ${OUT} (AMP=${AMP}, EPOCHS=${EPOCHS}, LONG_EPOCHS=${LONG_EPOCHS}, SEEDS=${SEEDS})"
echo "Arms: ${ARMS}"

run_job() {
  ${PYTHON_CMD} examples/colab_experiments.py \
    --model mbv2_035_cifar --seed "${SEED}" --amp "${AMP}" --warmup 5 \
    --label-smoothing "${LABEL_SMOOTHING}" --out "${OUT}" "$@"
}

run_arm() {
  case "$1" in
    baseline)
      run_job --method baseline --epochs "${EPOCHS}"
      ;;
    baseline_long)
      run_job --method baseline --epochs "${LONG_EPOCHS}"
      ;;
    inner_nosort)
      run_job --method netaug --epochs "${EPOCHS}" --init max --widen-scope inner --sort-every 0
      ;;
    inner_l1)
      run_job --method netaug --epochs "${EPOCHS}" --init max --widen-scope inner \
        --sort-every 5 --sort-scope inner --sort-metric l1 --stop-sort 0.25
      ;;
    inner_gamma)
      run_job --method netaug --epochs "${EPOCHS}" --init max --widen-scope inner \
        --sort-every 5 --sort-scope inner --sort-metric bn_gamma --stop-sort 0.25
      ;;
    all_nosort)
      run_job --method netaug --epochs "${EPOCHS}" --init max --widen-scope all --sort-every 0
      ;;
    all_l1)
      run_job --method netaug --epochs "${EPOCHS}" --init max --widen-scope all \
        --sort-every 5 --sort-scope all --sort-metric l1 --stop-sort 0.25
      ;;
    distill)
      run_job --method inplace_distill --epochs "${EPOCHS}" --init max --widen-scope inner \
        --sort-every 5 --sort-scope inner --sort-metric l1 --stop-sort 0.25 \
        --kd-temp 2.0 --kd-weight 1.0 --kd-hard-weight 0.5 --sandwich-random 1
      ;;
    *)
      echo "Unknown arm: $1" >&2
      exit 2
      ;;
  esac
}

for SEED in ${SEEDS}; do
  for ARM in ${ARMS}; do
    echo "=== seed=${SEED} arm=${ARM} ==="
    run_arm "${ARM}"
  done
done
