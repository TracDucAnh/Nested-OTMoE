#!/usr/bin/env bash
# Nested-OTMoE end to end: multi-GPU training -> data-parallel downstream evaluation -> results table.
#
#   bash scripts/run_nested_otmoe.sh                         # all visible GPUs, default config
#   NGPU=4 RUN_NAME=nested_lot0.5 bash scripts/run_nested_otmoe.sh --lambda_ot 0.5   # extra args go to train.py
#   SKIP_TRAIN=1 RUN_NAME=nested_otmoe bash scripts/run_nested_otmoe.sh             # only (re-)evaluate
#
# Re-running the script is safe: training resumes from the latest checkpoint (--resume_from_checkpoint auto)
# and evaluation skips every (benchmark, language) whose result file already exists.
#
# OOM handling (no manual tuning needed on 80 GB GPUs):
#   training  task step : the batch is redone in chunks of half the size, gradients accumulated (exact)
#             align step: the micro-batch is halved and the step redone, gradients accumulated (exact)
#   evaluation          : a batch that OOMs is split in half recursively; a single example that still OOMs is skipped
#
# Environment variables (defaults in brackets):
#   NGPU [all GPUs]  CONFIG [configs/train/nested_otmoe.yaml]  EVAL_CONFIG [configs/eval/qwen15_moe.yaml]
#   RUN_NAME [nested_otmoe]  CKPT_ROOT [checkpoints/qwen15_moe]  RESULTS_ROOT [results/qwen15_moe]
#   BENCHMARKS ["xnli xquad mmmlu"]  EVAL_BATCH_SIZE [16]  GEN_BATCH_SIZE [64]  SKIP_TRAIN [0]  SKIP_EVAL [0]
#   MASTER_PORT [29500]  EVAL_EXTRA_ARGS [""] (extra flags for scripts/evaluate.py, e.g. "--max_examples 50")

set -euo pipefail
cd "$(dirname "$0")/.."

NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}
CONFIG=${CONFIG:-configs/train/nested_otmoe.yaml}
EVAL_CONFIG=${EVAL_CONFIG:-configs/eval/qwen15_moe.yaml}
RUN_NAME=${RUN_NAME:-nested_otmoe}
CKPT_ROOT=${CKPT_ROOT:-checkpoints/qwen15_moe}
RESULTS_ROOT=${RESULTS_ROOT:-results/qwen15_moe}
BENCHMARKS=${BENCHMARKS:-"xnli xquad mmmlu"}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-16}
GEN_BATCH_SIZE=${GEN_BATCH_SIZE:-64}
MASTER_PORT=${MASTER_PORT:-29500}
SKIP_TRAIN=${SKIP_TRAIN:-0}
SKIP_EVAL=${SKIP_EVAL:-0}
PYTHON=${PYTHON:-python}
read -r -a EVAL_EXTRA <<< "${EVAL_EXTRA_ARGS:-}"

if [[ "${NGPU}" -lt 1 ]]; then
  echo "no GPU found (set NGPU explicitly)" >&2
  exit 1
fi

OUT_DIR="${CKPT_ROOT}/${RUN_NAME}"
RES_DIR="${RESULTS_ROOT}/${RUN_NAME}"
LOG_DIR="${RES_DIR}/logs"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}  # less fragmentation -> fewer OOMs
export TOKENIZERS_PARALLELISM=false

echo "== Nested-OTMoE | run=${RUN_NAME} | GPUs=${NGPU} | config=${CONFIG}"

# ------------------------------------------------------------------------------------------- 1. training
if [[ "${SKIP_TRAIN}" != "1" ]]; then
  echo "== [1/3] training -> ${OUT_DIR} (log: ${LOG_DIR}/train.log)"
  torchrun --standalone --nproc_per_node="${NGPU}" --master_port="${MASTER_PORT}" scripts/train.py \
      --config "${CONFIG}" \
      --output_dir "${OUT_DIR}" \
      --resume_from_checkpoint auto \
      "$@" 2>&1 | tee -a "${LOG_DIR}/train.log"
fi

ADAPTER="${OUT_DIR}/final"
if [[ ! -f "${ADAPTER}/adapter_config.json" ]]; then
  echo "no trained adapter at ${ADAPTER}" >&2
  exit 1
fi
[[ "${SKIP_EVAL}" == "1" ]] && exit 0

# ------------------------------------------------------------------------------- 2. downstream evaluation
# One full model copy per GPU (Qwen1.5-MoE-A2.7B in bf16 ~ 29 GB), each process evaluates its share of the
# (benchmark, language) pairs; a final unsharded pass only aggregates the per-language result files.
EVAL_ARGS=(--config "${EVAL_CONFIG}" --adapter "${ADAPTER}" --output_dir "${RES_DIR}" --run_name "${RUN_NAME}"
           --benchmarks ${BENCHMARKS} --batch_size "${EVAL_BATCH_SIZE}" --gen_batch_size "${GEN_BATCH_SIZE}"
           ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"})

echo "== [2/3] evaluation on ${NGPU} GPU(s): ${BENCHMARKS} -> ${RES_DIR}"
pids=()
cleanup() { for pid in "${pids[@]:-}"; do kill "${pid}" 2>/dev/null || true; done; }
trap cleanup INT TERM
for ((i = 0; i < NGPU; i++)); do
  CUDA_VISIBLE_DEVICES=${i} ${PYTHON} scripts/evaluate.py "${EVAL_ARGS[@]}" --num_shards "${NGPU}" --shard_id "${i}" \
      > "${LOG_DIR}/eval_shard${i}.log" 2>&1 &
  pids+=($!)
done
failed=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "eval shard ${i} failed, see ${LOG_DIR}/eval_shard${i}.log" >&2
    failed=1
  fi
done
trap - INT TERM
[[ "${failed}" == "1" ]] && exit 1

# aggregation pass: every language is done, so no model is loaded here
${PYTHON} scripts/evaluate.py "${EVAL_ARGS[@]}" 2>&1 | tee "${LOG_DIR}/eval_summary.log"

# ---------------------------------------------------------------------------------------- 3. results table
echo "== [3/3] results (${RESULTS_ROOT})"
${PYTHON} scripts/collect_results.py "${RESULTS_ROOT}" --benchmarks ${BENCHMARKS} | tee "${RES_DIR}/table.md"
