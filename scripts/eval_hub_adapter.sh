#!/usr/bin/env bash
# Evaluate a LoRA adapter hosted on the Hugging Face Hub (default: the MidAlign checkpoint) on MMMLU,
# data-parallel over all GPUs, then print the results table.
#
#   bash scripts/eval_hub_adapter.sh                                         # MidAlign on MMMLU, all GPUs
#   NGPU=4 bash scripts/eval_hub_adapter.sh
#   ADAPTER_REVISION=<commit sha> bash scripts/eval_hub_adapter.sh           # a specific checkpoint (Hub commit)
#   ADAPTER=ducanhdinh/Qwen1.5-MoE-A2.7B-Finetuning RUN_NAME=sft bash scripts/eval_hub_adapter.sh
#   BENCHMARKS="xnli xquad mmmlu" bash scripts/eval_hub_adapter.sh            # more benchmarks
#
# Re-running is safe: languages whose result file already exists are skipped. A batch that OOMs is split in
# half recursively; a single example that still OOMs is skipped and counted in `num_skipped`.
# A private adapter repo needs HF_TOKEN in the environment or in .env.
#
# Environment variables (defaults in brackets):
#   ADAPTER [ducanhdinh/Qwen1.5-MoE-A2.7B-MidAlign]  ADAPTER_REVISION [latest]
#   BASE_MODEL [Qwen/Qwen1.5-MoE-A2.7B]  RUN_NAME [midalign]  RESULTS_ROOT [results/qwen15_moe]
#   BENCHMARKS [mmmlu]  PROMPT_STYLE [auto = training prompt for adapters; "base" = zero-shot prompt]
#   NGPU [all GPUs]  EVAL_BATCH_SIZE [8]  GEN_BATCH_SIZE [64]  EVAL_CONFIG [configs/eval/qwen15_moe.yaml]
#   EVAL_EXTRA_ARGS [""] (extra flags for scripts/evaluate.py, e.g. "--max_examples 50" for a quick test)

set -euo pipefail
cd "$(dirname "$0")/.."

ADAPTER=${ADAPTER:-ducanhdinh/Qwen1.5-MoE-A2.7B-MidAlign}
ADAPTER_REVISION=${ADAPTER_REVISION:-}
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen1.5-MoE-A2.7B}
RUN_NAME=${RUN_NAME:-midalign}
RESULTS_ROOT=${RESULTS_ROOT:-results/qwen15_moe}
BENCHMARKS=${BENCHMARKS:-mmmlu}
PROMPT_STYLE=${PROMPT_STYLE:-auto}
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-8}
GEN_BATCH_SIZE=${GEN_BATCH_SIZE:-64}
EVAL_CONFIG=${EVAL_CONFIG:-configs/eval/qwen15_moe.yaml}
PYTHON=${PYTHON:-python}
read -r -a EVAL_EXTRA <<< "${EVAL_EXTRA_ARGS:-}"

if [[ "${NGPU}" -lt 1 ]]; then
  echo "no GPU found (set NGPU explicitly)" >&2
  exit 1
fi

RES_DIR="${RESULTS_ROOT}/${RUN_NAME}"
LOG_DIR="${RES_DIR}/logs"
mkdir -p "${LOG_DIR}"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false

echo "== eval ${ADAPTER}${ADAPTER_REVISION:+@${ADAPTER_REVISION}} | ${BENCHMARKS} | GPUs=${NGPU} -> ${RES_DIR}"

# ------------------------------------------------------------- 1. download once (fails fast on a bad repo / token)
${PYTHON} - "${ADAPTER}" "${ADAPTER_REVISION}" "${BASE_MODEL}" <<'EOF'
import sys
sys.path.insert(0, "src")
from huggingface_hub import snapshot_download
from otmoe.utils.common import load_hf_token

adapter, revision, base = sys.argv[1], sys.argv[2] or None, sys.argv[3]
token = load_hf_token(".env", None)
print("adapter ->", snapshot_download(adapter, revision=revision, token=token))
print("base    ->", snapshot_download(base, token=token, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.py"]))
EOF

EVAL_ARGS=(--config "${EVAL_CONFIG}" --model_name_or_path "${BASE_MODEL}" --adapter "${ADAPTER}"
           --output_dir "${RES_DIR}" --run_name "${RUN_NAME}" --benchmarks ${BENCHMARKS}
           --prompt_style "${PROMPT_STYLE}" --batch_size "${EVAL_BATCH_SIZE}" --gen_batch_size "${GEN_BATCH_SIZE}"
           ${ADAPTER_REVISION:+--adapter_revision "${ADAPTER_REVISION}"}
           ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"})

# ------------------------------------------------------------- 2. one process per GPU, each takes a share of the languages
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

# ------------------------------------------------------------- 3. aggregate (no model loaded) and print the table
${PYTHON} scripts/evaluate.py "${EVAL_ARGS[@]}" 2>&1 | tee "${LOG_DIR}/eval_summary.log"
${PYTHON} scripts/collect_results.py "${RESULTS_ROOT}" --benchmarks ${BENCHMARKS} | tee "${RES_DIR}/table.md"
