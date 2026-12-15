#!/usr/bin/env bash
# Start an OpenAI-compatible vLLM server. Tested settings for one 16 GB T4 (Kaggle / Colab).
#   bash scripts/serve_vllm.sh teacher   # 7B teacher, AWQ 4-bit
#   bash scripts/serve_vllm.sh student   # 1.5B base + our LoRA adapter
#   bash scripts/serve_vllm.sh base      # 1.5B base without the adapter (baseline)
set -euo pipefail

MODE="${1:-teacher}"
PORT="${PORT:-8000}"
LORA_DIR="${LORA_DIR:-runs/lora-qwen1.5b}"
TEACHER="${TEACHER:-Qwen/Qwen2.5-7B-Instruct-AWQ}"
STUDENT="${STUDENT:-Qwen/Qwen2.5-1.5B-Instruct}"

# T4 has no bf16, so --dtype half. Keep context short: postings fit in 4k tokens.
COMMON=(--dtype half --max-model-len 4096 --gpu-memory-utilization 0.90 --port "$PORT")

case "$MODE" in
  teacher)
    exec vllm serve "$TEACHER" --quantization awq "${COMMON[@]}"
    ;;
  student)
    exec vllm serve "$STUDENT" "${COMMON[@]}" \
      --enable-lora --max-lora-rank 16 --lora-modules "jobx-lora=$LORA_DIR"
    ;;
  base)
    exec vllm serve "$STUDENT" "${COMMON[@]}"
    ;;
  *)
    echo "usage: $0 teacher|student|base" >&2
    exit 1
    ;;
esac
