#!/usr/bin/env bash
# ask_expert_v10.sh — запрос к v10 (GRPO, порт 8082)
# Лучше для базовых терминов (быстрее, структурнее)
export EXPERT_ENDPOINT="http://127.0.0.1:8082/v1"
export EXPERT_MODEL="/home/roman/models/ariadna-grpo/qwen35-4b-ariadna-grpo-v10.Q4_K_M.gguf"
export EXPERT_API_KEY="local-key"
export EXPERT_TEMP="${EXPERT_TEMP:-0.2}"
export EXPERT_MAX_TOKENS="${EXPERT_MAX_TOKENS:-700}"
exec ~/bin/ask_expert.sh "$@"
