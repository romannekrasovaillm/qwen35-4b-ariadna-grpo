#!/usr/bin/env bash
# ask_expert_v1.sh — запрос к v1 (SFT baseline, порт 8081)
# Лучше для редких/специализированных терминов (меньше catastrophic forgetting)
export EXPERT_ENDPOINT="http://127.0.0.1:8081/v1"
export EXPERT_MODEL="/home/roman/models/ariadna-grpo/model-Q4_K_M.gguf"
export EXPERT_API_KEY="local-key"
export EXPERT_TEMP="${EXPERT_TEMP:-0.2}"
export EXPERT_MAX_TOKENS="${EXPERT_MAX_TOKENS:-700}"
exec ~/bin/ask_expert.sh "$@"
