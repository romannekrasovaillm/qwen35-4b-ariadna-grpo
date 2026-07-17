# Qwen3.5-4B Ariadna — GRPO Post-Training

GRPO (Group Relative Policy Optimization) пост-тренинг модели Qwen3.5-4B для задачи объяснения ML-концептов. 5 итераций (v6–v10).

## Модели

| Модель | Описание | Ссылка |
|--------|----------|--------|
| CPT | Continued Pre-Training (124K arXiv-концептов) | [Rob1234567/qwen3.5-4b-ariadna-cpt-v1](https://huggingface.co/Rob1234567/qwen3.5-4b-ariadna-cpt-v1) |
| SFT | Supervised Fine-Tuning (LoRA, instruction-формат) | [Rob1234567/qwen3.5-4b-ariadna-sft-v1](https://huggingface.co/Rob1234567/qwen3.5-4b-ariadna-sft-v1) |
| GRPO v10 | Reinforcement Learning (KAT 3-level + GRM) | [Rob1234567/qwen3.5-4b-ariadna-grpo-v1](https://huggingface.co/Rob1234567/qwen3.5-4b-ariadna-grpo-v1) |
| GGUF Q4_K_M | Quantized for llama.cpp | [Rob1234567/qwen3.5-4b-ariadna-grpo-v1-gguf](https://huggingface.co/Rob1234567/qwen3.5-4b-ariadna-grpo-v1-gguf) |

## Результаты

| Версия | Подход | Reward | Итог |
|--------|--------|--------|------|
| v6 | Классификация, static baseline | 0.15 | Нестабилен, ACR=0.40 |
| v7 | Классификация, group-relative | 0.20 | Падает |
| v8 | Объяснение, keyword% | 0.47 | Стабилен, нет роста |
| v9 | Hybrid + 3 GATE-фикса | 0.59 | Стабилен, нет роста |
| **v10** | **KAT 3-level + GRM** | **0.71** | **Стабилен 800 шагов** |

### Эвалюация: SFT vs GRPO

| Тест | SFT | GRPO v3 (без GRM) | GRPO v10 (с GRM) |
|------|-----|-------------------|-------------------|
| Объяснение (T=0) | 18% kw | — | **18% kw (= SFT)** |
| Классификация | **70%** | 60% (-10 п.п.) | — |
| Харнесс (12 запр.) | — | 58% | —* |

*GRPO v10 GGUF требует отладки llama.cpp-совместимости. Прямой тест через transformers подтверждает функциональность.

**Ключевой вывод**: GRM (model-based reward) предотвращает деградацию. Без GRM — -10 п.п. С GRM — качество SFT сохранено.

## Технический отчёт

📄 **[GRPO_v10_Technical_Report.pdf](GRPO_v10_Technical_Report.pdf)** — полный отчёт:
- Курирование данных (Ariadna v4.0, 122K концептов)
- CPT → SFT → GRPO пайплайн
- 5 версий GRPO с графиками
- Эвалюация SFT vs GRPO (прямые тесты)
- Анализ отказов (grpo-failure-analysis)
- Развёртывание в агентном харнессе Claude Code

## Структура репозитория

- `grpo_v6.py`–`grpo_v10.py` — скрипты обучения
- `convert_gguf.sh` — конвертация safetensors → GGUF Q4_K_M
- `test_baseline.py` — тест классификации SFT vs GRPO
- `test_v8_explain.py` — тест объяснения концептов
- `report_data.json` — метрики обучения всех версий

## Инфраструктура

- GPU: vast.ai H100 80GB / RTX 4090 24GB
- Стек: torch 2.5.1+cu124, transformers 5.14, accelerate
- llama.cpp для инференса (Q4_K_M, 2.6 GB)
- Суммарно ~50 часов GPU, ~$160 compute
