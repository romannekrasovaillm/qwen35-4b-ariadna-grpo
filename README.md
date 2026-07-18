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

**Ключевой вывод**: GRM (model-based reward) обеспечивает качественный сигнал награды, но не является механизмом защиты памяти. Без GRM — -10 п.п. (ручные правила дают нестабильный сигнал). С GRM — качество SFT сохранено на базовых понятиях, но catastrophic forgetting редких терминов сохраняется (−4 п.п. на хард-тесте).

## Технический отчёт

📄 **[GRPO_v10_Technical_Report.pdf](GRPO_v10_Technical_Report.pdf)** — полный отчёт:
- Курирование данных (Ariadna v4.0, 122K концептов)
- CPT → SFT → GRPO пайплайн
- 5 версий GRPO с графиками
- Эвалюация SFT vs GRPO (прямые тесты)
- Анализ отказов (grpo-failure-analysis)
- Развёртывание в агентном харнессе Claude Code

### Сравнительное тестирование GGUF v1 (SFT) vs v10 (GRPO) — 2026-07-17

Прямое сравнение через llama-server на 100 вопросах (50 базовых + 50 редких).

**Базовый тест: 50 фундаментальных ML/AI терминов**

| Метрика | V1 SFT | V10 GRPO |
|---------|--------|----------|
| Осмысленных ответов | 40/50 (80%) | **43/50 (86%)** |
| Средняя длина | 98 слов | 106 слов |
| Среднее время | 2781 ms | 2584 ms |

📄 [gguf_v1_vs_v10_comparison.pdf](gguf_v1_vs_v10_comparison.pdf)

**Хард-тест: 50 редких/специализированных терминов**

| Метрика | V1 SFT | V10 GRPO |
|---------|--------|----------|
| Осмысленных ответов | **36/50 (72%)** | 34/50 (68%) |
| Средняя длина | 74 слов | 73 слов |
| Среднее время | 2712 ms | 2876 ms |

📄 [gguf_v1_vs_v10_hard_comparison.pdf](gguf_v1_vs_v10_hard_comparison.pdf)

**Ключевой вывод**: GRPO улучшает базовые понятия (+6 п.п.) за счёт структурирования ответов, но вызывает catastrophic forgetting на редких терминах (−4 п.п.). Рекомендация: v10 для оперативных запросов, v1 для глубоких доменных вопросов.

## Структура репозитория

- `grpo_v6.py`–`grpo_v10.py` — скрипты обучения
- `convert_gguf.sh` — конвертация safetensors → GGUF Q4_K_M
- `test_baseline.py` — тест классификации SFT vs GRPO
- `test_v8_explain.py` — тест объяснения концептов
- `test_50q_compare.py`, `test_50q_hard.py` — скрипты сравнения GGUF
- `generate_comparison_docx.py` — генератор DOCX-отчётов
- `report_data.json` — метрики обучения всех версий
- `test_50q_results.json`, `test_50q_hard_results.json` — сырые результаты тестов

## Доменный субагент для Claude Code

По результатам сравнительного тестирования субагент-эксперт использует **обе модели как инструменты**. Конфигурация — в файлах репозитория.

### Архитектура

```
Основной агент (Claude Code)
   │  делегирует доменный ML/AI-вопрос
   ▼
Субагент domain-expert (этот репозиторий)
   │  выбирает модель под тип вопроса
   ├── ask_expert_v10.sh → v10 GRPO (порт 8082)
   └── ask_expert_v1.sh  → v1 SFT  (порт 8081)
```

### Стратегия маршрутизации

| Тип вопроса | Модель | Почему |
|-------------|--------|--------|
| Базовый/частотный термин | **v10** | +6 п.п., быстрее, структурнее |
| Редкий/специализированный | **v1** | +4 п.п., меньше forgetting |
| Критически важный | **обе** | Кросс-проверка: v10 → v1 |
| v10 ответил пусто | **v1** | Переспрос |

### Установка в Claude Code

```bash
# 1. Скопировать профиль субагента
cp domain_expert_agent.md ~/.claude/agents/domain-expert.md

# 2. Скопировать скрипты-врапперы
cp ask_expert_v1.sh ask_expert_v10.sh ~/bin/
chmod +x ~/bin/ask_expert_v1.sh ~/bin/ask_expert_v10.sh

# 3. Убедиться, что ask_expert.sh доступен
which ask_expert.sh  # должен быть в ~/bin/

# 4. Запустить серверы моделей
llama-server -m model-Q4_K_M.gguf -ngl 99 -c 4096 --jinja \
  --host 127.0.0.1 --port 8081 --api-key local-key &

llama-server -m qwen35-4b-ariadna-grpo-v10.Q4_K_M.gguf \
  -ngl 99 -c 4096 --jinja --host 127.0.0.1 --port 8082 --api-key local-key &
```

### Пример использования

В основном агенте (Claude Code) делегирование происходит автоматически — достаточно спросить о ML/AI-термине:

```
Пользователь: «Что такое catastrophic forgetting в контексте GRPO-посттренинга?»

→ Основной агент определяет: доменный ML/AI-вопрос
→ Делегирует субагенту domain-expert
→ Субагент: «редкий термин» → запрос к v1 через ask_expert_v1.sh
→ Ответ: [эксперт-v1] Catastrophic forgetting — это феномен, при котором
   GRPO-дообучение ухудшает знание редких паттернов из-за того, что
   group-relative advantage смещает policy в сторону частотных ответов.
```

Для критичных вопросов субагент опрашивает обе модели и сравнивает ответы:

```
Пользователь: «GRM предотвращает ли деградацию при GRPO?»

→ Субагент: «критичный вопрос» → v10 + v1
→ [эксперт-v10]: GRM stabilizes reward signal
→ [эксперт-v1]: GRM is a reward model, not a memory mechanism
→ [вывод]: модели согласны — GRM stabilizes reward but does NOT prevent forgetting.
   Предыдущий вывод про «GRM предотвращает деградацию» был неточен.
```

### Файлы конфигурации

- `domain_expert_agent.md` — профиль субагента с протоколом и стратегией выбора модели
- `ask_expert_v1.sh` — враппер для v1 (SFT baseline, порт 8081, 700 токенов)
- `ask_expert_v10.sh` — враппер для v10 (GRPO, порт 8082, 700 токенов)
- Требуется `~/bin/ask_expert.sh` — основной скрипт (из репозитория domain-expert-subagent)

- GPU: vast.ai H100 80GB / RTX 4090 24GB
- Стек: torch 2.5.1+cu124, transformers 5.14, accelerate
- llama.cpp для инференса (Q4_K_M, 2.6 GB)
- Суммарно ~50 часов GPU, ~$160 compute
