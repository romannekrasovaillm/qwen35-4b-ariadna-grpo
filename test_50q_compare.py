#!/usr/bin/env python3
"""Systematic comparison of two GGUF models on 50 ML/AI domain questions.
Queries v1 (port 8081) and v10 (port 8082) with identical prompts.
Saves raw results to JSON, then generates DOCX report."""

import json, time, os, sys, re
import urllib.request, urllib.error
from datetime import datetime

# ── Config ──────────────────────────────────────────────────
MODELS = {
    "v1":  {"port": 8081, "name": "model-Q4_K_M.gguf (v1)"},
    "v10": {"port": 8082, "name": "qwen35-4b-ariadna-grpo-v10.Q4_K_M (v10)"},
}
API_KEY = "local-key"
OUT_JSON = os.path.expanduser("~/models/ariadna-grpo/test_50q_results.json")
OUT_DOCX = os.path.expanduser("~/Загрузки/gguf_v1_vs_v10_comparison.docx")

# ── 50 domain questions in 5 categories ─────────────────────
QUESTIONS = [
    # ── ML Fundamentals (1-10) ──
    ("ML Fundamentals", "Градиентный спуск — это"),
    ("ML Fundamentals", "Оверфиттинг — это явление, при котором"),
    ("ML Fundamentals", "Регуляризация в машинном обучении — это"),
    ("ML Fundamentals", "Batch Normalization — это"),
    ("ML Fundamentals", "Dropout — это техника регуляризации, при которой"),
    ("ML Fundamentals", "Функция активации ReLU — это"),
    ("ML Fundamentals", "Learning Rate (скорость обучения) — это"),
    ("ML Fundamentals", "Кросс-валидация — это метод оценки модели, при котором"),
    ("ML Fundamentals", "Log loss (кросс-энтропия) — это функция потерь, которая"),
    ("ML Fundamentals", "Backpropagation — это алгоритм, который"),

    # ── Архитектуры (11-20) ──
    ("Архитектуры", "Transformer — это архитектура, в которой"),
    ("Архитектуры", "Механизм Attention (внимание) — это"),
    ("Архитектуры", "Mamba (State Space Model) — это архитектура, которая"),
    ("Архитектуры", "Gated DeltaNet — это"),
    ("Архитектуры", "Mixture of Experts (MoE) — это архитектура, где"),
    ("Архитектуры", "Residual Network (ResNet) — это архитектура с"),
    ("Архитектуры", "U-Net — это архитектура, которая применяется для"),
    ("Архитектуры", "Diffusion Models — это генеративные модели, которые"),
    ("Архитектуры", "GAN (Generative Adversarial Network) — это"),
    ("Архитектуры", "Autoencoder — это архитектура, состоящая из"),

    # ── Методы обучения (21-30) ──
    ("Методы обучения", "LoRA (Low-Rank Adaptation) — это метод, при котором"),
    ("Методы обучения", "GRPO (Group Relative Policy Optimization) — это"),
    ("Методы обучения", "RLHF (Reinforcement Learning from Human Feedback) — это"),
    ("Методы обучения", "SFT (Supervised Fine-Tuning) — это этап обучения, на котором"),
    ("Методы обучения", "DPO (Direct Preference Optimization) — это метод, который"),
    ("Методы обучения", "PPO (Proximal Policy Optimization) — это алгоритм, который"),
    ("Методы обучения", "Квантизация модели (Q4_K_M, GGUF) — это"),
    ("Методы обучения", "Knowledge Distillation — это метод, при котором"),
    ("Методы обучения", "Curriculum Learning — это стратегия обучения, где"),
    ("Методы обучения", "Federated Learning — это подход, при котором"),

    # ── LLM-специфика (31-40) ──
    ("LLM-специфика", "KV Cache — это механизм, который"),
    ("LLM-специфика", "RoPE (Rotary Position Embeddings) — это"),
    ("LLM-специфика", "Flash Attention — это алгоритм, который"),
    ("LLM-специфика", "Speculative Decoding — это техника, при которой"),
    ("LLM-специфика", "Grouped Query Attention (GQA) — это"),
    ("LLM-специфика", "RAG (Retrieval-Augmented Generation) — это подход, где"),
    ("LLM-специфика", "Chain-of-Thought (CoT) — это техника промптинга, при которой"),
    ("LLM-специфика", "Tokenization (BPE, SentencePiece) — это процесс"),
    ("LLM-специфика", "Context Length Extrapolation — это техника, позволяющая"),
    ("LLM-специфика", "Prompt Engineering — это практика"),

    # ── Оценка и концепты (41-50) ──
    ("Оценка и концепты", "Perplexity — это метрика, которая измеряет"),
    ("Оценка и концепты", "BLEU Score — это метрика, используемая для"),
    ("Оценка и концепты", "Галлюцинации в LLM — это явление, когда модель"),
    ("Оценка и концепты", "Mode Collapse в генеративных моделях — это"),
    ("Оценка и концепты", "KL-дивергенция — это мера"),
    ("Оценка и концепты", "Энтропия в машинном обучении — это"),
    ("Оценка и концепты", "Эмбеддинги (embeddings) — это"),
    ("Оценка и концепты", "Scaling Laws (законы масштабирования) — это эмпирические закономерности, показывающие"),
    ("Оценка и концепты", "Fine-tuning против Pre-training: ключевое отличие в том, что"),
    ("Оценка и концепты", "Grokking — это феномен, при котором модель"),
]


def query_model(port: int, prompt: str, timeout: int = 60) -> dict:
    """Send one question to llama-server, return {answer, words, meaningful, time_ms}."""
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = json.dumps({
        "model": "local",
        "messages": [
            {"role": "system", "content": "Ты — эксперт по машинному обучению и AI. Отвечай кратко, точно, по делу. Дай определение или объяснение понятия."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.2,
        "max_tokens": 700,
        "stream": False,
    }).encode("utf-8")

    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}",
    })

    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            data = json.loads(raw)
    except Exception as e:
        return {"answer": f"ERROR: {e}", "words": 0, "meaningful": False, "time_ms": 0}

    elapsed_ms = int((time.time() - t0) * 1000)

    try:
        answer = data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError):
        answer = ""

    words = len(answer.split()) if answer else 0
    meaningful = words >= 3 and "ERROR:" not in answer

    return {
        "answer": answer,
        "words": words,
        "meaningful": meaningful,
        "time_ms": elapsed_ms,
    }


def meaning_score(words: int) -> str:
    """Quick quality heuristic based on answer length."""
    if words < 3:  return "❌ empty"
    if words < 10: return "⚠ short"
    if words < 30: return "✓ ok"
    if words < 80: return "✓ good"
    return "✓ detailed"


def main():
    print("=" * 60)
    print("GGUF v1 vs v10 — 50 domain questions")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    all_results = {}

    for model_key, model_cfg in MODELS.items():
        print(f"\n{'─'*40}")
        print(f"Testing {model_key.upper()}: {model_cfg['name']} (port {model_cfg['port']})")
        print(f"{'─'*40}")

        model_results = []
        meaningful_count = 0
        total_words = 0
        total_time = 0

        for i, (cat, question) in enumerate(QUESTIONS):
            prompt = f"Дай краткое и точное определение: {question}"
            result = query_model(model_cfg["port"], prompt)
            result["question"] = question
            result["category"] = cat
            result["n"] = i + 1

            if result["meaningful"]:
                meaningful_count += 1
            total_words += result["words"]
            total_time += result["time_ms"]

            ms = meaning_score(result["words"])
            bar = "▓" * min(result["words"] // 10, 15)
            print(f"  [{i+1:2d}] {ms} | {result['words']:3d}w | {result['time_ms']:5d}ms | {question[:60]}...")
            if result["words"] > 0:
                print(f"       {result['answer'][:120]}")

            model_results.append(result)

        n = len(QUESTIONS)
        avg_words = total_words / n
        avg_time = total_time / n
        m_rate = meaningful_count / n * 100

        print(f"\n  → {model_key.upper()} Summary: meaningful={meaningful_count}/{n} ({m_rate:.0f}%), "
              f"avg_words={avg_words:.1f}, avg_time={avg_time:.0f}ms")

        all_results[model_key] = {
            "config": model_cfg,
            "summary": {
                "meaningful_count": meaningful_count,
                "total": n,
                "meaningful_rate": round(m_rate, 1),
                "avg_words": round(avg_words, 1),
                "avg_time_ms": round(avg_time, 0),
            },
            "results": model_results,
        }

    # Save raw JSON
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nRaw results saved to: {OUT_JSON}")

    return all_results


if __name__ == "__main__":
    main()
