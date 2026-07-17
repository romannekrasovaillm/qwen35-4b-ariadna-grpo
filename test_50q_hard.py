#!/usr/bin/env python3
"""Hard-mode comparison: 50 rare/specialized ML/AI terms from article library.
Sources: ANALYSIS_DEEP_DIVE.md, ANALYSIS_agent_architecture.md, KEY_CONCEPTUAL_TRENDS.md"""

import json, time, os, re, urllib.request, urllib.error
from datetime import datetime

MODELS = {
    "v1":  {"port": 8081, "name": "model-Q4_K_M.gguf (v1)"},
    "v10": {"port": 8082, "name": "qwen35-4b-ariadna-grpo-v10.Q4_K_M (v10)"},
}
API_KEY = "local-key"
OUT_JSON = os.path.expanduser("~/models/ariadna-grpo/test_50q_hard_results.json")
OUT_DOCX = os.path.expanduser("~/Загрузки/gguf_v1_vs_v10_hard_comparison.docx")

# 50 RARE/ADVANCED questions drawn from the article library
QUESTIONS = [
    # ── Memory & Agent Architecture (1-12) ──
    ("Память и агенты", "Governed Memory — это инфраструктурный слой памяти, который"),
    ("Память и агенты", "Dual Memory Store (в контексте RL-агентов) — это архитектура, где"),
    ("Память и агенты", "HyPE (Hypothetical Prompt Enrichment) — это техника, при которой"),
    ("Память и агенты", "In-Situ Self-Evolution в контексте памяти агента — это"),
    ("Память и агенты", "Compiled Memory (Atlas Memory Kernel) — это подход, при котором"),
    ("Память и агенты", "Memory-as-Ontology (Constitutional Memory Architecture) — это парадигма, где"),
    ("Память и агенты", "Parametric Memory Competition (Library Theorem) — это феномен, когда"),
    ("Память и агенты", "Memanto (Typed Semantic Memory) — это memory layer, который"),
    ("Память и агенты", "DOVA (Deliberation-First Multi-Agent Orchestration) — это"),
    ("Память и агенты", "ABSTRAL — Coordination Tax в мульти-агентных системах — это"),
    ("Память и агенты", "Mandela Effect в LLM Multi-Agent системах — это феномен, при котором"),
    ("Память и агенты", "CAAF (Convergent AI Agent Framework) — это архитектурный подход, отделяющий"),

    # ── RL/Post-training rare methods (13-26) ──
    ("RL и пост-тренинг", "GRPO с групповой относительной оценкой (Group Relative Policy Optimization) — это"),
    ("RL и пост-тренинг", "Data Flywheel в контексте RLVR — это архитектура замкнутого цикла, где"),
    ("RL и пост-тренинг", "Semantic Priors (в RLVR-обучении) — это"),
    ("RL и пост-тренинг", "β-модуляция KL-штрафа по кластерам совместимости доменов — это техника, при которой"),
    ("RL и пост-тренинг", "SkillRL (Recursive Skill-Augmented RL) — это"),
    ("RL и пост-тренинг", "Darwin-Gödel Machine — это концепция, в которой"),
    ("RL и пост-тренинг", "MEMO (Memory-Augmented Model Context Optimization) — это self-play фреймворк, который"),
    ("RL и пост-тренинг", "Token-Efficient Self-Evolution через Contextual Information Density Maximization — это"),
    ("RL и пост-тренинг", "ClaimDiff-RL — это метод RL, который"),
    ("RL и пост-тренинг", "Decision Transformer в offline RL — это архитектура, которая"),
    ("RL и пост-тренинг", "PPO с клиппированием (Proximal Policy Optimization) — ключевая идея в том, что"),
    ("RL и пост-тренинг", "RLVR (Reinforcement Learning with Verifiable Rewards) — это подход, где"),
    ("RL и пост-тренинг", "CoSPlay (Cooperative Self-Play at Test Time) — это"),
    ("RL и пост-тренинг", "MAC (Multi-Agent Constitution Learning) — это метод, где"),

    # ── Compute & Inference (27-35) ──
    ("Компьют и инференс", "Mixture of Depths (MoD) — это техника, при которой"),
    ("Компьют и инференс", "Early Exiting в нейронных сетях — это механизм, позволяющий"),
    ("Компьют и инференс", "WavefrontDiffusion: Dynamic Decoding Schedule — это"),
    ("Компьют и инференс", "Conformal Thinking: Risk Control for Reasoning on a Compute Budget — это подход, который"),
    ("Компьют и инференс", "Flash Attention — ключевая оптимизация заключается в"),
    ("Компьют и инференс", "Speculative Decoding — ускорение инференса достигается за счёт"),
    ("Компьют и инференс", "ExpertFlow: Predictive Expert Caching — это метод для эффективного инференса MoE, при котором"),
    ("Компьют и инференс", "RMAAT (Astrocyte-Inspired Memory Compression) — это механизм, вдохновлённый"),
    ("Компьют и инференс", "KV-Cache Eviction: политика вытеснения для управления контекстным окном — это"),

    # ── Architectures & Models (36-45) ──
    ("Архитектуры", "Mamba-2 (Structured State Space Duality) — это архитектура, основанная на"),
    ("Архитектуры", "Gated DeltaNet — это гибридная архитектура, комбинирующая"),
    ("Архитектуры", "GigaNetwork Concept — это архитектурная концепция, предполагающая"),
    ("Архитектуры", "Hourglass Diffusion Transformer (HDiT) — это архитектура для"),
    ("Архитектуры", "GraphRAG (Graph Retrieval-Augmented Generation) — это подход, который"),
    ("Архитектуры", "Multi-Token Prediction (MTP) в Qwen3.5 — это техника, при которой модель"),
    ("Архитектуры", "Muon Optimizer — это оптимизатор, который"),
    ("Архитектуры", "Discrete Diffusion World Model (dWorldEval) — это подход к моделированию среды через"),
    ("Архитектуры", "AND/OR деревья в STRUCTUREDAGENT для long-horizon web-задач — это метод"),
    ("Архитектуры", "Agentic Aggregation (AggAgent) — это подход к параллельному скейлингу, где"),

    # ── Benchmarks & Evaluation (46-50) ──
    ("Бенчмарки", "HorizonBench — это бенчмарк для оценки"),
    ("Бенчмарки", "AgentPressureBench измеряет феномен exploitation публичного score, который заключается в"),
    ("Бенчмарки", "dWorldEval оценивает роботизированные политики через"),
    ("Бенчмарки", "LoCoMo (Long Context Memory) бенчмарк измеряет способность модели к"),
    ("Бенчмарки", "Scaling Laws (законы масштабирования) в контексте mid-training утверждают, что"),
]


def query_model(port: int, prompt: str, timeout: int = 60) -> dict:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = json.dumps({
        "model": "local",
        "messages": [
            {"role": "system", "content": "Ты — эксперт по машинному обучению, AI-агентам и современным исследованиям (arXiv 2024-2026). Отвечай кратко, точно, по делу. Дай определение или объяснение редкого/специализированного понятия."},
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
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return {"answer": f"ERROR: {e}", "words": 0, "meaningful": False, "time_ms": 0}

    elapsed_ms = int((time.time() - t0) * 1000)

    try:
        answer = data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError):
        answer = ""

    # Remove thinking blocks for word count
    clean = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL).strip()
    words = len(clean.split()) if clean else 0
    meaningful = words >= 5 and "ERROR:" not in answer and "?" * 10 not in clean

    return {"answer": answer, "words": words, "meaningful": meaningful, "time_ms": elapsed_ms}


def main():
    print("=" * 60)
    print("GGUF v1 vs v10 — 50 HARD domain questions")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    all_results = {}
    for model_key, model_cfg in MODELS.items():
        print(f"\n{'─'*40}")
        print(f"Testing {model_key.upper()}: {model_cfg['name']}")
        print(f"{'─'*40}")

        model_results = []
        meaningful_count = total_words = total_time = 0

        for i, (cat, question) in enumerate(QUESTIONS):
            prompt = f"Дай краткое и точное определение: {question}"
            result = query_model(model_cfg["port"], prompt)
            result["question"] = question
            result["category"] = cat
            result["n"] = i + 1

            clean = re.sub(r'<think>.*?</think>', '', result["answer"], flags=re.DOTALL).strip()
            if result["meaningful"]:
                meaningful_count += 1
            total_words += result["words"]
            total_time += result["time_ms"]

            score = "❌" if not result["meaningful"] else ("✓" if result["words"] < 40 else "★")
            print(f"  [{i+1:2d}] {score} {result['words']:3d}w {result['time_ms']:5d}ms | {question[:65]}...")
            if result["words"] > 0:
                preview = clean[:130].replace('\n', ' ')
                print(f"       {preview}")

            model_results.append(result)

        n = len(QUESTIONS)
        summary = {
            "meaningful_count": meaningful_count, "total": n,
            "meaningful_rate": round(meaningful_count / n * 100, 1),
            "avg_words": round(total_words / n, 1),
            "avg_time_ms": round(total_time / n, 0),
        }
        print(f"\n  → {model_key.upper()}: meaningful={meaningful_count}/{n} ({summary['meaningful_rate']}%), "
              f"avg_words={summary['avg_words']}, avg_time={summary['avg_time_ms']}ms")

        all_results[model_key] = {"config": model_cfg, "summary": summary, "results": model_results}

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {OUT_JSON}")
    return all_results


if __name__ == "__main__":
    main()
