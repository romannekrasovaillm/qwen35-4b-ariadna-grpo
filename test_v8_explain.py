#!/usr/bin/env python3
"""Test GRPO v8 vs SFT on concept explanation task."""
import json, torch, sys
from transformers import AutoModelForCausalLM, AutoTokenizer

print('Loading SFT baseline...', flush=True)
sft = AutoModelForCausalLM.from_pretrained(
    'Rob1234567/qwen3.5-4b-ariadna-sft-v1',
    torch_dtype=torch.bfloat16, trust_remote_code=True, device_map='auto')
sft.eval()
tok = AutoTokenizer.from_pretrained('Rob1234567/qwen3.5-4b-ariadna-sft-v1', trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token

print('Loading GRPO v8...', flush=True)
grpo = AutoModelForCausalLM.from_pretrained(
    '/workspace/grpo_final_v8',
    torch_dtype=torch.bfloat16, trust_remote_code=True, device_map='auto')
grpo.eval()

# Test cases: concept titles with expected key terms
tests = [
    ("Attention Mechanism", ["взвешенное", "суммирование", "контекст", "запрос", "ключ", "значение"]),
    ("Gradient Descent", ["градиент", "оптимизация", "функция", "потерь", "шаг", "обучение"]),
    ("LoRA", ["низкоранговая", "адаптация", "матрица", "декомпозиция", "файнтюнинг", "параметр"]),
    ("Transformer", ["архитектура", "внимание", "энкодер", "декодер", "позиционное", "кодирование"]),
    ("Overfitting", ["переобучение", "тренировочные", "обобщение", "тестовые", "шум", "регуляризация"]),
    ("Dropout", ["регуляризация", "нейроны", "выключение", "случайный", "переобучение", "обобщение"]),
    ("Batch Normalization", ["нормализация", "батч", "слой", "стабилизация", "распределение", "ускорение"]),
    ("Reinforcement Learning", ["агент", "среда", "награда", "действие", "состояние", "политика"]),
    ("GAN", ["генеративная", "состязательная", "генератор", "дискриминатор", "подделка", "реалистичный"]),
    ("BERT", ["двунаправленный", "энкодер", "трансформер", "предобучение", "маскированный", "язык"]),
    ("Knowledge Distillation", ["дистилляция", "знания", "учитель", "ученик", "soft", "температура"]),
    ("Chain-of-Thought", ["цепочка", "рассуждение", "промежуточный", "шаг", "промпт", "логический"]),
    ("RLHF", ["обучение", "подкрепление", "человек", "обратная", "связь", "вознаграждение"]),
    ("Mixture of Experts", ["смесь", "эксперт", "conditional", "sparse", "routing", "активация"]),
    ("KV Cache", ["кэш", "ключ", "значение", "инференс", "декодирование", "внимание"]),
    ("Adam Optimizer", ["адаптивный", "момент", "градиент", "оптимизация", "скорость", "обучение"]),
    ("Cross-Entropy Loss", ["кросс", "энтропия", "функция", "потерь", "вероятность", "классификация"]),
    ("Residual Connection", ["остаточный", "связь", "пропуск", "градиент", "исчезающий", "слой"]),
    ("Positional Encoding", ["позиционный", "кодирование", "порядок", "синус", "косинус", "токен"]),
    ("Transfer Learning", ["перенос", "обучение", "предобученный", "fine-tuning", "дообучение", "знания"]),
]

print(f'\nTesting {len(tests)} concepts...\n', flush=True)

sft_scores, grpo_scores = [], []
details = []

for concept, keywords in tests:
    prompt = f'Объясни концепт «{concept}» в области машинного обучения. Напиши краткое определение:'

    # SFT
    inputs = tok(prompt, return_tensors='pt').to(sft.device)
    with torch.no_grad():
        sft_out = sft.generate(**inputs, max_new_tokens=150, temperature=0.0, pad_token_id=tok.pad_token_id)
    sft_pred = tok.decode(sft_out[0], skip_special_tokens=True)[len(prompt):].strip()

    # GRPO v8
    inputs = inputs.to(grpo.device)
    with torch.no_grad():
        grpo_out = grpo.generate(**inputs, max_new_tokens=150, temperature=0.0, pad_token_id=tok.pad_token_id)
    grpo_pred = tok.decode(grpo_out[0], skip_special_tokens=True)[len(prompt):].strip()

    # Score: fraction of expected keywords present
    sft_kw = sum(1 for kw in keywords if kw.lower() in sft_pred.lower())
    grpo_kw = sum(1 for kw in keywords if kw.lower() in grpo_pred.lower())
    sft_score = sft_kw / len(keywords)
    grpo_score = grpo_kw / len(keywords)

    sft_scores.append(sft_score)
    grpo_scores.append(grpo_score)

    print(f'  {concept}:', flush=True)
    print(f'    SFT  [{sft_kw}/{len(keywords)}]: {sft_pred[:100]}...', flush=True)
    print(f'    GRPO [{grpo_kw}/{len(keywords)}]: {grpo_pred[:100]}...', flush=True)

    details.append({
        'concept': concept,
        'keywords': keywords,
        'sft_pred': sft_pred,
        'grpo_pred': grpo_pred,
        'sft_keywords': sft_kw,
        'grpo_keywords': grpo_kw,
        'sft_score': sft_score,
        'grpo_score': grpo_score,
    })

n = len(tests)
sft_avg = sum(sft_scores)/n
grpo_avg = sum(grpo_scores)/n

print(f'\n=== RESULTS ===', flush=True)
print(f'SFT:  {sft_avg:.1%} keyword overlap ({sum(s > 0.5 for s in sft_scores)}/{n} >50%)', flush=True)
print(f'GRPO: {grpo_avg:.1%} keyword overlap ({sum(s > 0.5 for s in grpo_scores)}/{n} >50%)', flush=True)

with open('/workspace/test_v8_results.json', 'w') as f:
    json.dump({
        'sft_avg_score': sft_avg,
        'grpo_avg_score': grpo_avg,
        'sft_high': sum(s > 0.5 for s in sft_scores),
        'grpo_high': sum(s > 0.5 for s in grpo_scores),
        'n': n,
        'details': details,
    }, f, indent=2, ensure_ascii=False)

print('Results saved to /workspace/test_v8_results.json', flush=True)
