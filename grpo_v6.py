#!/usr/bin/env python3
"""GRPO v6 — Rubrics-based reward from agent-eval-rubrics skill.
Multi-criteria: type_accuracy + conciseness + format_correctness.
CoRPO advantage: A = r - 0.5. K=4, 800 steps.
"""
import os, json, torch, torch.nn.functional as F, sys, re
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import HfApi, login

_token_file = '/tmp/auth_data'
if os.path.exists(_token_file):
    with open(_token_file) as f: login(token=f.read().strip())

SFT_MODEL = 'Rob1234567/qwen3.5-4b-ariadna-sft-v1'
OUT_MODEL = 'Rob1234567/qwen3.5-4b-ariadna-grpo-v1'
TRAIN_DATA = '/workspace/classify_sample.jsonl'
OUT_DIR = '/workspace/grpo_final_v6'

K, LR, BETA, STEPS, CLIP_EPS = 4, 1e-6, 0.01, 800, 0.2

# Reward weights (rubrics)
W_TYPE = 0.5    # G1: correct type (groundedness)
W_CONCISE = 0.3  # E3: conciseness (efficiency)
W_FORMAT = 0.2   # format: just the type name, no definitions

print(f'GRPO v6 (Rubrics): K={K}, beta={BETA}, lr={LR}, steps={STEPS}', flush=True)
print(f'  Reward = {W_TYPE}*type_acc + {W_CONCISE}*concise + {W_FORMAT}*format', flush=True)

print('Loading SFT model...', flush=True)
model = AutoModelForCausalLM.from_pretrained(SFT_MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map='auto')
model.train()
tok = AutoTokenizer.from_pretrained(SFT_MODEL, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token

print('Loading ref model...', flush=True)
ref_model = AutoModelForCausalLM.from_pretrained(SFT_MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map='auto')
ref_model.eval()
for p in ref_model.parameters(): p.requires_grad = False

prompts, gold_types = [], []
with open(TRAIN_DATA) as f:
    for line in f:
        obj = json.loads(line)
        prompts.append(obj['prompt'])
        gold_types.append(obj.get('meta', {}).get('type', 'unknown'))

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
steps = min(STEPS, len(prompts))

# Valid types for format check
VALID_TYPES = {
    'algorithmic_primitive', 'architectural_component', 'behavioral_pattern',
    'boundary_condition', 'data_structure', 'diagnostic_metric',
    'empirical_finding', 'experiment_configuration', 'hypothesis',
    'interpretive_framework', 'procedural_step', 'benchmark', 'task',
    'theoretical_result'
}

def rubrics_reward(completion: str, gold_type: str) -> float:
    """Multi-criteria rubrics-based reward."""
    c = completion.strip()
    c_lower = c.lower()

    # Criterion 1: Type accuracy (G1 — groundedness)
    type_acc = 1.0 if gold_type in c_lower else 0.0

    # Criterion 2: Conciseness (E3 — efficiency)
    # Reward short, focused answers over verbose explanations
    words = len(c.split())
    if words <= 3:
        conciseness = 1.0
    elif words <= 10:
        conciseness = 0.5
    elif words <= 30:
        conciseness = 0.2
    else:
        conciseness = 0.0

    # Criterion 3: Format correctness
    # Model should output just the type, not a definition/explanation
    # Check if ANY valid type appears as a word
    any_type_in_answer = any(t in c_lower for t in VALID_TYPES)
    # Check if it's NOT a verbose definition (no "definition", "это", "is a")
    is_verbose = any(kw in c_lower for kw in ['определение', 'это', 'is a', 'is an', 'refers to', 'means'])
    format_score = 1.0 if (any_type_in_answer and not is_verbose) else (0.5 if any_type_in_answer else 0.0)

    return W_TYPE * type_acc + W_CONCISE * conciseness + W_FORMAT * format_score

print(f'Training {steps} prompts', flush=True)
acr_hist, rew_hist, trained = [], [], 0

for step in range(steps):
    prompt, gold = prompts[step], gold_types[step].lower()
    inputs = tok(prompt, return_tensors='pt', truncation=True, max_length=512).to(model.device)

    completions = []
    with torch.no_grad():
        for _ in range(K):
            out = model.generate(**inputs, max_new_tokens=128, temperature=0.9,
                                do_sample=True, pad_token_id=tok.pad_token_id)
            text = tok.decode(out[0], skip_special_tokens=True)
            c = text[len(prompt):] if text.startswith(prompt) else text
            completions.append(c)

    # Rubrics-based reward
    rewards = [rubrics_reward(c, gold) for c in completions]
    rewards_t = torch.tensor(rewards, device=model.device, dtype=torch.float32)
    std = rewards_t.std().item()
    acr_hist.append(1.0 if std < 1e-4 else 0.0)
    rew_hist.append(rewards_t.mean().item())

    if std < 1e-4:
        continue
    trained += 1

    # CoRPO: static baseline A = r - 0.5
    adv = rewards_t - 0.5

    total_loss = 0
    for i in range(K):
        full_text = prompt + completions[i]
        ids = tok(full_text, return_tensors='pt', truncation=True, max_length=1024).input_ids.to(model.device)
        with torch.no_grad():
            ref_out = ref_model(ids).logits
            ref_lp = F.log_softmax(ref_out, -1)[0, :-1].gather(1, ids[0, 1:].unsqueeze(-1)).squeeze(-1)
        pol_out = model(ids).logits
        pol_lp = F.log_softmax(pol_out, -1)[0, :-1].gather(1, ids[0, 1:].unsqueeze(-1)).squeeze(-1)
        ratio = torch.exp(pol_lp - ref_lp.detach())
        clipped = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS)
        kl = (pol_lp - ref_lp).pow(2).mean()
        loss = -torch.min(ratio * adv[i], clipped * adv[i]).mean() + BETA * kl
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    if step % 10 == 0:
        n = min(10, len(rew_hist))
        print(f'[{step:3d}/{steps}] loss={total_loss/K:.4f} reward={sum(rew_hist[-n:])/n:.3f} ACR={sum(acr_hist[-10:])/min(10,len(acr_hist)):.2f} trained={trained}', flush=True)

    if (step + 1) % 200 == 0:
        ckpt = f'{OUT_DIR}_step{step+1}'
        os.makedirs(ckpt, exist_ok=True)
        model.save_pretrained(ckpt)
        tok.save_pretrained(ckpt)
        print(f'  Checkpoint: {ckpt}', flush=True)

print(f'Final: reward={sum(rew_hist[-50:])/len(rew_hist[-50:]):.3f} trained={trained}/{steps}', flush=True)
os.makedirs(OUT_DIR, exist_ok=True)
model.save_pretrained(OUT_DIR)
tok.save_pretrained(OUT_DIR)
api = HfApi()
api.upload_folder(repo_id=OUT_MODEL, folder_path=OUT_DIR, commit_message='GRPO v6: rubrics-based reward (type+concise+format)')
print('DONE', flush=True)
