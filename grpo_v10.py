#!/usr/bin/env python3
"""GRPO v10 — KAT 3-level reward + GRM judge (model-based).
Level 1 CORE (35%): title match + specific terms (rule-based anchor)
Level 2 CONSTRAINTS (20%): conciseness, structure, no garbled output
Level 3 GRM (45%): model-based — log-prob of reference definition tokens
This is the key KAT insight: model-based rubric, not brittle keyword matching.
K=8, temp=1.3, entropy bonus, group-relative advantage.
"""
import os, json, torch, torch.nn.functional as F, sys, re, time
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import HfApi, login

_token_file = '/tmp/auth_data'
_token = None
if os.path.exists(_token_file):
    with open(_token_file) as f: _token = f.read().strip()
    login(token=_token)

SFT_MODEL = 'Rob1234567/qwen3.5-4b-ariadna-sft-v1'
OUT_MODEL = 'Rob1234567/qwen3.5-4b-ariadna-grpo-v1'
TRAIN_DATA = '/workspace/classify_sample.jsonl'
OUT_DIR = '/workspace/grpo_final_v10'

K, LR, BETA, STEPS, CLIP_EPS, TEMP = 8, 5e-7, 0.01, 800, 0.2, 1.3
ENTROPY_BONUS = 0.001

# 3-level weights (KAT-inspired)
W_CORE = 0.35   # Level 1: Rule-based core task (anchor)
W_CONS = 0.20   # Level 2: Behavior constraints
W_GRM  = 0.45   # Level 3: GRM — model-based reward (highest weight)

LOG_FILE = '/workspace/grpo_v10.log'
_log_f = open(LOG_FILE, 'w', buffering=1)

def log_print(*args, **kwargs):
    msg = ' '.join(str(a) for a in args)
    kwargs.setdefault('flush', True)
    print(msg, **kwargs)
    _log_f.write(msg + '\n')
    _log_f.flush()

log_print(f'GRPO v10 (KAT + GRM): K={K}, lr={LR}, temp={TEMP}')
log_print(f'  L1 CORE(rules)={W_CORE} | L2 CONSTRAINTS={W_CONS} | L3 GRM(model)={W_GRM}')

STOP_WORDS = {
    'и', 'в', 'не', 'на', 'что', 'с', 'как', 'а', 'то', 'все', 'она', 'так', 'но', 'да', 'это',
    'для', 'из', 'по', 'от', 'о', 'же', 'за', 'вы', 'до', 'у', 'к', 'при', 'мы', 'он',
    'его', 'ее', 'их', 'был', 'была', 'были', 'быть', 'есть', 'там', 'тут', 'или',
    'the', 'a', 'an', 'is', 'are', 'of', 'in', 'to', 'and', 'or', 'for', 'with',
    'on', 'at', 'by', 'from', 'that', 'this', 'it', 'as', 'be', 'its', 'not', 'can',
}

def grm_reward(ref_model, tok, concept_title: str, candidate_answer: str,
               ref_definition: str, device) -> float:
    """GRM: model-based reward using log-probability of reference definition.
    Higher log-prob → model considers the reference definition more likely
    given its own knowledge → better understanding of the concept.
    This is the KAT model-based rubric approach, adapted for single-turn.
    """
    # Build a prompt that connects the answer to the reference
    # "Given this explanation: [candidate], the full definition is: [reference]"
    prompt = (f'Концепт «{concept_title}» означает: {candidate_answer}\n\n'
              f'Полное определение: {ref_definition[:300]}')

    ids = tok(prompt, return_tensors='pt', truncation=True,
              max_length=768).input_ids.to(device)

    with torch.no_grad():
        out = ref_model(ids).logits
        log_probs = F.log_softmax(out, -1)
        # Get log-prob of each token (shifted)
        target_ids = ids[0, 1:]
        token_lp = log_probs[0, :-1].gather(1, target_ids.unsqueeze(-1)).squeeze(-1)
        # Mean log-prob (normalized by length)
        mean_lp = token_lp.mean().item()
        # Convert to [0, 1] range: typical mean_lp ranges from -15 (bad) to -2 (perfect)
        # Sigmoid-like normalization
        grm_score = min(1.0, max(0.0, (mean_lp + 10) / 8))
    return grm_score

def rubrics_reward(answer: str, title: str, ref_keywords: set,
                   ref_model, tok, ref_definition: str, title_clean: str, device) -> tuple:
    """KAT 3-level reward."""
    c = answer.strip()
    c_lower = c.lower()
    words = len(c.split())

    # === LEVEL 1: CORE TASK (35%) — Rule-based anchor ===
    title_lower = title.lower()
    title_in = title_lower in c_lower
    specific_terms = {k for k in ref_keywords if 5 <= len(k) <= 10}
    answer_kw = {w for w in re.findall(r'[a-zA-Zа-яёА-ЯЁ0-9_]+', c_lower)
                 if len(w) >= 4 and w not in STOP_WORDS}
    matched = len(specific_terms & answer_kw)

    if title_in and matched >= 2:
        core = 1.0
    elif title_in and matched >= 1:
        core = 0.5
    elif matched >= 1:
        core = 0.3
    else:
        core = 0.0

    # === LEVEL 2: CONSTRAINTS (20%) ===
    if words == 0:
        conc = 0.0
    elif words <= 30:
        conc = 1.0
    elif words <= 60:
        conc = 0.8
    elif words <= 100:
        conc = 0.5
    else:
        conc = 0.2

    garbled = sum(1 for ch in c if ord(ch) < 32 and ch not in '\n\r\t')
    if garbled / max(1, len(c)) > 0.1:
        conc *= 0.3

    give_up = ['я не знаю', 'не могу', 'sorry', 'неизвестно']
    struct = 0.0 if any(p in c_lower for p in give_up) else (0.2 if words < 5 else 1.0)
    cons = (conc + struct) / 2

    # === LEVEL 3: GRM (45%) — Model-based reward ===
    grm = grm_reward(ref_model, tok, title_clean, c, ref_definition, device)

    reward = W_CORE * core + W_CONS * cons + W_GRM * grm
    return reward, core, cons, grm, matched

# Parse data
log_print('Loading data...')
data = []
for line in open(TRAIN_DATA):
    obj = json.loads(line)
    gold = obj['gold_card']
    title = ''; definition = ''; in_fm = False; in_def = False; def_lines = []
    for gl in gold.split('\n'):
        if gl.strip() == '---':
            in_fm = not in_fm; continue
        if in_fm and gl.startswith('title:'):
            title = gl.split('title:')[1].strip()
        elif gl.startswith('## Определение'):
            in_def = True; continue
        elif in_def and gl.strip():
            def_lines.append(gl.strip())
    definition = ' '.join(def_lines)
    if title and definition:
        ref_kw = {w for w in re.findall(r'[a-zA-Zа-яёА-ЯЁ0-9_]+', definition.lower())
                  if len(w) >= 4 and w not in STOP_WORDS}
        data.append({'title': title, 'ref_keywords': ref_kw, 'definition': definition})

log_print(f'Loaded {len(data)} samples')

log_print('Loading SFT model...')
model = AutoModelForCausalLM.from_pretrained(SFT_MODEL, torch_dtype=torch.bfloat16,
                                              trust_remote_code=True, device_map='auto',
                                              token=_token)
model.train()
tok = AutoTokenizer.from_pretrained(SFT_MODEL, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token

log_print('Loading ref model...')
ref_model = AutoModelForCausalLM.from_pretrained(SFT_MODEL, torch_dtype=torch.bfloat16,
                                                  trust_remote_code=True, device_map='auto',
                                                  token=_token)
ref_model.eval()
for p in ref_model.parameters(): p.requires_grad = False

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
steps = min(STEPS, len(data))
log_print(f'Training {steps} prompts (with GRM model-based reward)')

acr_hist, rew_hist, grm_hist, trained = [], [], [], 0

for step in range(steps):
    item = data[step]
    title, ref_keywords, ref_def = item['title'], item['ref_keywords'], item['definition']

    prompt = f'{title} — это'
    inputs = tok(prompt, return_tensors='pt', truncation=True, max_length=128).to(model.device)

    t0 = time.time()
    completions = []
    with torch.no_grad():
        for _ in range(K):
            out = model.generate(**inputs, max_new_tokens=100, temperature=TEMP,
                                do_sample=True, pad_token_id=tok.pad_token_id)
            text = tok.decode(out[0], skip_special_tokens=True)
            c = text[len(prompt):] if text.startswith(prompt) else text
            completions.append(c)
    t_gen = time.time() - t0

    # Compute GRM rewards (model-based — uses ref_model)
    t_grm = time.time()
    results = [rubrics_reward(c, title, ref_keywords, ref_model, tok,
                              ref_def, title, model.device) for c in completions]
    t_grm = time.time() - t_grm
    rewards = [r[0] for r in results]
    grm_scores = [r[3] for r in results]

    rewards_t = torch.tensor(rewards, device=model.device, dtype=torch.float32)
    group_mean = rewards_t.mean()
    group_std = rewards_t.std()
    std = group_std.item()
    acr_hist.append(1.0 if std < 1e-4 else 0.0)
    rew_hist.append(group_mean.item())
    grm_hist.append(sum(grm_scores) / len(grm_scores))

    best_r = rewards_t.max().item()
    if best_r <= 0.0 or std < 1e-4:
        if step % 50 == 0:
            log_print(f'[{step:3d}/{steps}] SKIP best={best_r:.3f} std={std:.4f}')
        continue
    trained += 1

    adv = (rewards_t - group_mean) / (group_std + 1e-8)

    t_train = time.time()
    total_loss, total_entropy, total_kl = 0.0, 0.0, 0.0
    for i in range(K):
        full_text = prompt + completions[i]
        ids = tok(full_text, return_tensors='pt', truncation=True, max_length=512).input_ids.to(model.device)
        with torch.no_grad():
            ref_out = ref_model(ids).logits
            ref_lp = F.log_softmax(ref_out, -1)[0, :-1].gather(1, ids[0, 1:].unsqueeze(-1)).squeeze(-1)
        pol_out = model(ids).logits
        pol_lp = F.log_softmax(pol_out, -1)[0, :-1].gather(1, ids[0, 1:].unsqueeze(-1)).squeeze(-1)
        ratio = torch.exp(pol_lp - ref_lp.detach())
        clipped = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS)
        kl = (pol_lp - ref_lp).pow(2).mean()
        pol_probs = F.softmax(pol_out, -1)
        entropy = -(pol_probs * F.log_softmax(pol_out, -1)).sum(-1).mean()
        loss = -torch.min(ratio * adv[i], clipped * adv[i]).mean() + BETA * kl - ENTROPY_BONUS * entropy
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        total_entropy += entropy.item()
        total_kl += kl.item()
    t_train = time.time() - t_train

    if step % 10 == 0:
        n = min(10, len(rew_hist))
        grm_avg = sum(grm_hist[-10:]) / min(10, len(grm_hist))
        rew_avg = sum(rew_hist[-n:]) / n
        log_print(f'[{step:3d}/{steps}] loss={total_loss/K:.4f} reward={rew_avg:.3f} '
              f'best={best_r:.3f} GRM={grm_avg:.3f} '
              f'entropy={total_entropy/K:.3f} kl={total_kl/K:.4f} std={std:.4f} '
              f'ACR={sum(acr_hist[-10:])/min(10,len(acr_hist)):.2f} '
              f'gen={t_gen:.1f}s grm_time={t_grm:.1f}s train={t_train:.1f}s trained={trained}')

    if (step + 1) % 200 == 0:
        ckpt = f'{OUT_DIR}_step{step+1}'
        os.makedirs(ckpt, exist_ok=True)
        model.save_pretrained(ckpt); tok.save_pretrained(ckpt)
        log_print(f'  Checkpoint: {ckpt}')

log_print(f'Final: reward={sum(rew_hist[-50:])/len(rew_hist[-50:]):.3f} '
      f'GRM={sum(grm_hist[-50:])/len(grm_hist[-50:]):.3f} trained={trained}/{steps}')
os.makedirs(OUT_DIR, exist_ok=True)
model.save_pretrained(OUT_DIR); tok.save_pretrained(OUT_DIR)
api = HfApi()
api.upload_folder(repo_id=OUT_MODEL, folder_path=OUT_DIR,
                  commit_message='GRPO v10: KAT 3-level reward + GRM model-based judge, high-temp exploration')
log_print('Model uploaded to HF')
log_print('Starting GGUF conversion...')
os.system('bash /workspace/convert_gguf.sh /workspace/grpo_final_v10 v10')
log_print('ALL DONE')
