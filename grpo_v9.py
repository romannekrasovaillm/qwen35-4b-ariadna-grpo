#!/usr/bin/env python3
"""GRPO v9 — 3 fixes from grpo-failure-analysis.
Fix 1 (GATE 1): LR=5e-7 (p_success~0.6 → near-optimal, small steps)
Fix 2 (GATE 4): entropy bonus + monitoring (prevents silent collapse)
Fix 3 (GATE 3): curriculum filter — skip steps where best reward=0
"""
import os, json, torch, torch.nn.functional as F, sys, re, time
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import HfApi, login

_token_file = '/tmp/auth_data'
if os.path.exists(_token_file):
    with open(_token_file) as f: login(token=f.read().strip())

SFT_MODEL = 'Rob1234567/qwen3.5-4b-ariadna-sft-v1'
OUT_MODEL = 'Rob1234567/qwen3.5-4b-ariadna-grpo-v1'
TRAIN_DATA = '/workspace/classify_sample.jsonl'
OUT_DIR = '/workspace/grpo_final_v9'

K, LR, BETA, STEPS, CLIP_EPS, TEMP = 8, 5e-7, 0.01, 800, 0.2, 1.1
ENTROPY_BONUS = 0.001  # GATE 4: small entropy bonus prevents collapse

# Hybrid weights: keyword base smooths the surface, bonuses add variance
W_KW = 0.5     # keyword overlap — proven smooth reward surface (v8's approach)
W_TECH = 0.2   # technical density — % of long words (structural bonus)
W_CONC = 0.15  # conciseness — optimal length
W_STRUCT = 0.15 # definition structure

# Logger: direct file writes (no buffering issues) + stdout
LOG_FILE = '/workspace/grpo_v9.log'
_log_f = open(LOG_FILE, 'w', buffering=1)

def log_print(*args, **kwargs):
    """Print to both stdout and log file."""
    msg = ' '.join(str(a) for a in args)
    kwargs.setdefault('flush', True)
    print(msg, **kwargs)
    _log_f.write(msg + '\n')
    _log_f.flush()

log_print(f'GRPO v9 (3-fix): K={K}, beta={BETA}, lr={LR}, temp={TEMP}, entropy_bonus={ENTROPY_BONUS}')
log_print(f'  Fix 1: LR=5e-7 | Fix 2: entropy bonus | Fix 3: curriculum filter')
log_print(f'  Reward = {W_KW}*keywords + {W_TECH}*technical + {W_CONC}*concise + {W_STRUCT}*structure')
log_print(f'Writing log to {LOG_FILE}')

STOP_WORDS = {
    'и', 'в', 'не', 'на', 'что', 'с', 'как', 'а', 'то', 'все', 'она', 'так', 'но', 'да', 'это',
    'для', 'из', 'по', 'от', 'о', 'же', 'за', 'вы', 'до', 'у', 'к', 'при', 'мы', 'он',
    'его', 'ее', 'их', 'был', 'была', 'были', 'быть', 'есть', 'там', 'тут', 'или',
    'этом', 'этот', 'эта', 'эти', 'того', 'более', 'может', 'также', 'который',
    'которые', 'которая', 'которое', 'чем', 'менее', 'под', 'the', 'a', 'an', 'is',
    'are', 'of', 'in', 'to', 'and', 'or', 'for', 'with', 'on', 'at', 'by', 'from',
    'that', 'this', 'it', 'as', 'be', 'its', 'not', 'can', 'has', 'have', 'been',
    'was', 'were', 'which', 'such', 'each', 'they', 'their', 'these', 'those',
    'between', 'both', 'all', 'some', 'any', 'no', 'without', 'using', 'used',
    'into', 'only', 'also', 'other', 'then', 'than', 'when', 'where', 'over',
}

def rubrics_reward(answer: str, ref_keywords: set) -> tuple:
    """Hybrid rubrics: keyword base (smooth) + structural bonuses (variance)."""
    c = answer.strip()
    c_lower = c.lower()
    words = len(c.split())
    answer_words = set(re.findall(r'[a-zA-Zа-яёА-ЯЁ0-9_]+', c_lower))
    answer_kw = {w for w in answer_words if len(w) >= 4 and w not in STOP_WORDS}

    # 1. Keyword overlap — capped at 40 keywords (achievable, smooth)
    matched = len(ref_keywords & answer_kw)
    kw_score = min(1.0, matched / 20)  # 20 keywords → 1.0 (vs 150*0.3=45 in v8)

    # 2. Technical density — long words ratio
    if words > 0:
        long_words = sum(1 for w in c.split() if len(w) >= 7)
        tech_density = long_words / words
        tech_score = min(1.0, tech_density / 0.15)  # 15% long words → 1.0
    else:
        tech_score = 0.0

    # 3. Conciseness
    if words == 0:
        conc_score = 0.0
    elif words <= 30:
        conc_score = 1.0
    elif words <= 60:
        conc_score = 0.8
    elif words <= 100:
        conc_score = 0.5
    elif words <= 150:
        conc_score = 0.3
    else:
        conc_score = 0.0

    # 4. Structure — definition-like, no give-up
    struct_score = 1.0
    give_up = ['я не знаю', 'не могу', 'sorry', 'неизвестно', 'затрудняюсь']
    if any(p in c_lower for p in give_up):
        struct_score = 0.0
    elif words < 5:
        struct_score = 0.1
    elif c_lower.startswith('объясни'):
        struct_score = 0.3

    reward = W_KW * kw_score + W_TECH * tech_score + W_CONC * conc_score + W_STRUCT * struct_score
    return reward, kw_score, tech_score, conc_score, struct_score

# Parse data
print('Loading data...', flush=True)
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
        data.append({'title': title, 'ref_keywords': ref_kw})

log_print(f'Loaded {len(data)} samples', flush=True)

print('Loading SFT model...', flush=True)
model = AutoModelForCausalLM.from_pretrained(SFT_MODEL, torch_dtype=torch.bfloat16,
                                              trust_remote_code=True, device_map='auto')
model.train()
tok = AutoTokenizer.from_pretrained(SFT_MODEL, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token

print('Loading ref model...', flush=True)
ref_model = AutoModelForCausalLM.from_pretrained(SFT_MODEL, torch_dtype=torch.bfloat16,
                                                  trust_remote_code=True, device_map='auto')
ref_model.eval()
for p in ref_model.parameters(): p.requires_grad = False

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
steps = min(STEPS, len(data))
log_print(f'Training {steps} prompts', flush=True)

acr_hist, rew_hist, kw_hist, trained = [], [], [], 0

for step in range(steps):
    item = data[step]
    title, ref_keywords = item['title'], item['ref_keywords']

    prompt = f'Дай краткое и точное определение: {title} — это'
    inputs = tok(prompt, return_tensors='pt', truncation=True, max_length=256).to(model.device)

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

    # Hybrid rubrics
    results = [rubrics_reward(c, ref_keywords) for c in completions]
    rewards = [r[0] for r in results]
    kw_scores = [r[1] for r in results]

    rewards_t = torch.tensor(rewards, device=model.device, dtype=torch.float32)
    group_mean = rewards_t.mean()
    group_std = rewards_t.std()
    std = group_std.item()
    acr_hist.append(1.0 if std < 1e-4 else 0.0)
    rew_hist.append(group_mean.item())
    kw_hist.append(sum(kw_scores) / len(kw_scores))

    # GATE 3: Curriculum filter — skip if no completion scores > 0
    best_r = rewards_t.max().item()
    if best_r <= 0.0:
        if step % 50 == 0:
            log_print(f'[{step:3d}/{steps}] CURRICULUM SKIP (best=0) gen={t_gen:.1f}s', flush=True)
        continue

    if std < 1e-4:
        if step % 50 == 0:
            log_print(f'[{step:3d}/{steps}] SKIP (std=0) gen={t_gen:.1f}s', flush=True)
        continue
    trained += 1

    adv = (rewards_t - group_mean) / (group_std + 1e-8)

    t_train = time.time()
    total_loss, total_entropy, total_kl, total_clip = 0.0, 0.0, 0.0, 0.0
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

        # GATE 4: Entropy bonus — prevent silent entropy collapse
        pol_probs = F.softmax(pol_out, -1)
        entropy = -(pol_probs * F.log_softmax(pol_out, -1)).sum(-1).mean()

        loss = -torch.min(ratio * adv[i], clipped * adv[i]).mean() + BETA * kl - ENTROPY_BONUS * entropy
        optimizer.zero_grad()
        loss.backward()

        # GATE 0: Track gradient clipping ratio
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        total_norm_before = sum(
            p.grad.norm().item() ** 2 for p in model.parameters()
            if p.grad is not None
        ) ** 0.5
        clip_frac = 1.0 if total_norm_before > 1.0 else (total_norm_before / 1.0 if total_norm_before > 0 else 0.0)

        optimizer.step()
        total_loss += loss.item()
        total_entropy += entropy.item()
        total_kl += kl.item()
        total_clip += clip_frac

    t_train = time.time() - t_train

    if step % 10 == 0:
        n = min(10, len(rew_hist))
        kw_avg = sum(kw_hist[-10:]) / min(10, len(kw_hist)) if kw_hist else 0
        rew_avg = sum(rew_hist[-n:]) / n
        log_print(f'[{step:3d}/{steps}] loss={total_loss/K:.4f} reward={rew_avg:.3f} '
              f'best={best_r:.3f} kw={kw_avg:.3f} '
              f'entropy={total_entropy/K:.3f} kl={total_kl/K:.4f} clip={total_clip/K:.2f} '
              f'std={std:.4f} ACR={sum(acr_hist[-10:])/min(10,len(acr_hist)):.2f} '
              f'gen={t_gen:.1f}s train={t_train:.1f}s trained={trained}', flush=True)

    if (step + 1) % 200 == 0:
        ckpt = f'{OUT_DIR}_step{step+1}'
        os.makedirs(ckpt, exist_ok=True)
        model.save_pretrained(ckpt); tok.save_pretrained(ckpt)
        log_print(f'  Checkpoint: {ckpt}', flush=True)

log_print(f'Final: reward={sum(rew_hist[-50:])/len(rew_hist[-50:]):.3f} '
      f'kw={sum(kw_hist[-50:])/len(kw_hist[-50:]):.3f} trained={trained}/{steps}', flush=True)
os.makedirs(OUT_DIR, exist_ok=True)
model.save_pretrained(OUT_DIR); tok.save_pretrained(OUT_DIR)
api = HfApi()
api.upload_folder(repo_id=OUT_MODEL, folder_path=OUT_DIR,
                  commit_message='GRPO v9: hybrid rubrics (keyword+tech+concise+structure), K=8')
print('Model uploaded to HF', flush=True)
print('Starting GGUF conversion...', flush=True)
os.system('bash /workspace/convert_gguf.sh /workspace/grpo_final_v9 v9')
print('ALL DONE', flush=True)
