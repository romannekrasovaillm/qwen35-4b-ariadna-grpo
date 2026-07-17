#!/usr/bin/env python3
"""GRPO v8 — Concept explanation task with rubrics-based reward.
Task: "Объясни концепт «{title}»" → explain the concept.
Reward: keyword overlap with reference definition + conciseness + substance.
Group-relative advantage, K=4, beta=0.01.
"""
import os, json, torch, torch.nn.functional as F, sys, re, time
from collections import Counter
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import HfApi, login

# Logger: write to both stdout and file with immediate flush
LOG_FILE = '/workspace/grpo_v8.log'
_log_fd = open(LOG_FILE, 'w', buffering=1)  # line-buffered
_orig_stdout = sys.stdout

class Tee:
    def write(self, s):
        _orig_stdout.write(s)
        _log_fd.write(s)
    def flush(self):
        _orig_stdout.flush()
        _log_fd.flush()
    def fileno(self):
        return _orig_stdout.fileno()

sys.stdout = Tee()
sys.stderr = sys.stdout
print(f'Writing log to {LOG_FILE}', flush=True)

_token_file = '/tmp/auth_data'
if os.path.exists(_token_file):
    with open(_token_file) as f: login(token=f.read().strip())

SFT_MODEL = 'Rob1234567/qwen3.5-4b-ariadna-sft-v1'
OUT_MODEL = 'Rob1234567/qwen3.5-4b-ariadna-grpo-v1'
TRAIN_DATA = '/workspace/classify_sample.jsonl'
OUT_DIR = '/workspace/grpo_final_v8'

K, LR, BETA, STEPS, CLIP_EPS = 4, 1e-6, 0.01, 800, 0.2

# Reward weights
W_COVERAGE = 0.5   # keyword overlap with reference
W_CONCISE = 0.3     # optimal length
W_SUBSTANCE = 0.2   # no "не знаю", proper format

print(f'GRPO v8 (Explain + Rubrics): K={K}, beta={BETA}, lr={LR}, steps={STEPS} | Timing enabled', flush=True)
print(f'  Task: explain concept by title', flush=True)
print(f'  Reward = {W_COVERAGE}*coverage + {W_CONCISE}*concise + {W_SUBSTANCE}*substance', flush=True)

STOP_WORDS = {
    # Russian
    'и', 'в', 'не', 'на', 'что', 'с', 'как', 'а', 'то', 'все', 'она', 'так', 'но', 'да', 'это',
    'для', 'из', 'по', 'от', 'о', 'же', 'за', 'вы', 'до', 'у', 'к', 'при', 'мы', 'он',
    'его', 'ее', 'их', 'был', 'была', 'были', 'быть', 'есть', 'там', 'тут', 'или',
    'этом', 'этот', 'эта', 'эти', 'того', 'более', 'может', 'также', 'который',
    'которые', 'которая', 'которое', 'чем', 'менее', 'под', 'один', 'два', 'три',
    # English
    'the', 'a', 'an', 'is', 'are', 'of', 'in', 'to', 'and', 'or', 'for', 'with',
    'on', 'at', 'by', 'from', 'that', 'this', 'it', 'as', 'be', 'its', 'not',
    'can', 'has', 'have', 'been', 'was', 'were', 'which', 'such', 'each', 'they',
    'their', 'these', 'those', 'between', 'both', 'all', 'some', 'any', 'no',
}

def extract_keywords(text: str) -> set:
    """Extract significant keywords from reference definition."""
    # Lowercase and split
    tokens = re.findall(r'[a-zA-Zа-яёА-ЯЁ0-9_]+', text.lower())
    # Filter: >=4 chars and not stopword
    keywords = set()
    for t in tokens:
        if len(t) >= 4 and t not in STOP_WORDS:
            keywords.add(t)
    return keywords

def rubrics_reward(answer: str, ref_keywords: set, title: str) -> float:
    """Rubrics-based reward for concept explanation."""
    c = answer.strip()
    c_lower = c.lower()

    # Criterion 1: Coverage — how many reference keywords appear in answer
    answer_keywords = extract_keywords(c)
    if len(ref_keywords) > 0:
        overlap = len(ref_keywords & answer_keywords)
        coverage = min(1.0, overlap / max(1, len(ref_keywords) * 0.3))
        # Scale: if answer covers 30%+ of ref keywords → 1.0
    else:
        coverage = 0.0

    # Criterion 2: Conciseness
    words = len(c.split())
    if 15 <= words <= 60:
        conciseness = 1.0
    elif 8 <= words <= 100:
        conciseness = 0.7
    elif words <= 200:
        conciseness = 0.3
    else:
        conciseness = 0.0

    # Criterion 3: Substance — proper answer structure
    substance = 1.0
    # Penalties
    bad_patterns = ['я не знаю', 'не могу', 'не знаю', 'sorry', 'i cannot',
                    'неизвестно', 'нет информации', 'затрудняюсь']
    for bp in bad_patterns:
        if bp in c_lower:
            substance = 0.0
            break
    # Bonus: starts with title or definition-like pattern
    if substance > 0:
        title_lower = title.lower()
        if not (title_lower in c_lower[:len(title_lower)*2] or
                any(c_lower.startswith(w) for w in ['это ', 'метод ', 'механизм ',
                                                     'алгоритм ', 'подход ', 'техника ',
                                                     'процесс ', 'структура ', 'явление ',
                                                     'концепция ', 'понятие '])):
            substance *= 0.7  # mild penalty for not being definition-like
        # Heavy penalty for repeating the prompt
        if c_lower.startswith('объясни'):
            substance *= 0.5

    return W_COVERAGE * coverage + W_CONCISE * conciseness + W_SUBSTANCE * substance

# Parse data
print('Loading data...', flush=True)
data = []
with open(TRAIN_DATA) as f:
    for line in f:
        obj = json.loads(line)
        gold = obj['gold_card']
        # Extract title from YAML frontmatter
        title = ''
        definition = ''
        in_frontmatter = False
        in_definition = False
        def_lines = []
        for gl in gold.split('\n'):
            if gl.strip() == '---':
                if not in_frontmatter:
                    in_frontmatter = True
                    continue
                else:
                    in_frontmatter = False
                    continue
            if in_frontmatter:
                if gl.startswith('title:'):
                    title = gl.split('title:')[1].strip()
            elif gl.startswith('## Определение'):
                in_definition = True
                continue
            elif in_definition and gl.strip():
                def_lines.append(gl.strip())

        definition = ' '.join(def_lines)
        if title and definition:
            ref_keywords = extract_keywords(definition)
            data.append({'title': title, 'definition': definition, 'ref_keywords': ref_keywords})

print(f'Loaded {len(data)} samples', flush=True)

print('Loading SFT model...', flush=True)
model = AutoModelForCausalLM.from_pretrained(SFT_MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map='auto')
model.train()
tok = AutoTokenizer.from_pretrained(SFT_MODEL, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token

print('Loading ref model...', flush=True)
ref_model = AutoModelForCausalLM.from_pretrained(SFT_MODEL, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map='auto')
ref_model.eval()
for p in ref_model.parameters(): p.requires_grad = False

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
steps = min(STEPS, len(data))
print(f'Training {steps} prompts', flush=True)

acr_hist, rew_hist, trained = [], [], 0

for step in range(steps):
    item = data[step]
    title = item['title']
    ref_keywords = item['ref_keywords']

    # Build prompt: ask to explain the concept
    prompt = f'Объясни концепт «{title}» в области машинного обучения. Напиши краткое определение:'
    inputs = tok(prompt, return_tensors='pt', truncation=True, max_length=256).to(model.device)

    if step <= 5:
        print(f'[DEBUG] step={step} title={title[:40]}...', flush=True)
    t0 = time.time()
    completions = []
    with torch.no_grad():
        for _ in range(K):
            out = model.generate(**inputs, max_new_tokens=150, temperature=0.9,
                                do_sample=True, pad_token_id=tok.pad_token_id)
            text = tok.decode(out[0], skip_special_tokens=True)
            c = text[len(prompt):] if text.startswith(prompt) else text
            completions.append(c)
    t_gen = time.time() - t0

    # Rubrics-based reward
    rewards = [rubrics_reward(c, ref_keywords, title) for c in completions]
    rewards_t = torch.tensor(rewards, device=model.device, dtype=torch.float32)
    group_mean = rewards_t.mean()
    group_std = rewards_t.std()
    std = group_std.item()
    acr_hist.append(1.0 if std < 1e-4 else 0.0)
    rew_hist.append(group_mean.item())

    if std < 1e-4:
        if step % 50 == 0:
            print(f'[{step:3d}/{steps}] SKIP (std=0) gen={t_gen:.1f}s', flush=True)
        continue
    trained += 1

    # Group-relative advantage
    adv = (rewards_t - group_mean) / (group_std + 1e-8)

    t_train = time.time()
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
    t_train = time.time() - t_train

    if step % 5 == 0:
        n = min(10, len(rew_hist))
        print(f'[{step:3d}/{steps}] loss={total_loss/K:.4f} reward={sum(rew_hist[-n:])/n:.3f} std={std:.4f} ACR={sum(acr_hist[-10:])/min(10,len(acr_hist)):.2f} gen={t_gen:.1f}s train={t_train:.1f}s trained={trained}', flush=True)
    elif step < 5:
        print(f'[{step:3d}/{steps}] loss={total_loss/K:.4f} reward={group_mean:.3f} std={std:.4f} gen={t_gen:.1f}s train={t_train:.1f}s', flush=True)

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
api.upload_folder(repo_id=OUT_MODEL, folder_path=OUT_DIR, commit_message='GRPO v8: concept explanation task, keyword-overlap rubrics')
print('Model uploaded to HF', flush=True)

# Auto-convert to GGUF
print('Starting GGUF conversion...', flush=True)
os.system('bash /workspace/convert_gguf_v8.sh')
print('ALL DONE — training + GGUF conversion complete', flush=True)
