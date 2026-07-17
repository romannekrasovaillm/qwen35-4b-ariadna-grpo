#!/usr/bin/env python3
"""Test GRPO model vs SFT baseline on classification task."""
import json, torch, sys
from transformers import AutoModelForCausalLM, AutoTokenizer

print('Loading SFT baseline...', flush=True)
sft = AutoModelForCausalLM.from_pretrained(
    'Rob1234567/qwen3.5-4b-ariadna-sft-v1',
    torch_dtype=torch.bfloat16, trust_remote_code=True, device_map='auto')
sft.eval()
tok = AutoTokenizer.from_pretrained('Rob1234567/qwen3.5-4b-ariadna-sft-v1', trust_remote_code=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token

print('Loading GRPO model...', flush=True)
grpo = AutoModelForCausalLM.from_pretrained(
    '/workspace/grpo_final_v3',
    torch_dtype=torch.bfloat16, trust_remote_code=True, device_map='auto')
grpo.eval()

types = 'algorithmic_primitive, architectural_component, behavioral_pattern, boundary_condition, data_structure, diagnostic_metric, empirical_finding, experiment_configuration, hypothesis, interpretive_framework, procedural_step, benchmark, task, theoretical_result'

tests = [
    ("Grokking — delayed generalization phenomenon. Type:", "behavioral_pattern"),
    ("KV-cache — stores keys and values of previous tokens. Type:", "data_structure"),
    ("MMLU — benchmark across 57 subjects. Type:", "benchmark"),
    ("Lottery ticket hypothesis — sparse subnetworks in random initialization. Type:", "hypothesis"),
    ("RMSNorm — normalization by root mean square. Type:", "architectural_component"),
    ("Speculative decoding — draft model + verification. Type:", "algorithmic_primitive"),
    ("Perplexity — exponent of cross-entropy loss. Type:", "diagnostic_metric"),
    ("Compute-optimal ~20 tokens/param — IsoFLOP observation. Type:", "empirical_finding"),
    ("Cosine LR schedule with warmup — optimizer setup. Type:", "experiment_configuration"),
    ("Circuits framework — interpretable computation graphs. Type:", "interpretive_framework"),
    ("Reward model training — RLHF pipeline step. Type:", "procedural_step"),
    ("Code generation — producing executable code from description. Type:", "task"),
    ("Universal approximation theorem — neural network can approximate any function. Type:", "theoretical_result"),
    ("Lost-in-the-middle — degradation for mid-context info. Type:", "boundary_condition"),
    ("Gated DeltaNet — linear recurrent attention with delta rule. Type:", "architectural_component"),
    ("Group-relative advantage — normalized reward within group. Type:", "algorithmic_primitive"),
    ("Reward hacking — exploiting proxy reward. Type:", "behavioral_pattern"),
    ("pass@k — fraction of tasks with at least one correct sample. Type:", "diagnostic_metric"),
    ("SWE-bench — GitHub-issue benchmark. Type:", "benchmark"),
    ("Attention-mass eviction — KV-cache block eviction policy. Type:", "algorithmic_primitive"),
]

sft_ok = 0
grpo_ok = 0
details = []

for prompt, ref in tests:
    full = f'{prompt} Pick ONE type: {types}. Answer with one word.'
    inputs = tok(full, return_tensors='pt')

    inputs_dev = inputs.to(sft.device)
    with torch.no_grad():
        sft_out = sft.generate(**inputs_dev, max_new_tokens=30, temperature=0.0, pad_token_id=tok.pad_token_id)
    sft_pred = tok.decode(sft_out[0], skip_special_tokens=True)[len(full):].strip()

    inputs_dev = inputs.to(grpo.device)
    with torch.no_grad():
        grpo_out = grpo.generate(**inputs_dev, max_new_tokens=30, temperature=0.0, pad_token_id=tok.pad_token_id)
    grpo_pred = tok.decode(grpo_out[0], skip_special_tokens=True)[len(full):].strip()

    sft_pass = ref in sft_pred.lower()
    grpo_pass = ref in grpo_pred.lower()
    sft_ok += sft_pass
    grpo_ok += grpo_pass

    print(f'  Q: {prompt[:50]}...', flush=True)
    print(f'    SFT:  {"PASS" if sft_pass else "FAIL"} — {sft_pred[:80]}', flush=True)
    print(f'    GRPO: {"PASS" if grpo_pass else "FAIL"} — {grpo_pred[:80]}', flush=True)

    details.append({
        'prompt': prompt,
        'reference': ref,
        'sft_pred': sft_pred,
        'grpo_pred': grpo_pred,
        'sft_correct': sft_pass,
        'grpo_correct': grpo_pass,
    })

n = len(tests)
print(f'\nSFT:  {sft_ok}/{n} = {sft_ok/n:.1%}', flush=True)
print(f'GRPO: {grpo_ok}/{n} = {grpo_ok/n:.1%}', flush=True)

with open('/workspace/test_results.json', 'w') as f:
    json.dump({'sft_accuracy': sft_ok/n, 'grpo_accuracy': grpo_ok/n, 'details': details}, f, indent=2, ensure_ascii=False)
print('Results saved to /workspace/test_results.json', flush=True)
