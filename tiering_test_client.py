import random
import string
import sys
import time

import requests

URL = "http://localhost:8000/v1/completions"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

random.seed(42)


def make_prompt(tag: str, n_words: int) -> str:
    words = [
        "".join(random.choices(string.ascii_lowercase, k=random.randint(3, 9)))
        for _ in range(n_words)
    ]
    return f"[{tag}] " + " ".join(words)


def send(prompt: str, max_tokens: int = 4):
    t0 = time.time()
    resp = requests.post(
        URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        },
        timeout=120,
    )
    resp.raise_for_status()
    dt = time.time() - t0
    return dt


# Each prompt of 2000 random words is ~6860 tokens (measured via the real
# tokenizer), safely under max_model_len=8192, ~27 chunks at chunk_size=256.
# max_local_cpu_size=2.0GB / 7340032 bytes/chunk =~ 285 chunks capacity.
#
# Deliberately conservative sizing (per Hasan's direction to avoid heavy
# promotion churn, which also matches realistic tiering usage): 10 prompts
# (~270 chunks) comfortably fit within the DRAM budget on their own. One
# "pressure" prompt pushes just over budget, forcing eviction of exactly
# ~1 prompt's worth (the oldest, prompt 0, under LRU). A single re-request
# of prompt 0 then exercises exactly one CXL promotion -- not a sustained
# churn pattern -- which is what we want to validate cleanly first.
prompts = [make_prompt(f"chunk{i}", 2000) for i in range(11)]

print("=== Phase 1: initial stores (should all be fresh STOREs) ===")
for i, p in enumerate(prompts):
    dt = send(p)
    print(f"  prompt {i}: {dt:.2f}s")

print("\n=== Phase 2: one more distinct large prompt to push DRAM over budget ===")
extra = make_prompt("pressure", 2000)
dt = send(extra)
print(f"  pressure prompt: {dt:.2f}s")

print("\n=== Phase 3: re-request prompt 0 (should be DRAM-evicted by now, promoted from CXL) ===")
dt = send(prompts[0])
print(f"  re-request prompt 0: {dt:.2f}s")

print("\nDone. Check server log for cxl-tiering STORE/HIT lines.")
