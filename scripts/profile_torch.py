#!/usr/bin/env python3
"""Time prefill and decode of a causal LM with plain PyTorch (no serving engine).

A fallback for GPUs that vLLM does not support (e.g. the P100 on CloudLab
c240g5 nodes); prefer scripts/profile_llm.py against a real server. Needs torch
and transformers on the GPU node:

    python scripts/profile_torch.py Qwen/Qwen2.5-1.5B-Instruct out.json

For each batch size, runs one forward pass over a batch of equal-length prompts
(prefill), then decodes token by token with the KV cache. Reports, per batch size:
  prefill_tps: 1 / slope of prefill time against prompt tokens per request
  decode_tps:  decoded tokens per second for each request in the batch
"""
import json, statistics, sys, time
import torch
from transformers import AutoModelForCausalLM

MODEL, OUT = sys.argv[1], sys.argv[2]
LENGTHS, BATCHES, DECODE_STEPS, REPEATS = [256, 512, 1024, 2048, 4096], [1, 4, 8, 16], 128, 3
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
vocab = model.config.vocab_size

def sync():
    torch.cuda.synchronize()

@torch.no_grad()
def run(batch, length):
    ids = torch.randint(1000, vocab - 1000, (batch, length), device="cuda")
    sync(); t0 = time.perf_counter()
    out = model(input_ids=ids, use_cache=True)
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    sync(); t1 = time.perf_counter()
    past = out.past_key_values
    for _ in range(DECODE_STEPS):
        out = model(input_ids=nxt, past_key_values=past, use_cache=True)
        past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
    sync(); t2 = time.perf_counter()
    return t1 - t0, t2 - t1

def slope(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)

run(1, 64)  # warm up
results = {"model": MODEL, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "dtype": "float16", "decode_steps": DECODE_STEPS, "by_batch": {}}
for batch in BATCHES:
    rows = []
    for length in LENGTHS:
        try:
            times = [run(batch, length) for _ in range(REPEATS)]
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"batch {batch} length {length}: out of memory, skipped", flush=True)
            continue
        prefill = statistics.median(t[0] for t in times)
        decode = statistics.median(t[1] for t in times)
        rows.append({"prompt_tokens": length, "prefill_s": prefill, "decode_s": decode,
                     "decode_tps": DECODE_STEPS / decode})
        print(f"batch {batch} length {length}: prefill {prefill:.3f}s, decode {DECODE_STEPS / decode:.1f} tok/s", flush=True)
    if len(rows) >= 2:
        entry = {"prefill_tps": 1 / slope([r["prompt_tokens"] for r in rows], [r["prefill_s"] for r in rows]),
                 "decode_tps": statistics.median(r["decode_tps"] for r in rows), "rows": rows}
        results["by_batch"][str(batch)] = entry
        print(f"batch {batch}: --prefill-tps {entry['prefill_tps']:.0f} --decode-tps {entry['decode_tps']:.1f}", flush=True)
    json.dump(results, open(OUT, "w"), indent=2)
print("DONE", flush=True)
