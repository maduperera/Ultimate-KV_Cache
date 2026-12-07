# Verified results — nested RIF vs matched KV baselines (Llama-3-8B-Instruct, Qwen3-8B)

Everything below was produced by the scripts in this folder on an 8 GB CPU laptop. Memory and transfer numbers are **byte
counts of the stored tensors** (whole model, 8 KV heads × all layers, one reusable fetch buffer); host→GPU bytes per decoded
token are measured and match the closed-form formula in every run. Packed 4-bit = group-32 asymmetric, fp16 scale+zero →
**160 B per token per KV head (K+V) = 31.25 % of fp16**, not 25 %.

Setup: 8k tokens, prefix compressed in **every layer**, last tokens scored teacher-forced through the compressed prefix
(`eval_kv_methods.py`). Quest / plain / hierarchical-Quest rows are tuned (window size, page size) to the **same whole-model GPU
bytes** as the spectral nested row and promote the **same number of tokens per step** (10 MiB/token "default", 90–101 MiB/token "scaled").
"Hier-Quest default" is identical to "Quest default" at 8k because the 128-token tier is empty at this length.

## 1. Llama-3-8B-Instruct, WikiText-2, 192 scored tokens (one window), exact PPL 7.262

| Variant | GPU MiB | Host MiB | PPL | ΔPPL | ΔNLL ± s.e. | KL | top-1 |
|---|---|---|---|---|---|---|---|
| exact (fp16 KV) | 975.9 | – | 7.262 | – | – | – | – |
| packed 4-bit KV (full) | 305.0 | – | 7.284 | +0.31 % | +0.0031 ± 0.0039 | 0.0016 | 97.9 % |
| Quest+4bit (default budget) | 106.8 | 248 | 7.299 | +0.50 % | +0.0050 ± 0.0092 | 0.0054 | 97.4 % |
| **Nested spectral (default)** | 107.0 | 264 | 7.290 | +0.39 % | +0.0038 ± 0.0069 | 0.0052 | 97.9 % |
| Plain-4bit pyramid (default) | 106.5 | 219 | 7.323 | +0.83 % | +0.0083 ± 0.0077 | 0.0041 | 97.9 % |
| Quest+4bit (scaled budget) | 34.6 | 288 | 7.263 | +0.02 % | +0.0002 ± 0.0059 | 0.0030 | 97.4 % |
| **Nested spectral (scaled)** | 35.2 | 295 | 7.309 | +0.64 % | +0.0064 ± 0.0108 | 0.0100 | 95.8 % |
| Plain-4bit pyramid (scaled) | 32.3 | 285 | 7.310 | +0.66 % | +0.0066 ± 0.0082 | 0.0065 | 97.9 % |
| Hier-Quest (scaled) | 33.3 | 295 | 7.264 | +0.02 % | +0.0002 ± 0.0123 | 0.0094 | 93.8 % |

## 2. Llama-3-8B-Instruct, 3 hidden codes (15 % / 45 % / 75 % depth), 8,100 tokens, teacher-forced code tokens

| Variant | GPU MiB | code-token acc | first-token | agree w/ exact | logit cos |
|---|---|---|---|---|---|
| exact | 975 | 95.2 % (misses one token at 45 % depth) | 100 % | – | – |
| packed 4-bit KV (full) | 305 | 95.2 % | 100 % | 100 % | 0.9956 |
| Quest+4bit (default) | 107 | 91.1 % | 100 % | 97.2 % | 0.9341 |
| Nested spectral (default) | 107 | 95.8 % | 100 % | 94.4 % | 0.9170 |
| Plain-4bit pyramid (default) | 106 | 91.7 % | 100 % | 91.7 % | 0.9080 |
| Quest+4bit (scaled) | 34.5 | 95.2 % | 100 % | 100 % | 0.9571 |
| Nested spectral (scaled) | 34.8 | 95.8 % | 100 % | 94.4 % | 0.8475 |
| Plain-4bit pyramid (scaled) | 32.1 | 100 % | 100 % | 97.2 % | 0.8870 |
| Hier-Quest (scaled) | 33.1 | 95.2 % | 100 % | 100 % | 0.9795 |

(24–40 scored tokens per method: differences of one token are noise.)

## 3. Qwen3-8B (36 layers, Q/K-norm, rope θ=1e6, enable_thinking=False), 8k

Harness check: "The capital of France is" → " Paris" (p = 0.53); exact_stream equals the full-forward baseline.

| Variant | GPU MiB (exact = 1,098) | Host MiB | PPL (exact 13.223) | ΔNLL ± s.e. | KL | needle code acc | needle logit cos |
|---|---|---|---|---|---|---|---|
| packed 4-bit KV (full) | 343 | – | +2.22 % | +0.0219 ± 0.0178 | 0.0168 | 100 % | 0.9965 |
| Quest+4bit (default) | 120.1 | 279 | +3.55 % | +0.0349 ± 0.0174 | 0.0150 | 100 % | 0.9426 |
| Nested spectral (default) | 120.4 | 297 | +3.03 % | +0.0298 ± 0.0166 | 0.0163 | 100 % | 0.9059 |
| Plain-4bit pyramid (default) | 119.7 | 247 | +3.24 % | +0.0319 ± 0.0190 | 0.0180 | 100 % | 0.9272 |
| Quest+4bit (scaled) | 38.6 | 323 | +4.05 % | +0.0397 ± 0.0174 | 0.0146 | 100 % | 0.9854 |
| Nested spectral (scaled) | 39.2 | 332 | +4.16 % | +0.0408 ± 0.0189 | 0.0214 | 100 % | 0.9153 |

Qwen3-8B is noticeably more sensitive to 4-bit KV than Llama-3 (+2.2 % PPL for full 4-bit, vs +0.31 %).
Host→GPU transfer per decoded token: 11.25 MiB (default) / 101.25 MiB (scaled).

## 4. Cost of the spectral encoding (CPU, one layer, one KV head, `benchmark_write_path.py`)

| | Nested spectral | Plain-4bit pyramid | Hier-Quest | Quest |
|---|---|---|---|---|
| write per token | 2.7–3.4 ms | 0.43 ms | 0.39 ms | 0.40 ms |
| read+write+transfer, 8k | 5.00 ms | 1.93 ms | 2.30 ms | 2.17 ms |
| read+write+transfer, 65k | 11.70 ms | 8.59 ms | 9.71 ms | 11.16 ms |
| read+write+transfer, 262k | 12.73 ms | 9.06 ms | 15.00 ms | 34.51 ms |
| GPU MiB at 262k (default geometry) | 342 | 212 | 403 | 2,080 |

(transfer time is computed at 25 GB/s, not measured; the exact-attention reference is 2.0 / 22 / 149 ms.)

**Drift:** a sliding-window INT8 spectral state updated in place has relative L2 error **1.87** against the true window after
20,480 steps (**2.00** when evicted values come from the 4-bit host copy), against 0.014 for a fresh quantisation. Only an
fp32 shadow accumulator stays at 0.014, at ~4× the memory of the INT8 state. All accuracy tables above build each state from
scratch (no drift) — they are the *ideal* case for the spectral variants.

## 5. What these numbers do and do not show
* At matched GPU memory and matched transfer, **nested spectral, plain-4bit pyramid, Quest and hierarchical Quest are statistically
  indistinguishable** on perplexity (all differences ≤ 1 s.e. of 0.006–0.019) and on this needle test. The spectral encoding
  shows **no measurable accuracy gain**, and costs ~7× the write latency, more GPU bytes per summary, and needs an fp32 shadow
  state to avoid drift. The plain pyramid / hierarchical Quest give the same bounded-memory behaviour without it.
* Standard errors are large (192 scored tokens, one window); the needle tests have 3 needles / 24–40 tokens. The 8k length
  barely exercises the 3-tier hierarchy (tier 3 is empty in the "default" geometry). Meaningful separation needs ≥ 32k tokens,
  many windows, and a GPU (`cloud/`).
* Latency numbers are CPU microbenchmarks of the attention math for one layer/head — not GPU kernel timings.
* The cloud script (`cloud/run_qwen3_4b_2507.sh`) shares the CPU-verified code path but its GPU-specific branches (bf16 SDPA
  prefill, device placement) have **not** been executed on a GPU yet.

Reproduce: `python3 -u eval_kv_methods.py --model {llama3-8b|qwen3-8b} --task {wikitext|needle} --lengths 8000`,
`python3 -u benchmark_write_path.py`.

## 6. GPU results — Qwen3-4B-Instruct-2507 on an A100-80GB (full sweep, 8k to 262k)

Run with the `cloud/` code in a private Hugging Face Space (A100-80GB). 36 dense layers, 8 KV heads x 128, BF16 KV = 144 KiB/token. All 10 steps completed (exit code 0, ~4.4 GPU hours).
Perplexity: WikiText, **192 scored tokens per window**; windows: 8 at 8k, 8 at 32k, 4 at 64k, 3 at 128k, **2 at 262k**. Needle: 3 hidden codes per prompt, **3 prompts per length (9 depths)**,
teacher-forced code-token accuracy. Routing methods are tuned to the same whole-model GPU bytes and the same promoted tokens per step (11.25 MiB per decoded token at 8k, 101.25 MiB
from 32k up); packed 4-bit KV keeps the whole prefix on the GPU. All memory numbers are byte counts of stored tensors; host->GPU bytes match the closed-form formula in every run.

**Needle retrieval (code-token accuracy)**

| T | packed 4-bit KV (full) | Quest | Hier-Quest | Nested spectral INT8 | Plain-4bit pyramid |
|---|---|---|---|---|---|
| 8k | 100% | 100% | 100% | 100% | 100% |
| 32k | 100% | 100% | 100% | 78.5% | 79.8% |
| 64k | 100% | 100% | 95.1% | 58.9% | 53.5% |
| 128k | 100% | 73.6% | 72.6% | 37.7% | 40.0% |
| 262k | 98.9% | 50.6% | 56.9% | 27.8% | 25.4% |

**WikiText dNLL vs exact (mean +- s.e. over scored tokens)**

| T (windows) | packed 4-bit KV | Quest | Hier-Quest | Nested spectral INT8 | Plain-4bit pyramid |
|---|---|---|---|---|---|
| 8k (8) | +0.025 +- 0.008 | +0.024 +- 0.010 | +0.024 +- 0.010 | +0.059 +- 0.014 | +0.041 +- 0.010 |
| 32k (8) | +0.032 +- 0.010 | +0.025 +- 0.010 | +0.056 +- 0.014 | +0.075 +- 0.014 | +0.063 +- 0.012 |
| 64k (4) | +0.036 +- 0.012 | +0.053 +- 0.018 | +0.086 +- 0.023 | +0.119 +- 0.027 | +0.067 +- 0.019 |
| 128k (3) | +0.030 +- 0.015 | +0.046 +- 0.018 | +0.147 +- 0.035 | +0.126 +- 0.032 | +0.036 +- 0.018 |
| 262k (2) | +0.017 +- 0.015 | +0.267 +- 0.054 | +0.168 +- 0.041 | +0.531 +- 0.073 | +0.437 +- 0.065 |

(dNLL of +0.05 is about +5% perplexity. Hier-Quest equals Quest at 8k because the 128-token tier is empty there.)

**GPU memory at 262k (whole model):** exact BF16 KV 36,817 MiB | packed 4-bit KV 11,505 MiB | Quest 386 | Nested INT8 388 | Plain pyramid 379 | Hier-Quest 416 | Nested FP32-shadow
~1.5 GB (3.9x the INT8 state). Host RAM (4-bit blocks) ~11.4 GB. Peak VRAM of the run 44.8 GB. Measured exact prefill on the A100: 0.6 s (8k), 3.7 s (32k), 10.5 s (64k), 34 s (128k), 124 s (262k).

**What this shows**
* The spectral encoding does not help. Nested spectral and the plain 4-bit pyramid have the same retrieval at every length, and nested spectral is **worse** on perplexity (e.g. +0.119 vs +0.067 at 64k,
  +0.126 vs +0.036 at 128k), so at best neutral, at worst slightly harmful.
* The routing metadata matters more than the encoding: Quest and hierarchical Quest (per-block min/max bounds) keep 100% retrieval to 32k (Quest to 64k); both mean+salient-key pyramids already lose needles
  at 32k. The reason was not tested.
* With a fixed ~0.4 GB GPU budget every routed method degrades at 262k (retrieval 25-57%, perplexity +0.17 to +0.53 nats), while full packed 4-bit KV (11.5 GB) stays at 98.9% retrieval, +0.017 dNLL.
  The memory saving of routing (~30x vs packed 4-bit KV, ~95x vs BF16 KV at 262k) is paid for with accuracy that collapses beyond ~64k-128k at this top-16 promotion budget.
* The in-place INT8 spectral window drifts (relative error ~1.1-1.4 after 8k-20k sliding updates vs 0.0096 for a fresh quantisation); the FP32-shadow fix costs ~3.9x the memory.

**Caveats**: 2-3 windows at >=128k (s.e. are large there, differences between nested and plain at 262k are not distinguishable); decode "latency" in the generated table below is a Python loop over KV heads and is
launch-bound (every compressed method looks 17-50x slower than exact attention) - it says nothing about fused kernels and should not be quoted; a single model (Qwen3-4B-Instruct-2507) and one top-k setting (16).

<!-- GPU-RESULTS-START -->

## GPU sweep (generated by make_results_md.py)

### Decode-step latency (NVIDIA A100-SXM4-80GB, 36 layers x 8 KV heads, ms; layer = 8 heads as a Python loop)

| T | method | route | attend (incl. route) | write | gather | H2D | layer | token (all layers) | GPU MiB | host MiB | xfer MiB/token |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8,192 | exact attention | 0.00 | 0.84 | 0.00 | 0.00 | 0.000 | 0.84 | 30.1 | 1152.0 | 0.0 | 0.00 |
| 8,192 | packed 4-bit KV (full) | 0.00 | 3.31 | 4.65 | 0.00 | 0.000 | 7.96 | 286.5 | 360.0 | 0.0 | 0.00 |
| 8,192 | Quest+int4 (page16, top-16) | 0.79 | 7.90 | 7.07 | 0.06 | 0.051 | 15.08 | 542.8 | 108.3 | 315.0 | 11.25 |
| 8,192 | Hier-Quest (3-tier, top-16) | 0.80 | 7.94 | 7.07 | 0.06 | 0.050 | 15.11 | 544.1 | 108.3 | 315.0 | 11.25 |
| 8,192 | Plain-4bit pyramid (top-16) | 0.71 | 8.48 | 7.45 | 0.06 | 0.051 | 16.05 | 577.7 | 74.8 | 315.0 | 11.25 |
| 8,192 | Nested spectral INT8 (tiers cached) | 0.73 | 8.47 | 15.00 | 0.06 | 0.050 | 23.57 | 848.7 | 121.8 | 315.0 | 11.25 |
| 8,192 | Nested spectral INT8 (irfft each step) | 0.73 | 13.90 | 15.00 | 0.06 | 0.050 | 29.01 | 1044.2 | 121.8 | 315.0 | 11.25 |
| 8,192 | Nested FP32-shadow (irfft each step) | 0.72 | 20.64 | 15.00 | 0.06 | 0.050 | 35.75 | 1287.0 | 478.7 | 315.0 | 11.25 |
| 65,536 | exact attention | 0.00 | 1.87 | 0.00 | 0.00 | 0.000 | 1.87 | 67.2 | 9216.0 | 0.0 | 0.00 |
| 65,536 | packed 4-bit KV (full) | 0.00 | 6.76 | 4.65 | 0.00 | 0.000 | 11.41 | 410.6 | 2880.0 | 0.0 | 0.00 |
| 65,536 | Quest+int4 (page16, top-16) | 0.79 | 7.86 | 7.07 | 0.06 | 0.050 | 15.04 | 541.5 | 612.3 | 2835.0 | 11.25 |
| 65,536 | Hier-Quest (3-tier, top-16) | 1.56 | 12.26 | 7.07 | 0.13 | 0.322 | 19.78 | 712.1 | 236.8 | 2835.0 | 101.25 |
| 65,536 | Plain-4bit pyramid (top-16) | 1.42 | 15.41 | 7.45 | 0.13 | 0.321 | 23.31 | 839.3 | 136.4 | 2835.0 | 101.25 |
| 65,536 | Nested spectral INT8 (tiers cached) | 1.41 | 15.49 | 15.00 | 0.13 | 0.321 | 30.94 | 1113.9 | 220.5 | 2835.0 | 101.25 |
| 65,536 | Nested spectral INT8 (irfft each step) | 1.40 | 24.20 | 15.00 | 0.13 | 0.322 | 39.65 | 1427.3 | 220.5 | 2835.0 | 101.25 |
| 65,536 | Nested FP32-shadow (irfft each step) | 1.42 | 35.26 | 15.00 | 0.13 | 0.322 | 50.71 | 1825.6 | 860.1 | 2835.0 | 101.25 |
| 262,144 | exact attention | 0.00 | 6.28 | 0.00 | 0.00 | 0.000 | 6.28 | 226.1 | 36864.0 | 0.0 | 0.00 |
| 262,144 | packed 4-bit KV (full) | 0.00 | 22.82 | 4.65 | 0.00 | 0.000 | 27.47 | 988.8 | 11520.0 | 0.0 | 0.00 |
| 262,144 | Quest+int4 (page16, top-16) | 2.30 | 7.82 | 7.07 | 0.06 | 0.050 | 15.00 | 539.9 | 2340.3 | 11475.0 | 11.25 |
| 262,144 | Hier-Quest (3-tier, top-16) | 1.54 | 12.27 | 7.07 | 0.14 | 0.319 | 19.79 | 712.4 | 452.8 | 11475.0 | 101.25 |
| 262,144 | Plain-4bit pyramid (top-16) | 1.42 | 15.44 | 7.45 | 0.13 | 0.321 | 23.35 | 840.6 | 237.7 | 11475.0 | 101.25 |
| 262,144 | Nested spectral INT8 (tiers cached) | 1.41 | 15.44 | 15.00 | 0.13 | 0.322 | 30.90 | 1112.3 | 385.0 | 11475.0 | 101.25 |
| 262,144 | Nested spectral INT8 (irfft each step) | 1.41 | 24.42 | 15.00 | 0.13 | 0.320 | 39.87 | 1435.3 | 385.0 | 11475.0 | 101.25 |
| 262,144 | Nested FP32-shadow (irfft each step) | 1.42 | 35.29 | 15.00 | 0.13 | 0.321 | 50.74 | 1826.6 | 1508.1 | 11475.0 | 101.25 |

Write-path ms per token per KV head: pack-only (packed 4-bit KV): 0.581; Quest (pages of 16): 0.884; Hier-Quest (min/max, 3 tiers): 0.883; Plain 4-bit pyramid: 0.932; Nested spectral, in place INT8, exact old values (needs raw window): 1.429; Nested spectral, in place INT8, old values from 4-bit host: 1.962; Nested spectral, FP32 shadow state (no drift): 1.875

Drift of the in-place INT8 spectral window: in-place INT8, exact old values: rel.L2 3.1472 (fresh floor 0.0096); in-place INT8, old values from 4-bit host: rel.L2 2.8383 (fresh floor 0.0096); FP32 shadow + INT8 view: rel.L2 0.0096 (fresh floor 0.0096)

### qwen3-4b-2507 | needle | T=131,072 | 3 window(s) | prefill 34.2 s | peak VRAM 25955 MiB | exact bf16 KV 18409 MiB

| variant | GPU MiB | host MiB | xfer MiB/token | code acc | first-token | agree | logit cos | acc by depth |
|---|---|---|---|---|---|---|---|---|
| exact_stream (sanity) | 18409.4 | 0.0 | 0.00 | 100.0% | 100.0% | 100.0% | 1.0000 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.65:1.00, 0.8:1.00, 0.9:1.00 |
| packed 4-bit KV (full) | 5752.9 | 0.0 | 0.00 | 100.0% | 100.0% | 100.0% | 0.9974 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.65:1.00, 0.8:1.00, 0.9:1.00 |
| Quest+int4 (matched to nested default) | 276.8 | 5619.4 | 101.25 | 73.6% | 55.6% | 81.6% | 0.8279 | 0.1:0.90, 0.2:1.00, 0.3:0.67, 0.35:0.90, 0.5:0.73, 0.65:0.56, 0.8:0.70, 0.9:0.44 |
| Nested spectral INT8 default | 282.0 | 5703.8 | 101.25 | 37.7% | 11.1% | 56.9% | 0.7276 | 0.1:0.10, 0.2:0.00, 0.3:0.33, 0.35:0.40, 0.5:0.31, 0.65:0.33, 0.8:0.60, 0.9:1.00 |
| Nested FP32-shadow default (not budget matched) | 1102.2 | 5703.8 | 101.25 | 37.7% | 11.1% | 56.9% | 0.7276 | 0.1:0.10, 0.2:0.00, 0.3:0.33, 0.35:0.40, 0.5:0.31, 0.65:0.33, 0.8:0.60, 0.9:1.00 |
| Plain-4bit pyramid default | 279.8 | 5596.9 | 101.25 | 40.0% | 22.2% | 58.5% | 0.7286 | 0.1:0.10, 0.2:0.00, 0.3:0.56, 0.35:0.40, 0.5:0.36, 0.65:0.22, 0.8:0.60, 0.9:1.00 |
| Hier-Quest default | 279.8 | 5737.5 | 101.25 | 72.6% | 66.7% | 80.8% | 0.8285 | 0.1:0.80, 0.2:1.00, 0.3:0.56, 0.35:0.90, 0.5:0.62, 0.65:0.33, 0.8:0.70, 0.9:1.00 |

### qwen3-4b-2507 | needle | T=262,000 | 3 window(s) | prefill 123.8 s | peak VRAM 43998 MiB | exact bf16 KV 36821 MiB

| variant | GPU MiB | host MiB | xfer MiB/token | code acc | first-token | agree | logit cos | acc by depth |
|---|---|---|---|---|---|---|---|---|
| exact_stream (sanity) | 36820.7 | 0.0 | 0.00 | 100.0% | 100.0% | 100.0% | 1.0000 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.65:1.00, 0.8:1.00, 0.9:1.00 |
| packed 4-bit KV (full) | 11506.5 | 0.0 | 0.00 | 98.9% | 88.9% | 99.2% | 0.9969 | 0.1:0.90, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.65:1.00, 0.8:1.00, 0.9:1.00 |
| Quest+int4 (matched to nested default) | 387.0 | 11407.5 | 101.25 | 50.6% | 22.2% | 66.3% | 0.8373 | 0.1:0.70, 0.2:0.70, 0.3:0.33, 0.35:0.50, 0.5:0.53, 0.65:0.33, 0.8:0.60, 0.9:0.33 |
| Nested spectral INT8 default | 390.2 | 11458.1 | 101.25 | 27.8% | 0.0% | 49.6% | 0.7607 | 0.1:0.10, 0.2:0.00, 0.3:0.33, 0.35:0.20, 0.5:0.41, 0.65:0.22, 0.8:0.60, 0.9:0.22 |
| Nested FP32-shadow default (not budget matched) | 1528.6 | 11458.1 | 101.25 | 27.8% | 0.0% | 49.6% | 0.7607 | 0.1:0.10, 0.2:0.00, 0.3:0.33, 0.35:0.20, 0.5:0.41, 0.65:0.22, 0.8:0.60, 0.9:0.22 |
| Plain-4bit pyramid default | 374.2 | 11323.1 | 101.25 | 25.4% | 0.0% | 47.9% | 0.7589 | 0.1:0.00, 0.2:0.10, 0.3:0.22, 0.35:0.10, 0.5:0.41, 0.65:0.22, 0.8:0.60, 0.9:0.22 |
| Hier-Quest default | 417.3 | 11497.5 | 101.25 | 56.9% | 33.3% | 70.4% | 0.8591 | 0.1:0.60, 0.2:1.00, 0.3:0.56, 0.35:0.40, 0.5:0.53, 0.65:0.67, 0.8:0.40, 0.9:0.44 |

### qwen3-4b-2507 | needle | T=65,536 | 3 window(s) | prefill 10.5 s | peak VRAM 16924 MiB | exact bf16 KV 9193 MiB

| variant | GPU MiB | host MiB | xfer MiB/token | code acc | first-token | agree | logit cos | acc by depth |
|---|---|---|---|---|---|---|---|---|
| exact_stream (sanity) | 9192.9 | 0.0 | 0.00 | 100.0% | 100.0% | 100.0% | 1.0000 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.65:1.00, 0.8:1.00, 0.9:1.00 |
| packed 4-bit KV (full) | 2872.8 | 0.0 | 0.00 | 100.0% | 100.0% | 100.0% | 0.9958 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.65:1.00, 0.8:1.00, 0.9:1.00 |
| Quest+int4 (matched to nested default) | 225.1 | 2790.0 | 101.25 | 100.0% | 100.0% | 97.6% | 0.9761 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.65:1.00, 0.8:1.00, 0.9:1.00 |
| Nested spectral INT8 default | 226.8 | 2823.8 | 101.25 | 58.9% | 33.3% | 70.4% | 0.7627 | 0.1:1.00, 0.2:0.30, 0.3:0.33, 0.35:0.50, 0.5:0.36, 0.65:0.44, 0.8:1.00, 0.9:1.00 |
| Nested FP32-shadow default (not budget matched) | 885.1 | 2823.8 | 101.25 | 58.9% | 33.3% | 70.4% | 0.7627 | 0.1:1.00, 0.2:0.30, 0.3:0.33, 0.35:0.50, 0.5:0.36, 0.65:0.44, 0.8:1.00, 0.9:1.00 |
| Plain-4bit pyramid default | 223.7 | 2739.4 | 101.25 | 53.5% | 33.3% | 66.5% | 0.7754 | 0.1:0.40, 0.2:0.30, 0.3:0.44, 0.35:0.50, 0.5:0.36, 0.65:0.44, 0.8:1.00, 0.9:1.00 |
| Hier-Quest default | 224.1 | 2840.6 | 101.25 | 95.1% | 88.9% | 94.4% | 0.9356 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:0.78, 0.65:1.00, 0.8:1.00, 0.9:1.00 |

### qwen3-4b-2507 | needle | T=8,192 | 3 window(s) | prefill 0.6 s | peak VRAM 9020 MiB | exact bf16 KV 1129 MiB

| variant | GPU MiB | host MiB | xfer MiB/token | code acc | first-token | agree | logit cos | acc by depth |
|---|---|---|---|---|---|---|---|---|
| exact_stream (sanity) | 1128.9 | 0.0 | 0.00 | 100.0% | 100.0% | 100.0% | 0.9999 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.64:1.00, 0.79:1.00, 0.89:1.00 |
| packed 4-bit KV (full) | 352.8 | 0.0 | 0.00 | 100.0% | 100.0% | 100.0% | 0.9949 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.64:1.00, 0.79:1.00, 0.89:1.00 |
| Quest+int4 (matched to nested default) | 121.4 | 289.7 | 11.25 | 100.0% | 100.0% | 100.0% | 0.9814 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.64:1.00, 0.79:1.00, 0.89:1.00 |
| Nested spectral INT8 default | 121.6 | 307.3 | 11.25 | 100.0% | 100.0% | 100.0% | 0.9696 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.64:1.00, 0.79:1.00, 0.89:1.00 |
| Nested FP32-shadow default (not budget matched) | 477.9 | 307.3 | 11.25 | 100.0% | 100.0% | 100.0% | 0.9696 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.64:1.00, 0.79:1.00, 0.89:1.00 |
| Plain-4bit pyramid default | 121.2 | 255.9 | 11.25 | 100.0% | 100.0% | 100.0% | 0.9671 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.64:1.00, 0.79:1.00, 0.89:1.00 |
| Hier-Quest default | 121.4 | 289.7 | 11.25 | 100.0% | 100.0% | 100.0% | 0.9814 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.64:1.00, 0.79:1.00, 0.89:1.00 |

### qwen3-4b-2507 | needle | T=32,768 | 3 window(s) | prefill 3.7 s | peak VRAM 12410 MiB | exact bf16 KV 4585 MiB

| variant | GPU MiB | host MiB | xfer MiB/token | code acc | first-token | agree | logit cos | acc by depth |
|---|---|---|---|---|---|---|---|---|
| exact_stream (sanity) | 4585.2 | 0.0 | 0.00 | 100.0% | 100.0% | 100.0% | 1.0000 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.65:1.00, 0.8:1.00, 0.9:1.00 |
| packed 4-bit KV (full) | 1432.9 | 0.0 | 0.00 | 100.0% | 100.0% | 100.0% | 0.9925 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.65:1.00, 0.8:1.00, 0.9:1.00 |
| Quest+int4 (matched to nested default) | 199.2 | 1373.9 | 101.25 | 100.0% | 100.0% | 100.0% | 0.9848 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.65:1.00, 0.8:1.00, 0.9:1.00 |
| Nested spectral INT8 default | 199.6 | 1383.8 | 101.25 | 78.5% | 66.7% | 84.8% | 0.8327 | 0.1:0.50, 0.2:0.30, 0.3:1.00, 0.35:0.70, 0.5:1.00, 0.65:0.67, 0.8:0.90, 0.9:1.00 |
| Nested FP32-shadow default (not budget matched) | 777.7 | 1383.8 | 101.25 | 78.5% | 66.7% | 84.8% | 0.8327 | 0.1:0.50, 0.2:0.30, 0.3:1.00, 0.35:0.70, 0.5:1.00, 0.65:0.67, 0.8:0.90, 0.9:1.00 |
| Plain-4bit pyramid default | 195.8 | 1310.6 | 101.25 | 79.8% | 77.8% | 85.7% | 0.8423 | 0.1:0.40, 0.2:0.20, 0.3:1.00, 0.35:0.90, 0.5:1.00, 0.65:0.78, 0.8:0.90, 0.9:1.00 |
| Hier-Quest default | 199.2 | 1389.4 | 101.25 | 100.0% | 100.0% | 100.0% | 0.9702 | 0.1:1.00, 0.2:1.00, 0.3:1.00, 0.35:1.00, 0.5:1.00, 0.65:1.00, 0.8:1.00, 0.9:1.00 |

### qwen3-4b-2507 | wikitext | T=131,072 | 3 window(s) | prefill 33.7 s | peak VRAM 26780 MiB | exact bf16 KV 18405 MiB

| variant | GPU MiB | host MiB | xfer MiB/token | PPL | dPPL | dNLL +- s.e. | KL | top-1 |
|---|---|---|---|---|---|---|---|---|
| exact_stream (sanity) | 18404.9 | 0.0 | 0.00 | 10.327 | -0.01% | -0.0001 +- 0.0007 | 0.0001 | 99.5% |
| packed 4-bit KV (full) | 5751.5 | 0.0 | 0.00 | 10.638 | +2.99% | +0.0295 +- 0.0146 | 0.0245 | 93.2% |
| Quest+int4 (matched to nested default) | 275.4 | 5619.4 | 101.25 | 10.811 | +4.67% | +0.0456 +- 0.0177 | 0.0606 | 89.8% |
| Nested spectral INT8 default | 279.7 | 5703.8 | 101.25 | 11.713 | +13.40% | +0.1257 +- 0.0320 | 0.1607 | 84.2% |
| Nested FP32-shadow default (not budget matched) | 1093.2 | 5703.8 | 101.25 | 11.713 | +13.40% | +0.1257 +- 0.0320 | 0.1607 | 84.2% |
| Plain-4bit pyramid default | 278.4 | 5596.9 | 101.25 | 10.705 | +3.64% | +0.0358 +- 0.0179 | 0.0660 | 89.4% |
| Hier-Quest default | 278.4 | 5737.5 | 101.25 | 11.967 | +15.86% | +0.1472 +- 0.0345 | 0.1438 | 82.3% |

### qwen3-4b-2507 | wikitext | T=262,000 | 2 window(s) | prefill 123.5 s | peak VRAM 44823 MiB | exact bf16 KV 36817 MiB

| variant | GPU MiB | host MiB | xfer MiB/token | PPL | dPPL | dNLL +- s.e. | KL | top-1 |
|---|---|---|---|---|---|---|---|---|
| exact_stream (sanity) | 36816.6 | 0.0 | 0.00 | 17.096 | +0.02% | +0.0002 +- 0.0011 | 0.0002 | 99.0% |
| packed 4-bit KV (full) | 11505.2 | 0.0 | 0.00 | 17.386 | +1.72% | +0.0170 +- 0.0152 | 0.0269 | 91.1% |
| Quest+int4 (matched to nested default) | 385.7 | 11407.5 | 101.25 | 22.325 | +30.61% | +0.2670 +- 0.0535 | 0.2094 | 79.4% |
| Nested spectral INT8 default | 388.2 | 11458.1 | 101.25 | 29.079 | +70.13% | +0.5314 +- 0.0734 | 0.3945 | 72.1% |
| Nested FP32-shadow default (not budget matched) | 1520.7 | 11458.1 | 101.25 | 29.079 | +70.13% | +0.5314 +- 0.0734 | 0.3945 | 72.1% |
| Plain-4bit pyramid default | 378.5 | 11317.5 | 101.25 | 26.458 | +54.79% | +0.4369 +- 0.0650 | 0.2883 | 74.5% |
| Hier-Quest default | 416.1 | 11497.5 | 101.25 | 20.219 | +18.29% | +0.1680 +- 0.0411 | 0.1799 | 78.1% |

### qwen3-4b-2507 | wikitext | T=32,768 | 8 window(s) | prefill 3.7 s | peak VRAM 13236 MiB | exact bf16 KV 4581 MiB

| variant | GPU MiB | host MiB | xfer MiB/token | PPL | dPPL | dNLL +- s.e. | KL | top-1 |
|---|---|---|---|---|---|---|---|---|
| exact_stream (sanity) | 4580.9 | 0.0 | 0.00 | 10.051 | +0.07% | +0.0007 +- 0.0004 | 0.0001 | 99.5% |
| packed 4-bit KV (full) | 1431.5 | 0.0 | 0.00 | 10.373 | +3.28% | +0.0323 +- 0.0095 | 0.0280 | 92.9% |
| Quest+int4 (matched to nested default) | 196.5 | 1375.3 | 101.25 | 10.299 | +2.54% | +0.0251 +- 0.0100 | 0.0319 | 92.3% |
| Nested spectral INT8 default | 197.4 | 1383.8 | 101.25 | 10.825 | +7.78% | +0.0749 +- 0.0144 | 0.0638 | 90.4% |
| Nested FP32-shadow default (not budget matched) | 769.2 | 1383.8 | 101.25 | 10.825 | +7.78% | +0.0749 +- 0.0144 | 0.0638 | 90.4% |
| Plain-4bit pyramid default | 194.4 | 1310.6 | 101.25 | 10.699 | +6.53% | +0.0632 +- 0.0124 | 0.0520 | 90.4% |
| Hier-Quest default | 192.3 | 1395.0 | 101.25 | 10.623 | +5.77% | +0.0561 +- 0.0135 | 0.0559 | 89.8% |

### qwen3-4b-2507 | wikitext | T=65,536 | 4 window(s) | prefill 10.5 s | peak VRAM 17766 MiB | exact bf16 KV 9189 MiB

| variant | GPU MiB | host MiB | xfer MiB/token | PPL | dPPL | dNLL +- s.e. | KL | top-1 |
|---|---|---|---|---|---|---|---|---|
| exact_stream (sanity) | 9188.9 | 0.0 | 0.00 | 9.542 | +0.06% | +0.0006 +- 0.0007 | 0.0001 | 99.7% |
| packed 4-bit KV (full) | 2871.5 | 0.0 | 0.00 | 9.884 | +3.65% | +0.0358 +- 0.0120 | 0.0249 | 93.8% |
| Quest+int4 (matched to nested default) | 223.8 | 2790.0 | 101.25 | 10.057 | +5.46% | +0.0531 +- 0.0179 | 0.0682 | 90.2% |
| Nested spectral INT8 default | 224.8 | 2823.8 | 101.25 | 10.739 | +12.61% | +0.1188 +- 0.0265 | 0.1035 | 88.7% |
| Nested FP32-shadow default (not budget matched) | 877.2 | 2823.8 | 101.25 | 10.739 | +12.61% | +0.1188 +- 0.0265 | 0.1035 | 88.7% |
| Plain-4bit pyramid default | 222.4 | 2739.4 | 101.25 | 10.192 | +6.87% | +0.0665 +- 0.0185 | 0.0664 | 90.5% |
| Hier-Quest default | 222.8 | 2840.6 | 101.25 | 10.393 | +8.98% | +0.0860 +- 0.0233 | 0.0839 | 88.8% |

### qwen3-4b-2507 | wikitext | T=8,192 | 8 window(s) | prefill 0.6 s | peak VRAM 10665 MiB | exact bf16 KV 1125 MiB

| variant | GPU MiB | host MiB | xfer MiB/token | PPL | dPPL | dNLL +- s.e. | KL | top-1 |
|---|---|---|---|---|---|---|---|---|
| exact_stream (sanity) | 1124.9 | 0.0 | 0.00 | 8.920 | +0.04% | +0.0004 +- 0.0004 | 0.0001 | 99.5% |
| packed 4-bit KV (full) | 351.5 | 0.0 | 0.00 | 9.138 | +2.49% | +0.0246 +- 0.0077 | 0.0219 | 94.2% |
| Quest+int4 (matched to nested default) | 121.2 | 288.3 | 11.25 | 9.130 | +2.40% | +0.0237 +- 0.0098 | 0.0338 | 93.0% |
| Nested spectral INT8 default | 121.6 | 305.9 | 11.25 | 9.454 | +6.04% | +0.0586 +- 0.0138 | 0.0484 | 92.2% |
| Nested FP32-shadow default (not budget matched) | 478.2 | 305.9 | 11.25 | 9.454 | +6.04% | +0.0586 +- 0.0138 | 0.0484 | 92.2% |
| Plain-4bit pyramid default | 121.2 | 254.5 | 11.25 | 9.288 | +4.17% | +0.0408 +- 0.0095 | 0.0347 | 92.5% |
| Hier-Quest default | 121.2 | 288.3 | 11.25 | 9.130 | +2.40% | +0.0237 +- 0.0098 | 0.0338 | 93.0% |

<!-- GPU-RESULTS-END -->

