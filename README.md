# B2: tiered KV-block routing with a spectral index (closed-loop validated on Qwen3-4B)

**Status (Dec 2026): research prototype, validated closed loop (real autoregressive generation) on one model, `Qwen/Qwen3-4B-Instruct-2507`, on one 24 GB GPU (NVIDIA L4) up to 64k tokens.**
Small samples (3 prompts per needle cell, 8-20 Qasper questions): gaps under ~10-20 points are not resolvable. Everything below is reproducible from this repo; raw per-run records are in [`results/`](results/).

## What B2 is

B2 is **not** a lossy KV compressor. Exact K and V are kept; only *where they live* and *which blocks are read* change.

| Tier | Contents | Where |
|---|---|---|
| 1A | **Dense bypass**: if the prompt is at most `dense_bypass_tokens` (default 32,768) tokens, plain dense attention, no offload, no routing | GPU |
| 1B | **Hot-block LRU cache**: exact 128-token K/V blocks recently fetched, `gpu_cache_blocks` slots per (layer, KV head) | GPU |
| 2 | **B2 spectral index**: per KV head, the low-frequency `rfft` bins (1/16 of them by default) of the post-RoPE keys along the token axis, `S[f] = sum_t k_t e^{-2 pi i f t / Tmax}` | GPU |
| 3 | **Exact K/V blocks** (128 tokens each) for the whole context | pinned host RAM |

Always on GPU, in every routed mode: the first 128 tokens (attention sink) and the most recent >=1024 tokens (window), both exact.

**Decode step (per layer):** the post-RoPE query is correlated with the spectral state (`A[f] = sum_d S[f,d] q[d]`), an `irfft` gives a low-pass-filtered logit for every token position (a matched filter), scores are max-pooled per 128-token block and over the query heads of each KV group, and the top-K blocks are selected. Only the selected blocks that are not already in the GPU cache cross PCIe; softmax attention is then exact over sink + selected blocks + window.
Because selection never touches the stored values, the cache and the bypass are pure transport optimisations: `b2_3tier` produces bit-identical tokens to `b2` with the same K (tested).

Why a spectral index: in the open-loop CPU study on real Qwen3-8B retrieval heads, contiguous multi-token needles add up coherently in the low-pass matched filter, which ranked the needle block far better than a per-block mean (the earlier router) and used about half the metadata of Quest's min/max at 32-token pages. Known weakness: it is a low-pass filter, so isolated single-token features are weak (see limitations).

![B2 3-Tier Adaptive KV Cache Architecture](docs/b2_3tier_architecture.jpg)
*Implemented 3-tier B2 routing flow for Qwen3-4B (36 layers, 8 KV heads, D=128, 128-token blocks): short prompts (`<= 32,768` tokens) bypass directly to dense GPU attention; longer prompts route via the GPU spectral index and fetch only cache-miss exact blocks from pinned host RAM.*

## Results (Qwen3-4B-Instruct-2507, L4 24 GB, greedy, closed loop)

Full tables with standard errors: [RESULTS_B2.md](RESULTS_B2.md) (first pass: 373 runs) and [results_b2_3tier.md](results_b2_3tier.md) (3-tier ablation).

**Needle retrieval** (3 secrets per prompt, exact match of the *generated* text; 3 prompts per cell; top-16 x 128 tokens = 2,048 routed tokens + 128 sink + >=1,024 window):

| variant | policy | 8k | 32k | 64k |
|---|---|---|---|---|
| span (~10-token code) | dense | 100% | 100% | 100% |
| | **B2** | **100%** | **100%** | **100%** |
| | Quest (min/max pages) | 100% | 89% | 89% |
| | old mean/salient-key router | 78% | **0%** | **0%** |
| | sink + window only | 11% | 0% | 0% |
| short (one-token answer) | dense / **B2** | 100% / 100% | 100% / 100% | 100% / 100% |
| | Quest / old router | 100% / 89% | 100% / 44% | 89% / 33% |
| decoy (span + 12 decoy codes) | dense | 78% | 78% | 100% |
| | B2 K=16 | 78% | 56% | **33%** |
| | Quest K=16 | 33% | 33% | 33% |

Reading: B2 matches dense on span and short needles to 64k and beats Quest and the old router. **B2 with K=16 fails on decoys at 64k (33%).** Increasing K fixes it (64k decoy, 3 prompts): K=16 33%, K=32 78 +- 22%, **K=64 100%** (dense 100%).

**Qasper** (LongBench, token F1 of the generated answer): standard (n=20) dense 44.8 / B2 45.5 / Quest 44.2; padded to ~64k with distractor articles (n=8) dense 34.3 / B2 33.8 / Quest 31.2 / old router 21.7 / window 12.0. All non-window methods are within error bars (s.e. 8-12). `b2_3tier` K=32 scored 28.3 +- 9.7 on the same 64k slice: not distinguishable from dense at n=8, but not "on par" either.

**Systems** (per generated token, 36 layers; Python-loop decode, not a fused kernel):

| 64k context | decode ms/tok | PCIe + gather ms/tok | GPU working set |
|---|---|---|---|
| dense (full KV on GPU) | 161 | - | ~9.4 GB KV |
| B2 K=32, every block over PCIe | 179-188 | 96 | 0.78 GB |
| **b2_3tier K=32, 64-block cache** | **123-131** | **36-42** (cache hit rate 79-81%) | 1.9 GB |
| b2_3tier K=64, 128-block cache | 160 | 45 (hit 87%) | 3.1 GB |

* At K=32 the GPU cache cuts PCIe+gather by ~57% at the same selection (42% at K=16) and makes routed decoding **~18-23% faster than dense at 64k**. At K=64 (the setting that matches dense on decoys) it only breaks even with dense speed.
* At 8k and 32k routing is slower than dense (about 110-135 vs 49 / 98 ms), which is why tier 1A sends short prompts to plain dense (bypassed runs: 49.1 vs 48.5 ms at 8k, 97.8 vs 98.0 ms at 32k span; the 32k decoy prompts, rerun after making the bypass depend on the prompt length only, measured 107 vs 98 ms, ~8% slower, cause not confirmed).
* Index size at 64k: 146 MiB INT8-equivalent per whole model (1/16 of the bins; the harness holds an fp32 working copy of 576 MiB); Quest's min/max bounds: 72 MiB. Host RAM: ~9.0 GiB of exact K/V.
* Time to first token at 64k: ~80 s (dense prefill ~72-75 s + conversion to the tiered store).

## Limitations (please read)

* One model, one GPU class, small n (see top). No confidence intervals beyond standard errors; the 32k decoy cell has only 2 prompts.
* Prefill is dense on the GPU (then offloaded), so the full KV must fit once: 64k fits for the 4B model on 24 GB; larger models or contexts need a streamed prefill (not built).
* Decoy robustness needs K=64 (3 GB working set); K=16-32 is not enough at 64k.
* The CPU router study behind the design (real Qwen3-8B retrieval heads, open loop) found the low-pass spectral router good for multi-token spans but weak for isolated single-token keys and degrading beyond ~128k tokens at fixed index size; closed-loop "short" needles (a one-token answer inside a multi-token sentence) were fine here, but a true single-token key has not been tested closed loop.
* Needle-block "coverage" metrics are diagnostics; they do not prove the model used a block (any-head coverage barely changed between K=16 and K=64 while accuracy changed a lot).
* `peak decode` VRAM in the result files is inflated for routed policies because the harness keeps the dense prefill cache alive to share one prefill across policies; use "GPU store".

## Future hardware concept (FPGA / AI SoC — not implemented)

The diagram below illustrates a conceptual dedicated-hardware mapping of B2 (replacing the host PCIe bottleneck with a direct high-bandwidth DDR/LPDDR bus and hardware iFFT/DMA units). **This is a design concept only — not implemented and not measured.** All benchmark numbers in this repository come from the PyTorch GPU + pinned host-RAM software prototype above.

![B2 Spectral KV-Routing — FPGA & AI SoC Concept](docs/b2_fpga_soc_concept.jpg)

## Background: what did not work (history, not in this repo)

An earlier design (a 3-tier "nested RIF" of per-block spectral/mean summaries with host-RAM 4-bit blocks) was evaluated on Qwen3-4B up to 262k tokens. Its spectral encoding gave no accuracy benefit over a plain 4-bit pyramid, and needle retrieval collapsed past 32k (78%/59% at 32k/64k) because the mean/salient-key block router missed the needle block (router hit rate 0.43 at 32k, 0.26 at 64k, vs 0.96/0.89 for Quest min/max). B2 replaces that router. The old code and results remain in git history (commit `4c5bd73` and earlier).

## Repository layout

```
b2_closed_loop/
  b2_index.py       incremental spectral index (SpectralIndex)
  b2_cache.py       tiered KV store, policies: dense | b2 | quest | exact_topk | meansal | window
  b2_3tier.py       GPU hot-block LRU cache (policy b2_3tier); dense bypass is in b2_attention.py
  b2_attention.py   Hugging Face attention hook, chunked prefill, closed-loop greedy generation
  b2_profile.py     VRAM / TTFT / per-token latency and stage breakdown
  tasks.py          NIAH (span / short / decoy) and Qasper (standard + padded-long)
  run_b2.py         resumable runner -> JSONL;  report.py, report_3tier.py -> markdown / CSV
  space_b2.py, deploy_b2.py   private Hugging Face Space runner (dry run by default, cost caps, auto-pause)
  test_b2.py, test_b2_3tier.py, reference_router.py   CPU checks (23 tests)
RESULTS_B2.md, results_b2_3tier.md   result tables;  results/   raw per-run records (JSONL / CSV)
docs/                                architecture & hardware-concept diagrams
```

## Reproduce

Requirements: Python 3.9+, `pip install -r requirements.txt`. The CPU tests need no GPU, no downloads and no tokens (a tiny random Qwen3 and random keys; if a real-key dump is absent the parity test falls back to random keys). The GPU runs need a CUDA GPU with >=24 GB (Qwen3-4B bf16 + 64k dense prefill) and downloads the model (~8 GB), wikitext-2 and LongBench-Qasper. The cloud runner needs *your own* Hugging Face write token and prepaid credit; `deploy_b2.py` is a dry run unless you pass `--go` and has a hard wall-clock/cost cap. The `git` field inside the result records is the commit of the temporary Space that ran them, not of this repository; the code that ran on the GPU is byte-identical to `b2_closed_loop/` here (the first pass ran before the `b2_3tier` additions, which do not change the baseline paths; the tests check this).

```bash
pip install -r requirements.txt
cd b2_closed_loop
python3 test_b2.py && python3 test_b2_3tier.py      # CPU, ~1 min: index parity (~4e-7) vs the reference router, dense == HF generate(),
                                                       # routed policies with K=all == dense, 3-tier == b2 at equal K, cache never stale
python3 run_b2.py --model Qwen/Qwen3-4B-Instruct-2507 --device cuda --tasks niah --lengths 65536 --variants decoy \
    --policies b2_3tier:k=64:cache=128 b2:k=16 dense --seeds 0 1 2 --out out.jsonl && python3 report_3tier.py out.jsonl
python3 deploy_b2.py --plan tier3          # dry run of the cloud plan; --go creates a private Space and starts GPU billing
```
