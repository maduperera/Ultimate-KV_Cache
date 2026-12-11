# B2 closed-loop first pass: plan, time and cost (for approval; nothing has been launched)

Target: private Space, **L4 24 GB (~$0.80/h)**, model **Qwen3-4B-Instruct-2507** (bf16), runner [space_b2.py](space_b2.py) + [run_b2.py](run_b2.py).
Cap: **MAX_HOURS = 1.6 h = $1.28** (credit guard also stops at balance - 0.15 h; the Space pauses itself). Hard ceiling incl. pause latency < $1.50.

> All timings below are **estimates from FLOP / bandwidth arithmetic and the CPU smoke run, not GPU measurements.** The previous A100 diagnostic cost 33% more than its estimate, so a 1.5x margin is applied.

## Grid (priority order; the cap cuts from the bottom)

Policies (all keep the same exact sink 128 + recent window >=1024 tokens; routed ones fetch exact K/V blocks from host RAM):
`b2:k=16` (rho 1/16) | `quest:k=16` | `meansal:k=16` (the old router) | `window` | `exact_topk:k=16` (oracle, self-skips when its keys do not fit; run at <=32k) | `dense` (last).

| # | step | prompts | policies | est. minutes |
|---|---|---|---|---|
| 1 | CUDA sanity: NIAH 8k, span, seed 0 (aborts the whole plan if it fails) | 1 | 6 | 1 |
| 2 | NIAH 8k + 32k: span / short / decoy x 3 seeds (3 needles each) | 18 | 6 | 15 |
| 3 | NIAH 64k: span / short / decoy x 3 seeds | 9 | 5 | 17 |
| 4 | Qasper standard (LongBench, 4-12k tokens), 20 questions | 20 | 6 | 7 |
| 5 | Qasper padded to ~32k, 10 questions | 10 | 6 | 8 |
| 6 | Qasper padded to ~64k, 8 questions | 8 | 5 | 13 |
| | Space boot + model download (~8 GB) + first run | | | ~6 |
| | **Total nominal** | | | **~67 min = ~$0.89** |

Pessimistic (x1.5): ~100 min = ~$1.34 -> the cap (1.6 h) ends step 6 early rather than overspending. Results are pushed to a private dataset after every step and every 10 min.

How the estimate is built (L4 ~ 50 TFLOPS achieved bf16, 300 GB/s):
* Dense prefill of a 4B model: ~3 s @8k, ~15 s @32k, ~50 s @64k (attention dominates at 64k).
* Conversion to the tiered store per policy: ~1 s @8k, ~4 s @32k, ~8 s @64k (host copy of exact K/V + index/stat build; pinned host RAM 9.4 GB at 64k).
* Routed decode ~100-180 ms/token (per layer: irfft scoring, top-k, host gather, H2D copy, attention; Python loop over 36 layers); answers are 15-45 tokens -> 2-8 s per policy.
* Dense decode at 64k ~130 ms/token (the KV concat copy dominates).

## What each metric will say
* **Accuracy**: closed-loop exact match of the generated text (NIAH) and token F1 (Qasper), mean +- s.e. with n shown. With 9 prompts x 3 needles per cell, differences under ~10-15 points will not be resolvable.
* **Systems** (per policy): TTFT = dense prefill + conversion; ms/token and tok/s; peak VRAM for prefill and decode separately; GPU working set; index size INT8 vs the fp32 copy actually held; host RAM; per-token breakdown (scoring+irfft | top-k | host->GPU gather+copy | attention | rest of forward) on the first prompt of each setting.

## Risks, in order of likelihood
1. **First CUDA run of this code.** Only CPU (fp32 and bf16 on a tiny model, plus 0.5B) is tested. Step 1 aborts the plan on failure (cost ~$0.10).
2. **64k memory on 24 GB**: dense prefill 9.4 GB KV + 8 GB weights + activations ~19 GB of ~22.5 usable. Out-of-memory is caught and recorded per run, not fatal.
3. **Pinned host RAM** (9.4 GB per policy at 64k): falls back to pageable memory if refused (slower).
4. **Speed**: if routed decode is 2x slower than estimated, step 6 (and part of 5) will be cut by the cap.
5. The index is held in fp32 (~0.6 GB at 64k, rho 1/16); the INT8-equivalent size (~0.15 GB) is reported next to it.

## To launch (needs your explicit go-ahead and a **new** HF write token; the earlier pasted one should be revoked)
```
HF_TOKEN=<new write token> python3 b2_closed_loop/deploy_b2.py --plan first          # dry run: prints the plan
HF_TOKEN=<new write token> python3 b2_closed_loop/deploy_b2.py --plan first --go      # creates the private Space, starts billing
```
Confirm the L4 price in the Space hardware list first (I recall $0.80/h); if it differs, pass `--price`.

