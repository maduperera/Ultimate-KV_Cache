# b2_3tier results

`results/tier3/results_b2.jsonl`: 60 records (60 scored, 0 errors). Model `Qwen/Qwen3-4B-Instruct-2507` on `NVIDIA L4`, git `87e41dc`, greedy decoding, closed loop.

Policies: `dense` full GPU KV | `b2-k16` baseline B2 (every selected block crosses PCIe each step) | `b2_3tier-kK-cC-bypN`: same B2 selection, plus a GPU LRU cache of C exact blocks per (layer, KV head) so only cache misses cross PCIe, plus dense pass-through when prompt+generation <= N tokens.

Column notes: *needle cover* = fraction of (layer, step) selections in which the needle's block was selected, averaged over the 3 needles: **any-head** = at least one KV head of the layer selected it; **all-heads** = averaged over all KV heads (most heads are not retrieval heads, so it is low by construction). *PCIe+gather ms/tok* = host-RAM gather + host->GPU copy (+ the selection read-back), summed over layers; *score ms/tok* = spectral scoring + irfft. Every run in this file was timed with the per-stage synchronised timer (dense and baseline b2 too), so latencies are directly comparable inside this file but run ~0-10% slower than the unprofiled numbers in RESULTS_B2.md.

## 1. 64k `decoy` NIAH ablation

| policy | exact match (mean +- s.e.) | n prompts | needle cover any-head | needle cover all-heads | cache hit rate | MiB fetched/tok | PCIe+gather ms/tok | cache gather ms/tok | score ms/tok | **decode ms/tok** | GPU store MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 100.0% +- 0.0 | 3 | - | - | - | - | - | - | - | **160.8** | 0 |
| b2-k16-u128-rho16 | 33.3% +- 0.0 | 3 | 92% | 56.1% | - | - | 55.3 | - | 24.6 | **147.5** | 777 |
| b2-k32-u128-rho16 | 77.8% +- 22.2 | 3 | 94% | 62.3% | - | - | 96.0 | - | 24.7 | **187.9** | 777 |
| b2_3tier-k16-u128-rho16-c64-byp32k | 33.3% +- 0.0 | 3 | 92% | 56.1% | 79% | 59.5 | 27.8 | 4.3 | 25.1 | **125.1** | 1929 |
| b2_3tier-k32-u128-rho16-c64-byp32k | 77.8% +- 22.2 | 3 | 94% | 62.3% | 81% | 108.5 | 36.2 | 5.1 | 23.9 | **131.4** | 1929 |
| b2_3tier-k64-u128-rho16-c128-byp32k | 100.0% +- 0.0 | 3 | 96% | 68.7% | 87% | 154.5 | 45.1 | 11.5 | 24.4 | **159.7** | 3081 |

## 2. Latency and cache-hit sweep across context length (NIAH `span` and `decoy`)

| task | T | policy | bypassed to dense | exact match | cache hit rate | PCIe+gather ms/tok | cache gather ms/tok | score ms/tok | **decode ms/tok (median)** | n |
|---|---|---|---|---|---|---|---|---|---|---|
| decoy | 8000 | dense | no | 66.7% +- 33.3 | - | - | - | - | **48.8** | 2 |
| decoy | 8000 | b2_3tier-k32-u128-rho16-c64-byp32k | yes | 66.7% +- 33.3 | - | - | - | - | **49.3** | 2 |
| decoy | 33000 | dense | no | 66.7% +- 33.3 | - | - | - | - | **98.4** | 2 |
| decoy | 33000 | b2_3tier-k32-u128-rho16-c64-byp32k | yes | 66.7% +- 33.3 | - | - | - | - | **106.8** | 2 |
| decoy | 66000 | dense | no | 100.0% +- 0.0 | - | - | - | - | **160.8** | 3 |
| decoy | 66000 | b2-k16-u128-rho16 | no | 33.3% +- 0.0 | - | 55.3 | - | 24.6 | **147.5** | 3 |
| decoy | 66000 | b2-k32-u128-rho16 | no | 77.8% +- 22.2 | - | 96.0 | - | 24.7 | **187.9** | 3 |
| decoy | 66000 | b2_3tier-k16-u128-rho16-c64-byp32k | no | 33.3% +- 0.0 | 79% | 27.8 | 4.3 | 25.1 | **125.1** | 3 |
| decoy | 66000 | b2_3tier-k32-u128-rho16-c64-byp32k | no | 77.8% +- 22.2 | 81% | 36.2 | 5.1 | 23.9 | **131.4** | 3 |
| decoy | 66000 | b2_3tier-k64-u128-rho16-c128-byp32k | no | 100.0% +- 0.0 | 87% | 45.1 | 11.5 | 24.4 | **159.7** | 3 |
| span | 8000 | dense | no | 100.0% +- 0.0 | - | - | - | - | **48.5** | 2 |
| span | 8000 | b2_3tier-k16-u128-rho16-c64-byp0k | no | 100.0% +- nan | 94% | 22.9 | 4.3 | 15.1 | **110.0** | 1 |
| span | 8000 | b2_3tier-k32-u128-rho16-c64-byp32k | yes | 100.0% +- 0.0 | - | - | - | - | **49.1** | 2 |
| span | 33000 | dense | no | 100.0% +- 0.0 | - | - | - | - | **98.0** | 2 |
| span | 33000 | b2_3tier-k32-u128-rho16-c64-byp32k | yes | 100.0% +- 0.0 | - | - | - | - | **97.8** | 2 |
| span | 66000 | dense | no | 100.0% +- 0.0 | - | - | - | - | **160.6** | 3 |
| span | 66000 | b2-k32-u128-rho16 | no | 100.0% +- 0.0 | - | 96.6 | - | 14.1 | **178.6** | 3 |
| span | 66000 | b2_3tier-k32-u128-rho16-c64-byp32k | no | 100.0% +- 0.0 | 79% | 36.7 | 5.2 | 14.0 | **123.2** | 3 |

### Effect of the GPU cache at 64k (same K, same selection): PCIe cost and total decode

| variant | K | baseline b2 PCIe+gather ms/tok | b2_3tier PCIe+miss+cache-gather ms/tok | baseline decode ms/tok | b2_3tier decode ms/tok | hit rate |
|---|---|---|---|---|---|---|
| span | 32 | 96.6 | 42.0 | 178.6 | 123.2 | 79% |
| decoy | 16 | 55.3 | 32.0 | 147.5 | 125.1 | 79% |
| decoy | 32 | 96.0 | 41.3 | 187.9 | 131.4 | 81% |

## 3. 64k padded Qasper (token F1)

| policy | F1 (mean +- s.e.) | n | cache hit rate | PCIe+gather ms/tok | **decode ms/tok** |
|---|---|---|---|---|---|
| dense | 34.3 +- 11.5 | 8 | - | - | **157.6** |
| b2_3tier-k32-u128-rho16-c64-byp32k | 28.3 +- 9.7 | 8 | 65% | 34.7 | **123.2** |

Earlier baseline pass (RESULTS_B2.md, n=8, same slice): dense 34.3 +- 11.5, b2-k16 33.8 +- 11.5.

## Caveats

- Small prompt counts (3 per NIAH cell, 8 for Qasper): gaps under ~10-20 points are not resolvable.
- Needle-cover numbers diagnose routing; they do not prove the model used the block.
- The harness keeps the dense prefill cache resident, so `peak decode MiB` is inflated for routed policies; `GPU store MiB` (incl. the LRU cache and the fp32 index copy) is the working set.
- Decode is a Python loop over layers; the cache removes PCIe traffic but adds bookkeeping (CPU hit/miss logic, GPU gather).
