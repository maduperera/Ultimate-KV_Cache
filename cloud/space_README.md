---
title: UltimateKVCache
emoji: 🧪
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.9.1
python_version: "3.10"
app_file: app.py
pinned: false
---

# UltimateKVCache — matched KV-cache method comparison (Nested RIF vs Quest vs packed 4-bit KV)

Research code and **verified** results comparing a 3-tier "nested RIF" (phase-rotation / FFT spectral summaries + host-memory 4-bit blocks)
against packed 4-bit KV, Quest, hierarchical Quest and a plain-4-bit pyramid, **at the same whole-model GPU bytes and the same host→GPU transfer per decoded token**
(all memory/transfer numbers are byte counts of the stored tensors). Models: Llama-3-8B-Instruct, Qwen3-8B (8k, CPU) and Qwen3-4B-Instruct-2507 (8k → 262k, A100-80GB).

* **Results (read first):** [`RESULTS.md`](RESULTS.md) — also shown on this Space's page · raw JSON + logs: [dataset `MaduRox/UltimateKVCache-results`](https://huggingface.co/datasets/MaduRox/UltimateKVCache-results)
* **GitHub (same code, history):** https://github.com/maduperera/Ultimate-KV_Cache

**Headline findings:** the spectral encoding gives no accuracy benefit over a plain 4-bit pyramid (equal or slightly worse perplexity); Quest / hierarchical Quest route better than the
mean+salient-key pyramids; with a ~0.4 GB GPU budget every routed method degrades beyond ~64k–128k tokens (retrieval 25–57% at 262k) while full packed 4-bit KV (11.5 GB) holds 98.9%.
Caveats (few windows at ≥128k, single model for the GPU sweep, one top-k, launch-bound latency) are listed in RESULTS.md.

## Try it
1. **10 seconds, no download, CPU:** `python3 demo_kv_methods.py 262144 36 8` — exact GPU/host bytes and transfer per token of every method at 262k tokens.
2. **Accuracy on a real model (CPU, 8k):** `python3 -u eval_kv_methods.py --model qwen3-8b --task wikitext --lengths 8000 --M 192` (also `--task needle`; `llama3-8b` needs gated access; ~1 h on a laptop).
3. **GPU sweep (8k → 262k):** duplicate this Space onto an A100-80GB (~\$2.50/h; the full sweep took ~4.4 h ≈ \$11), add a secret `HF_TOKEN` (write access to your own results dataset) and a variable
   `RUN_PLAN` = `smoke` (≈10 min) | `trimmed` (≈1.5 h) | `full` (≈4.5 h). It runs in the background, pushes results to `RESULTS_REPO`, and **pauses itself when finished**.
   Nothing runs unless `RUN_PLAN` is set and a GPU is attached. Or run `cloud/run_qwen3_4b_2507.sh` on any 80 GB GPU.

Files: `kv_methods.py` (all methods + exact byte accounting) · `eval_kv_methods.py` (full-model harness, CPU/GPU) · `benchmark_write_path.py` (write/route/fetch/attend timing, drift) ·
`make_results_md.py` · `demo_kv_methods.py` · `complex_rif_core.py` (phase-rotation core) · `cloud/` (runner, requirements).
