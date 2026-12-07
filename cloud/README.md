# Cloud GPU run: Qwen3-4B-Instruct-2507, 8k → 256k

What it measures (all through the same `eval_kv_methods.py` harness that produced the Llama-3-8B / Qwen3-8B laptop numbers):

| Row | Meaning |
|---|---|
| `exact` | exact attention over the whole prefix (BF16/FP16 KV bytes) |
| `int4` | whole prefix packed 4-bit on the GPU (no retrieval) |
| `quest_d` | Quest pages + 4-bit KV, tuned to the **same whole-model GPU bytes and same promoted tokens** as nested RIF |
| `nested_d` | 3-tier nested RIF, spectral INT8 GPU state, raw blocks in host memory packed 4-bit, top-16 promotion per tier |
| `plain_d` | same pyramid with plain packed-4-bit summaries (isolates the spectral encoding) |
| `hier_d` | hierarchical Quest (min/max routing over the same 3-tier layout) |

Per length it reports GPU MiB / host MiB (byte counts of the stored tensors, whole model), host→GPU bytes per decoded
token (measured, with the closed-form check), WikiText PPL / paired ΔNLL ± s.e. / KL / top-1 agreement, and needle code
accuracy by depth (3 prompts × 3 depths = 9 depths per length).

## Run
```bash
git clone https://github.com/maduperera/Ultimate-KV_Cache && cd Ultimate-KV_Cache
pip install -r cloud/requirements.txt
export HF_TOKEN=...            # optional; only read from the environment, never written anywhere
bash cloud/run_qwen3_4b_2507.sh
```
`NO_256K=1` skips the 262k rows; `METHODS=exact,int4,quest_d,nested_d` runs a smaller set; results land in `cloud_results/*.json|log`.

## Notes / assumptions
* The model is run **layer by layer from the safetensors weights** (no HF `generate`): exact prefill of the whole sequence
  (flash SDPA, BF16) gives the baseline logits and the exact prefix K/V of each layer; the last 192 tokens are then
  decoded teacher-forced through each compressed method in every layer (Q/K-norm before RoPE, rope θ = 5,000,000).
* Needle accuracy is teacher-forced code-token accuracy (answer tokens scored given the true previous tokens), not free generation.
* 256k rows use 262,000-token windows (the model's native limit is 262,144).
* Latency here is **not** a GPU kernel benchmark; use `benchmark_write_path.py` for per-step costs on the target hardware.
* Rough cost on one A100/H100-80GB: prefill of 256k takes seconds–minutes; the per-token Python loops (192 tokens × 8 KV heads ×
  36 layers × methods) dominate, a few minutes per window. Measured on an A100-80GB: peak GPU memory 26.8 GB at 128k and 44.8 GB at 262k (so 40 GB cards run out of memory at 262k); prefill 0.6 s (8k) to 124 s (262k); the full sweep took ~4.4 h (~$11 at $2.50/h). Verified results: ../RESULTS.md.

