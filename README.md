# Ultimate KV Cache — Kalpana-RIF (Resonant Interference Field)

A research prototype that stores a transformer's Key/Value cache in a **fixed-size frequency-domain state** instead of a buffer that grows linearly with context length. It runs as a drop-in replacement for `LlamaAttention` in Hugging Face `transformers`, and was tested end-to-end on a pretrained `TinyLlama-1.1B-Chat-v1.0` (22 layers, GQA, RoPE).

> [!IMPORTANT]
> **Status: early research prototype.** All benchmarks below were run on CPU at short context lengths (≤ 131K for the latency test, ≤ 1,280 tokens for retrieval tests). **Retrieval at 500K tokens has not been demonstrated.** The *Limitations* section explains what the data does and does not support.

---

## 1. Core idea

A standard KV cache stores every past token: memory is `O(T)`. Kalpana-RIF modulates each token's key/value onto a bank of `B` complex carriers (phase slots) and accumulates them into four fixed tensors:

```
K_re, K_im, V_re, V_im   shape: [batch, num_kv_heads, B, head_dim]
```

Memory is therefore `O(B · d)`, independent of context length `T`.

Writing token `t`:

$$K_{re} \mathrel{+}= k_t \cos(\omega_b t + \phi_b), \qquad K_{im} \mathrel{+}= k_t \sin(\omega_b t + \phi_b)$$

Reading (query `q`): demodulate the per-slot scores, apply a real softmax, then remodulate the weights onto the value bands:

$$a_m = \frac{1}{B\sqrt{d}} \,\mathrm{Re}\sum_b (q \cdot K_b)\, e^{-i\omega_b m}, \qquad p = \mathrm{softmax}(a), \qquad \text{out} = \frac{1}{B}\,\mathrm{Re}\sum_b V_b \,\hat{p}_b$$

### The capacity law (important)

The four tensors hold `2B` real numbers per head dimension, so **at most `2B` tokens can be stored losslessly** (proved and measured below). Beyond `2B`, any fixed-size state must either let tokens interfere (noise) or **choose what to keep** (eviction/compression). The versions below are different answers to that trade-off.

---

## 2. Architecture

```mermaid
flowchart TD
    subgraph LLAMA["Pretrained Llama decoder layer (weights unchanged)"]
        H["hidden_states"] --> QP["q_proj"]
        H --> KP["k_proj"]
        H --> VP["v_proj"]
        QP --> ROPE["RoPE (apply_rotary_pos_emb)"]
        KP --> ROPE
    end

    ROPE -->|"k_t (post-RoPE)"| SAL["Saliency / spectral-innovation score<br/>||k_t - k_ema|| x ||v_t||"]
    VP -->|"v_t"| SAL

    subgraph RIF["Kalpana-RIF fixed manifold: K_re, K_im, V_re, V_im of shape [b, H_kv, B, d]"]
        LOCAL["Bank 3: Local ring<br/>(most recent tokens, exact)"]
        IMP["Bank 1: Impulse bank<br/>(high-saliency tokens, exact)"]
        SMOOTH["Bank 2: Multi-scale smooth bank<br/>(pooled spans of M tokens)"]
    end

    SAL -->|"new token"| LOCAL
    LOCAL -->|"evicted: saliency > weakest impulse"| IMP
    LOCAL -->|"evicted: low saliency"| SMOOTH
    IMP -->|"displaced"| SMOOTH

    ROPE -->|"q_t"| READ
    RIF --> QUANT["Per-band INT8 / INT4 spectral quantization"]
    QUANT --> READ["FFT readout, O(B log B)<br/>1) Z = q . K<br/>2) a = FFT(Z) (demodulate)<br/>3) p = softmax(a + log_mass)<br/>4) W = FFT(p) (remodulate)<br/>5) out = V . W"]
    READ --> OP["o_proj"] --> NEXT["next layer"]
```

Each write into a phase slot is **coherent and differential**: the slot's previous occupant is demodulated and subtracted (`K += (k_new − k_old)·e^{iω m}`). With an orthogonal grid this leaves the other `B − 1` slots untouched.

---

## 3. Repository contents

| File | What it contains |
| :--- | :--- |
| [`llama_rif_benchmark.py`](llama_rif_benchmark.py) | **v1** `KalpanaRIFCacheLayer`: the original formulation (`original` grid) plus an orthogonal DFT grid, tested against exact softmax and inside TinyLlama |
| [`llama_rif_long_context.py`](llama_rif_long_context.py) | **v2** `KalpanaRIFv2Layer`: FFT readout + resonant lock-in (anchor slots + local ring) |
| [`kalpana_multiscale_rif.py`](kalpana_multiscale_rif.py) | **v3** `MultiScaleSpectralRIF`: impulse / smooth / local banks + per-band spectral quantization |
| [`benchmarks/`](benchmarks/) | Raw console output from the runs reported below |

### Quick start

```bash
pip install -r requirements.txt
python llama_rif_benchmark.py        # v1: fidelity + TinyLlama
python llama_rif_long_context.py     # v2: FFT latency + over-capacity needle
python kalpana_multiscale_rif.py     # v3: quantization, multi-needle, TinyLlama INT8
```

The scripts load `TinyLlama/TinyLlama-1.1B-Chat-v1.0` with `local_files_only=True`. Remove that flag to download the model on first run.

---

## 4. Benchmark results

All numbers come from the files in `benchmarks/` (CPU, PyTorch 2.2, transformers 4.57). "Cosine" means cosine similarity between the RIF attention output and exact `softmax(QKᵀ/√d)V`.

### 4.1 Frequency grid: original vs. orthogonal (B = 512, random K/V/Q)

| Context T | Original grid (`0.1–10`, κ=10) | Orthogonal DFT grid (`2πb/B`) |
| ---: | :---: | :---: |
| 64 | 0.9985 | **1.000000** (MSE 0) |
| 256 | 0.7007 | **1.000000** (MSE 0) |
| 512 | 0.5911 | **1.000000** (MSE 0) |
| 1,024 | 0.5080 | 0.6574 |
| 2,048 | 0.4680 | 0.4207 |

The original grid aliases every `2π(B−1)/(κ·Δω·(B−1)) ≈ 0.063·B` tokens. The orthogonal grid is exact up to `T = B`, then degrades because of the capacity law. A half-spectrum grid `ω_b = π(b+0.5)/B` was measured to be **exact up to T = 2B = 4,096** for `B = 2048` (93.5% at 4,200, 72% at 4,300).

### 4.2 Drop-in inside pretrained TinyLlama-1.1B (all 22 layers, B = 256, T = 76)

| Configuration | Logit cosine vs. standard KV | Generated answer |
| :--- | :---: | :--- |
| Standard Llama KV cache | 1.000000 | `7492-OMEGA.` |
| RIF, original grid | 0.996428 | `7492-OMEGA.` |
| RIF, orthogonal grid | **1.000000** (MSE 0) | `7492-OMEGA.` |

Here `T < B`, so this test confirms that the integration is correct (RoPE, GQA, causal prefill, token-by-token decode). It does not test compression.

### 4.3 FFT readout latency (B = 2048, single head group, CPU)

| Context T | v1 chunked loop `O(T·B)` | v2 FFT `O(B log B)` | Speedup |
| ---: | ---: | ---: | ---: |
| 2,048 | 28.81 ms | 2.40 ms | 12× |
| 8,192 | 121.47 ms | 1.99 ms | 61× |
| 32,768 | 680.20 ms | 1.72 ms | 395× |
| 131,072 | 3,997.29 ms | 1.65 ms | 2,418× |

The FFT readout is exact (cosine 0.99999988 vs. softmax at `T = B`). The v1 readout loops over every past position, so the "constant 1.97 ms" in the original notebook was measured at `T ≈ 110` and does not hold at long context.

### 4.4 Spectral smoothness and per-band quantization (real TinyLlama layer-10 K/V, B = 256)

| Measurement | Value |
| :--- | :---: |
| DC / AC band amplitude ratio | **26.69×** (strong low-frequency concentration) |
| Key crest factor, time domain | 6.52× |
| Per-band crest factor, frequency domain | 3.52× |

| Precision (per-band scale) | Cosine vs. FP32 | MSE |
| :--- | :---: | :---: |
| FP16 | 100.0000% | 0.00000000 |
| **INT8** | **99.9683%** | 0.00000159 |
| INT4 | 90.1710% | 0.00043866 |

Quantization must be **per band**. A single per-head scale gave only 63.8% at INT8, because the large DC band forces a coarse scale on every other band.

### 4.5 Over-capacity retrieval in TinyLlama (prompt streamed in chunks)

| Test | Context T | Bands B | Ratio | Standard KV | RIF output |
| :--- | ---: | ---: | ---: | :--- | :--- |
| v2 lock-in, FP32 | 605 | 128 | 4.7× | `9184-ZEPHYR` | `9184-ZEPHYR` ✅ |
| v3 multi-scale, INT8 | 668 | 128 | 5.2× | `4829-KRYPTON` | `4829-KRYPTON` ✅ |

In both prompts the passkey appears in the **first** chunk, followed by repetitive filler. The v3 configuration was tuned until it passed this prompt (`impulse_ratio = 0.55` so the 65-token briefing fits in the impulse bank). See Limitations.

### 4.6 Synthetic multi-needle stress test (v3, T = 1,280, B = 128, INT8)

Five needles spread across a smooth random-walk background:

| Query | Original v1 (B=128) | v3 multi-scale (current code) |
| :--- | :---: | :---: |
| Needle @ t=50 | 94.49% | 8.15% |
| Needle @ t=280 | 94.59% | 8.99% |
| Needle @ t=520 | 92.46% | 9.80% |
| Needle @ t=810 | 96.61% | 21.39% |
| Needle @ t=1050 | 96.51% | 93.01% |
| Background @ t=420 | 11.75% | 36.26% |

> [!WARNING]
> **Known regression.** An earlier v3 configuration scored 98.4–99.3% on all five needles in this test. The final code adds a fixed saliency boost to the first `b_impulse` tokens (needed for 4.5). That permanently fills the impulse bank, so later needles can't enter it. Tests 4.5 and 4.6 cannot both pass with the current eviction policy. Fixing this is the top open item.

### 4.7 Long-stream needle retention (v2, B = 2048, synthetic)

| Tokens actually streamed | Needle cosine | Write cost |
| ---: | :---: | :---: |
| 2,148 | 92.51% | 10.4 ms/token |
| 4,048 | 74.46% | 4.2 ms/token |
| 10,048 | 99.53% | 8.3 ms/token |

Retention is not yet stable as the stream grows. The per-token Python write loop (~4–10 ms/token on CPU) means a 500K-token stream has not been run.

---

## 5. Memory footprint

Per layer, the state is `4 × num_kv_heads × B × head_dim × bytes`. For a Llama-3-8B-shaped layer (8 KV heads, head_dim 128):

| Bands B | FP16 / layer | INT8 / layer | INT8, 32 layers | Lossless capacity (2B) |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 16 MB | 8 MB | 256 MB | 4,096 tokens |
| 16,384 | 128 MB | 64 MB | 2 GB | 32,768 tokens |
| 250,000 | 1.91 GB | 0.95 GB | 30.5 GB | 500,000 tokens |

Storing 500K tokens **losslessly** takes `B = 250,000`. In FP16 that is exactly the same 61 GB as a standard KV cache, because the transform is a rotation (Parseval). The real savings come from (a) quantizing in the frequency domain (measured: INT8 ≈ lossless, INT4 ≈ 90%) and (b) choosing which tokens to keep when `T > 2B`. Choice (b) is lossy by construction.

---

## 6. Limitations (read before citing numbers)

1. **No 500K result.** The longest retrieval test is 1,280 tokens (synthetic) and 668 tokens (TinyLlama). The longest latency test is 131K, and it measures readout only.
2. **Above `2B` tokens this is an eviction cache.** Like H2O, SnapKV and StreamingLLM, it keeps a subset of tokens (in Fourier space, with a pooled summary of the rest). Information about evicted tokens is lost.
3. **Tuned on the test prompt.** The TinyLlama over-capacity passes depend on the needle being in the first chunk and on bank sizes chosen for that prompt. A position-agnostic needle-in-a-haystack sweep (needle depth 0–100%) has not been run.
4. **Multi-needle regression** (Section 4.6).
5. **Quantization is simulated** (quantize-dequantize in FP32), and only the FFT readout benefits from it. No packed INT8/INT4 storage or kernels yet.
6. **CPU-only, small model.** No GPU kernels, no Llama-3-8B runs, no perplexity or LongBench / RULER evaluations.

## 7. Roadmap

- [ ] Position-agnostic eviction that passes 4.5 and 4.6 at the same time (learned or attention-score-based saliency instead of fixed anchor boosts)
- [ ] Vectorized/batched lock-in writes (remove the per-token Python loop)
- [ ] Needle-in-a-haystack depth × length sweep and RULER on Llama-3-8B
- [ ] Perplexity vs. `B` curves on WikiText / PG-19
- [ ] Packed INT8/INT4 storage and a fused GPU readout kernel
- [ ] Head-to-head comparison against H2O, SnapKV, StreamingLLM and KIVI at equal memory

## License

Add a license of your choice before public distribution.
