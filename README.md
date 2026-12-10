# Kalpana-RIF: Unitary Phase-Rotation & Hierarchical Multi-Scale Spectral Manifold (Nested RIF)

> **Status — verified end-to-end results are in [RESULTS.md](RESULTS.md).** Full-model runs (Llama-3-8B and Qwen3-8B on CPU at 8k; Qwen3-4B-Instruct-2507 on an A100-80GB from 8k to 262k tokens) compare nested RIF against packed 4-bit KV, Quest, hierarchical Quest and a plain-4-bit pyramid, all tuned to the **same whole-model GPU bytes and the same host→GPU transfer per decoded token** (memory and transfer are byte counts of the stored tensors):
> * The spectral (phase-rotation / FFT) encoding gives **no accuracy benefit** over a plain 4-bit pyramid, and equal or slightly worse perplexity.
> * The GPU state is ~95× smaller than BF16 KV at 262k tokens (~0.4 GB vs 36.8 GB, with ~11.4 GB of 4-bit blocks held in host RAM), but with top-16 block promotion retrieval falls to ~25–57% at 262k (Quest / hierarchical Quest are best); full packed 4-bit KV stays at 98.9% (11.5 GB).
> * "Constant space" holds for **GPU** memory only up to the tier horizon; host memory grows with context. An in-place INT8 spectral state drifts and needs an FP32 shadow (3.9× the memory).
> * **Why retrieval drops at 32k+ (diagnosed):** the cause is the **block router**, not the spectral residual. Mean/salient-key summaries of 128-token blocks put the needle block in the top-16 only 43% (32k) / 26% (64k) of the time, versus 96% / 89% for Quest min/max bounds. Min/max routing + the RIF residual tail restores 100% (32k) / 89.1% (64k) needle accuracy. A CPU study of an RIF-native matched-filter router ("token carriers") finds it works for **multi-token (~10-token) contiguous needles up to ~64k** but fails on single-token needles and degrades beyond 128k. See [Section 3.4](#34-qwen3-diagnostics-why-retrieval-drops-at-32k-and-router-experiments) · [RESULTS_DIAG.md](RESULTS_DIAG.md) · [RESULTS_ROUTING.md](RESULTS_ROUTING.md).
> * Not yet done: end-to-end runs on Qwen3-8B and Qwen3.5-9B; the router study is CPU-only and open-loop.
> * The benchmark tables in sections 3.x below are single-layer (layer 0, one KV head) microbenchmarks and a CPU latency microbenchmark; they are kept for reference and are **superseded by RESULTS.md**.
>
> **Try it:** 10-second CPU demo `python3 demo_kv_methods.py 262144 36 8` (exact GPU/host bytes and transfer per token of every method) · Hugging Face Space (code + results page): https://huggingface.co/spaces/MaduRox/UltimateKVCache · raw results: https://huggingface.co/datasets/MaduRox/UltimateKVCache-results
>
> Reproduce: `python3 -u eval_kv_methods.py --model llama3-8b --task wikitext --lengths 8000` · GPU sweep: [`cloud/`](cloud/README.md) · code: `kv_methods.py`, `eval_kv_methods.py`, `benchmark_write_path.py`, `make_results_md.py`.

**Kalpana-RIF** replaces the linearly growing $\mathcal{O}(T)$ GPU KV cache in Transformer LLMs with a constant-space $\mathcal{O}(1)$ **Hierarchical Multi-Scale Resonant Interference Field (Nested RIF)**.

By combining **Unitary Phase Modulation** ($\lvert e^{i\omega_b t}\rvert = 1$), **Conjugate Phase Demodulation** (`irfft`), **Hermitian Half-Spectrum INT8 Quantization**, and a **3-Tier Multi-Scale Spectral Pyramid** that enforces $T_{\text{effective}} \le B_{\text{eff}}$ within every tier, Kalpana-RIF eliminates modulo-B phase cross-talk while maintaining a fixed **~256.4 MB (`0.25 GB`)** active GPU spectral footprint across all 32 layers of `Meta-Llama-3-8B-Instruct`.

---

## Plain-English Overview: Core Concepts

### 1. Is the "Spectral Manifold" Another Name for RIF?

They are closely related, but they refer to two different layers of the system:

* **RIF (Resonant Interference Field):** This is the **algorithmic framework and mathematical operation**. It is the method of using unitary phase rotations ($e^{i\omega_b t}$) to encode and superpose token histories into frequency bands.
* **The Spectral Manifold:** This is the **geometric structure and data container** created by RIF. It is the actual array of complex-valued frequency states ($\Psi_b$) resident in memory.

Think of RIF as the engine and the spectral manifold as the physical engine block where all those phase waves intersect and live.

### 2. What Is a Multiscale Pyramid (Nested RIF)?

As we discovered when pushing past the Nyquist limit ($T > B$), cramming thousands of tokens into a single flat manifold causes phase cross-talk noise ($\sqrt{T / B}$). A **multiscale pyramid** solves this by structuring memory like a temporal wavelet transform or an image pyramid, breaking history into cascading resolution tiers:

* **Tier 1 (High-Resolution Base):** Preserves the immediate local window at full individual token precision. Every recent token gets its own distinct, non-aliased frequency slot.
* **Tier 2 (Mid-Resolution Block Summary):** As tokens age, they are grouped into blocks (e.g., averaging 16 tokens into a single macro-slot) and shifted into a broader spectral band.
* **Tier 3 (Deep-History Macro-Manifold):** Ancient context (e.g., tokens 50k to 256k+) is compressed into higher-level wave summaries, preserving global semantic vectors without individual token cross-talk corruption.

### 3. Why It Matters for Routing

Because pooling tokens together to build this pyramid blurs the exponential softmax peaks (capping direct token retrieval cosine at `~0.65`), it is too lossy to act as the final text generator on its own. However, that exact resolution pyramid provides a **crisp, low-footprint routing signature** on the GPU—allowing the model to instantly locate *which* historical block in CPU RAM contains the exact information it needs, promote only those top blocks into active attention, and recover **>90%–98.8% fidelity**.

---

## 1. System Architecture Diagram

```mermaid
flowchart TD
    subgraph Stream["Incoming Token Stream (K_t, V_t)"]
        Tok["Real-Valued Token Activations K_t, V_t<br/>(With RoPE Position Encoding)"]
    end

    subgraph Pyramid["3-Tier Hierarchical Multi-Scale Manifold (Nested RIF on GPU: ~256.4 MB Across 32 Layers)"]
        direction TB
        T1["Tier 1: High-Resolution Short-Term & Sink Manifold<br/>S = 64 Attention Sinks + W = 960 Recent Tokens (1:1 Exact)<br/>B_eff = 1,024 | B_stored = 513 Hermitian INT8 Bands"]
        T2["Tier 2: Mid-Resolution Historical Manifold<br/>Preceding 15,360 Tokens -> 960 Blocks (16 Tokens/Block)<br/>B_eff = 1,024 | B_stored = 513 Hermitian INT8 Bands"]
        T3["Tier 3: Deep-History Macro Manifold<br/>Ancient History up to 245,760 Tokens -> 1,920 Blocks (128 Tokens/Block)<br/>B_eff = 2,048 | B_stored = 1,025 Hermitian INT8 Bands"]
    end

    subgraph Write["Unitary Phase Modulation (Write)"]
        Mod["Unitary Phasor Rotation: e^(i * omega_b * t), |e^(i * phi)| = 1<br/>Hermitian Symmetry: Psi_(B-b) = conj(Psi_b)<br/>Per-Band Symmetric INT8 Quantization"]
    end

    subgraph Readout["Conjugate Demodulation & Two-Stage Multi-Scale Readout"]
        Demod["O(B log B) Conjugate Inverse Real FFT (torch.fft.irfft)<br/>x_hat(t) = (1/B) Re sum_b Psi_b * e^(-i * omega_b * t)"]
        Route["Stage 1: Query Scores Demodulated Tier 2 & Tier 3 Spectral Signatures<br/>Identifies Top-k Salient Historical Blocks"]
        Promote["Stage 2: Sparse Top-k Block Promotion from Host RAM +<br/>Log-Weighted Coarse Spectral Summaries + Exact Tier 1"]
        Attn["Scaled Dot-Product Attention Output"]
    end

    Tok --> Mod
    Mod --> T1
    Mod --> T2
    Mod --> T3
    T1 --> Demod
    T2 --> Demod
    T3 --> Demod
    Demod --> Route
    Route --> Promote
    Promote --> Attn
```

---

## 2. Mathematical Formulation

### 2.1 Unitary Phase Modulation (Zero Temporal Decay)

For a real-valued key or value stream $x_t \in \mathbb{R}^d$ at discrete step $t \in \lbrace 0, 1, \dots, T-1 \rbrace$, Kalpana-RIF encodes each step into $B$ orthogonal harmonic frequency bands:

$$\omega_b = \frac{2\pi b}{B}, \qquad b \in \lbrace 0, 1, \dots, B-1 \rbrace$$

Each incoming vector is modulated by a complex phasor on the unit circle and accumulated into the complex state $\Psi_b \in \mathbb{C}^d$:

$$\Psi_b(T) = \sum_{t=0}^{T-1} x_t e^{i \omega_b t}, \qquad \lvert e^{i \omega_b t} \rvert = \sqrt{\cos^2(\omega_b t) + \sin^2(\omega_b t)} \equiv 1$$

Unlike State Space Models (SSMs / Mamba) whose recurrent eigenvalues lie strictly inside the unit circle ($\lvert \lambda \rvert < 1$, causing exponential historical decay $\lambda^{T-t} \to 0$), unitary phase rotation preserves the exact $\ell_2$ norm of every historical token indefinitely.

---

### 2.2 Conjugate Phase Demodulation & $\mathcal{O}(B \log B)$ FFT Readout

To retrieve the state at step $\tau$, the manifold multiplies $\Psi_b(T)$ by the **complex conjugate phasor** $e^{-i \omega_b \tau}$ and averages across all $B$ bands:

$$\hat{x}_\tau = \frac{1}{B} \mathrm{Re} \left( \sum_{b=0}^{B-1} \Psi_b(T) e^{-i \omega_b \tau} \right) = x_\tau + \sum_{t \neq \tau} x_t \left( \frac{1}{B} \sum_{b=0}^{B-1} e^{i \omega_b (t - \tau)} \right)$$

Because $\omega_b = \frac{2\pi b}{B}$, the conjugate sum across all positions $\tau \in \lbrace 0, \dots, B-1 \rbrace$ is identically the 1D Discrete Fourier Transform, enabling instantaneous vectorized reconstruction in $\mathcal{O}(B \log B)$ time via `torch.fft.fft` and `torch.fft.irfft`.

---

### 2.3 Hermitian Half-Spectrum Symmetry & Per-Band INT8 Quantization

Because the input activations $K_t, V_t \in \mathbb{R}^d$ are strictly real-valued, their complex Fourier state satisfies **Hermitian conjugate symmetry**:

$$\Psi_{B - b} = \Psi_b^* \qquad \forall b \in \lbrace 1, \dots, \frac{B}{2} - 1 \rbrace$$

Instead of storing all $B_{\text{eff}}$ complex bands, [`HermitianINT8RIFBank`](complex_rif_core.py) stores only the non-redundant half-spectrum:

$$B_{\text{stored}} = \frac{B_{\text{eff}}}{2} + 1$$

Furthermore, because the DC band ($b=0$) carries substantially higher amplitude than high-frequency AC bands, each band $b$ is quantized independently across the head dimension $D$ into symmetric INT8 (`1 byte real + 1 byte imag = 2 bytes/complex value`):

$$s_b = \frac{\max_{d} \left( \lvert \mathrm{Re}(\Psi_{b,d}) \rvert, \lvert \mathrm{Im}(\Psi_{b,d}) \rvert \right)}{127}, \qquad \hat{\Psi}_b = \mathrm{round}\left(\frac{\Psi_b}{s_b}\right) \cdot s_b$$

This reduces memory by **8×** for a given effective capacity $B_{\text{eff}}$ (2× from Hermitian symmetry and 4× from per-band INT8 vs. `complex64`) while preserving `0.9999` cosine similarity inside the orthogonal regime.

---

### 2.4 Why a Flat Manifold Hits the $\sqrt{T / B}$ Cross-Talk Wall

In a single flat manifold of capacity $B_{\text{eff}}$:
* **When $T \le B_{\text{eff}}$:** By Discrete Fourier Orthogonality, $\frac{1}{B_{\text{eff}}} \sum_{b=0}^{B_{\text{eff}}-1} e^{i\omega_b(t-\tau)} = \delta_{t,\tau}$. Cross-talk is identically zero (`100%` fidelity).
* **When $T > B_{\text{eff}}$:** Because unitary phase rotation never decays old tokens, all $T - 1$ non-target tokens remain at full amplitude inside $\Psi_b$. Tokens separated by multiples of $B_{\text{eff}}$ share the exact same phase ($e^{i 2\pi b} = 1$) and alias onto one another, producing a cross-talk noise floor that scales as $\sqrt{T / B_{\text{eff}}}$.

---

### 2.5 Hierarchical Multi-Scale Manifolds (3-Tier Nested RIF)

To eliminate $\sqrt{T / B_{\text{eff}}}$ cross-talk without growing the GPU state linearly with $T$, [`NestedMultiScaleRIF`](complex_rif_core.py) partitions the sequence history into a 3-tier temporal wavelet/Fourier pyramid where **every tier strictly satisfies $T_{\text{effective}} \le B_{\text{eff}}$**:

| Tier | Temporal Horizon | Resolution / Stride | Effective Slots ($T_{\text{eff}} \le B_{\text{eff}}$) | Stored Hermitian INT8 Bands |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (Short-Term & Sinks)** | First 64 sinks + Last 960 tokens | 1:1 Exact Token Resolution | $1,024 \le 1,024$ | **513 Bands** |
| **Tier 2 (Mid-History)** | Preceding 15,360 tokens | 16-Token Block Summaries | $960 \le 1,024$ | **513 Bands** |
| **Tier 3 (Deep-History)** | Preceding 245,760 tokens | 128-Token Macro-Block Summaries | $1,920 \le 2,048$ | **1,025 Bands** |
| **Total GPU Manifold** | **Up to 262,144 Tokens** | **Multi-Scale Pyramid** | **Zero Modulo-B Aliasing** | **2,051 Bands / Layer (`256.4 MB` / 32 Layers)** |

#### Two-Stage Multi-Scale Attention Readout
1. **Coarse Spectral Background + Log-Mass Preservation:**
   Unselected historical blocks remain as demodulated Tier 2 and Tier 3 spectral block summaries weighted in log-softmax space by $\log(S_{\text{tier}})$ ($\log 16$ for Tier 2, $\log 128$ for Tier 3) so the attention partition function $\sum_t e^{q \cdot k_t / \sqrt{d}}$ remains properly normalized.
2. **Sparse Top-k Block Promotion (Solving Intra-Block Blurring):**
   Because averaging 16 or 128 tokens blurs sharp single-token needle spikes inside $\mathrm{softmax}(QK^\top / \sqrt{d})$, the query scores the demodulated Tier 2 and Tier 3 spectral signatures to identify the **Top-k historical blocks** and promotes only those winning blocks from host memory into exact token-level attention alongside Tier 1.

---

## 3. Verified Empirical Benchmarks (`Meta-Llama-3-8B-Instruct`)

Executed via [`benchmark_nested_rif.py`](benchmark_nested_rif.py) on real `Meta-Llama-3-8B-Instruct` activations (32 layers, 8 KV heads, $D=128$, RoPE $\theta = 500,000$):

### 3.1 Unitary Phase-Rotation & Conjugate Readout Audit
* **500,000-Step Unitary Modulus Drift ($\max_t \lvert \lvert e^{i\omega_b t}\rvert - 1 \rvert$):** `1.19e-07` (strict IEEE-754 `float32` epsilon; zero amplitude decay).
* **Single-Token Conjugate Demodulation Cosine ($T \le B$):** `1.000000`
* **$\mathcal{O}(B \log B)$ FFT Sequence Readout Cosine ($T \le B$):** `1.000000`
* **Full 32-Layer `Meta-Llama-3-8B-Instruct` Passkey Verification ($T \le B_{\text{eff}}$):** `100%` token-for-token match (`' 7492-OMEGA<|eot_id|>'`, final 128k-vocab logit relative $\ell_2$ error `5.94e-6`).

### 3.2 Long-Context Multi-Scale Benchmark (64k & 256k Real Tokens)

All three RIF variants below use the same **~256.4 MB (`0.25 GB`)** active GPU spectral footprint across 32 layers (`2,051` stored Hermitian INT8 bands per layer):

| Context Length ($T$) | Architecture (`~256.4 MB` Active GPU Spectral State Across 32 Layers) | Standard FP16 KV Cache | GPU VRAM Savings | Attention-Output Cosine |
| :--- | :--- | :--- | :--- | :--- |
| **65,536 (64k)** | 1. Flat RIF (2,049 bands, modulo-B aliasing $T > 4,096$) | 8.00 GB | 96.8% | `0.6456` |
| **65,536 (64k)** | 2. Nested 3-Tier RIF (Coarse Pyramid Only, $k=0$) | 8.00 GB | 96.8% | `0.6500` |
| **65,536 (64k)** | **3. Nested 3-Tier RIF + Top-16 Block Promotion** | **8.00 GB** | **96.8%** | **`0.9017` (>90%)** |
| **262,144 (256k)** | 1. Flat RIF (2,049 bands, modulo-B aliasing $T > 4,096$) | 32.00 GB | 99.2% | `0.5138` |
| **262,144 (256k)** | 2. Nested 3-Tier RIF (Coarse Pyramid Only, $k=0$) | 32.00 GB | 99.2% | `0.6480` |
| **262,144 (256k)** | **3. Nested 3-Tier RIF + Top-16 Block Promotion** | **32.00 GB** | **99.2%** | **`0.9876` (98.8%)** |

### 3.3 Per-Step Decode Latency Benchmark (32k – 256k Tokens)

Measured per KV head group ($D = 128$, 4 query heads per KV head, averaged over 20 runs), comparing **Standard Full Attention** ($\mathcal{O}(T)$ scan across all historical tokens) against **3-Tier Nested RIF** in two execution modes:
1. **Nested RIF (Full `irfft` Every Step):** Runs conjugate `irfft` demodulation across all 2,051 stored bands + block routing + Top-16 block promotion + attention on every step.
2. **Nested RIF (Cached-Tier Decode):** Reuses the demodulated Tier 2 and Tier 3 block summaries between their 16-token and 128-token block boundaries.

| Context Length ($T$) | Standard Full Attention | Nested RIF (Full `irfft` + Route + Attn) | Latency Reduction (Full `irfft`) | Nested RIF (Cached-Tier + Route + Attn) | Latency Reduction (Cached-Tier) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **32,768 (32k)** | `2.77 ms` | `2.65 ms` | **-4.5% (1.05× faster)** | `1.56 ms` | **-43.6% (1.8× faster)** |
| **65,536 (64k)** | `5.88 ms` | `3.75 ms` | **-36.2% (1.6× faster)** | `2.11 ms` | **-64.2% (2.8× faster)** |
| **131,072 (128k)** | `12.45 ms` | `3.20 ms` | **-74.3% (3.9× faster)** | `1.82 ms` | **-85.3% (6.8× faster)** |
| **262,144 (256k)** | `25.20 ms` | `3.87 ms` | **-84.7% (6.5× faster)** | `2.83 ms` | **-88.8% (8.9× faster)** |

* **Why Latency Drops at Long Context ($T \ge 32\text{k}$):** Standard attention scales linearly $\mathcal{O}(T)$ across all 262,144 tokens (`25.20 ms`), whereas Nested RIF performs `irfft` on a fixed 2,051 bands and attends over a bounded set of ~6,200 vectors (`1,024` Tier-1 tokens + `2,880` Tier-2/3 block summaries + `2,304` promoted tokens from the Top-16 blocks), keeping decode latency nearly flat (`2.83 ms – 3.87 ms`).
* **Short-Context Crossover ($T < 24\text{k}$):** Because `irfft` demodulation and Top-k block routing carry a fixed ~`1.5 ms – 2.5 ms` overhead, standard full attention is faster for short prompts ($T \le 16\text{k}$), with Nested RIF crossing over to become faster at ~28k–32k tokens and reaching **6.5× to 8.9× speedup** at 256k tokens.

### 3.4 Qwen3 diagnostics: why retrieval drops at 32k+, and router experiments

Caveats are given for each part. Full tables are in [RESULTS.md](RESULTS.md) (sweep), [RESULTS_DIAG.md](RESULTS_DIAG.md) and [RESULTS_ROUTING.md](RESULTS_ROUTING.md).

**(a) A100 sweep, Qwen3-4B-Instruct-2507** (needle: 3 prompts x 9 depths; routed methods ~0.38-0.42 GB GPU, top-16):

| T | Packed 4-bit KV | Quest | Hier-Quest | Nested spectral | Plain 4-bit pyramid |
|---|---|---|---|---|---|
| 8k | 100% | 100% | 100% | 100% | 100% |
| 32k | 100% | 100% | 100% | 78.5% | 79.8% |
| 64k | 100% | 100% | 95.1% | 58.9% | 53.5% |
| 128k | 100% | 73.6% | 72.6% | 37.7% | 40.0% |
| 262k | 98.9% | 50.6% | 56.9% | 27.8% | 25.4% |

WikiText dNLL vs exact KV at 262k: packed 4-bit +0.017, Quest +0.267, Hier-Quest +0.168, nested +0.531, plain pyramid +0.437 (2 windows; differences between nested and plain pyramid are within noise).

**(b) Diagnostic (A100, Qwen3-4B-Instruct-2507, needle only).** Tier-3 (128-token block) hit rate of the true needle block in the top-16: mean/salient-key scorer **0.43 @32k, 0.26 @64k**; Quest min/max **0.96 / 0.89**. Dropping the residual spectral tail changes nothing (it carries ~3% of softmax mass). Hybrid (min/max routing + RIF residual): **100% @32k, 89.1% @64k** needle (Quest 100% / 100%) at 313 / 368 MiB GPU vs Quest 199 / 225 MiB. The WikiText comparison of the hybrid against Quest has not been run.

**(c) Router study on real Qwen3-8B retrieval heads (CPU, open-loop).** 2,017 retrieval (query, key) pairs from a real Qwen3-8B dump; synthetic contexts assembled from real blocks of one 4k prompt (3 needles); top-16 block hit rate; no confidence intervals. "Token carriers" keep the lowest 1/rho of the rFFT bands along the token axis (260 B per band per KV head-layer: 128 x INT8 complex + scale) and demodulate the query against them (a matched filter).

| 64k, 120 queries/cell | 10-token span | 1-token needle | span + true RoPE offsets |
|---|---|---|---|
| Carriers 1/16 (2,048 bands, ~146 MiB/model) | 0.93 | 0.14 | 0.69 |
| Carriers 1/8 (4,096 bands, ~292 MiB/model) | 0.97 | 0.25 | 0.85 |
| Quest32 min/max (2048 B/block) | 0.88 | 0.92 | 0.80 |
| Quest128 min/max (512 B/block) | 0.23 | 0.23 | 0.14 |
| Current mean/max-norm (512 B/block) | 0.14 | 0.08 | 0.13 |
| Oracle max-logit (exact) | 0.97 | 0.97 | 0.78 |

With sink-like high-norm distractors injected, Quest32 falls to 0.24 (span) while carriers stay at 0.93. Carriers win only through coherent integration over a contiguous multi-token needle; for a single token they lose. True long-range RoPE phases lower carrier hit rates, but the exact oracle also drops, so part of the loss is in the data.

**Fixed-size index vs context length** (natural, true RoPE; hit@16 / whole-model index size, 36 layers x 8 KV heads):

| Index | 32k | 64k | 128k | 262k |
|---|---|---|---|---|
| Carriers, fixed 4,096 bands (292 MiB) | 0.97 | 0.90 | 0.48 | 0.11 |
| Carriers, fixed 8,192 bands (585 MiB) | 0.99 | 0.92 | 0.63 | 0.24 |
| Quest32 min/max (144 -> 1,152 MiB, grows with T) | 0.85 | 0.76 | 0.44 | 0.29 |
| Current mean/max-norm (36 -> 288 MiB) | 0.21 | 0.13 | 0.09 | 0.08 |

A fixed-size index holds up to ~64k and degrades beyond ~128k; even the exact oracle falls at 262k (0.33). CPU cost per query at 262k is ~5-6 ms for carriers vs ~19 ms for Quest32. These are router-only measurements: end-to-end accuracy with the carrier router inside the cache has **not** been measured.

---

## 4. Repository Structure

* [`complex_rif_core.py`](complex_rif_core.py) — Core implementation of `ComplexRIFManifold` (unitary phase rotation & conjugate demodulation), `HermitianINT8RIFBank` (half-spectrum per-band INT8 quantization), and `NestedMultiScaleRIF` (3-tier multi-scale spectral manifold with two-stage Top-k block promotion).
* [`benchmark_nested_rif.py`](benchmark_nested_rif.py) — Reproducible verification suite auditing 500k-step unitary phase stability and benchmarking Flat RIF vs. 3-Tier Nested RIF on real `Meta-Llama-3-8B-Instruct` activations at 64k and 262k tokens.
* [`kv_methods.py`](kv_methods.py), [`eval_kv_methods.py`](eval_kv_methods.py) — KV-cache methods (packed 4-bit, Quest, Hier-Quest, nested/plain pyramids, hybrid routing) and the needle / WikiText evaluation harness (`--diag` for the router diagnostic).
* [`routing_matched_filter.py`](routing_matched_filter.py), [`routing_followup.py`](routing_followup.py) — CPU router experiments (carriers, span vs single-token needles, true RoPE offsets, fixed-size index scaling).
* [`RESULTS.md`](RESULTS.md), [`RESULTS_DIAG.md`](RESULTS_DIAG.md), [`RESULTS_ROUTING.md`](RESULTS_ROUTING.md) — results.
* [`requirements.txt`](requirements.txt) — Python dependencies (`torch`, `transformers`, `safetensors`, `numpy`).

## 5. Quick Start

```bash
pip install -r requirements.txt
python3 benchmark_nested_rif.py
```
