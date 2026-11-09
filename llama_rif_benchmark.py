import math
import time
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import (
    apply_rotary_pos_emb,
    repeat_kv,
)


# ==============================================================================
# 1. VECTORIZED KALPANA-RIF PHASE ATTENTION MODULE FOR LLAMA
# ==============================================================================

class KalpanaRIFCacheLayer(nn.Module):
    """
    Kalpana-RIF Phase-Manifold KV Cache for LlamaAttention.
    Supports both:
      - 'original': User's original frequency parametrization (min_freq=0.1..10.0, kappa=10.0)
      - 'orthogonal': Exact orthogonal harmonic basis (pi * b / bands)
    Also supports GQA (storing only num_key_value_heads in the manifold) and
    vectorized batch/sequence prefill + O(1)-state token decoding.
    """
    def __init__(
        self,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        bands: int = 2048,
        kappa: float = 10.0,
        mode: str = "original",
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_key_value_groups = num_heads // num_kv_heads
        self.head_dim = head_dim
        self.bands = bands
        self.kappa = kappa
        self.mode = mode
        self.device = device
        self.dtype = dtype

        # Store manifold in num_kv_heads (native GQA support -> 4x-8x smaller in Llama!)
        self.register_buffer(
            "K_re", torch.zeros(1, num_kv_heads, bands, head_dim, device=device, dtype=torch.float32)
        )
        self.register_buffer(
            "K_im", torch.zeros(1, num_kv_heads, bands, head_dim, device=device, dtype=torch.float32)
        )
        self.register_buffer(
            "V_re", torch.zeros(1, num_kv_heads, bands, head_dim, device=device, dtype=torch.float32)
        )
        self.register_buffer(
            "V_im", torch.zeros(1, num_kv_heads, bands, head_dim, device=device, dtype=torch.float32)
        )

        if mode == "original":
            min_freq, max_freq = 0.1, 10.0
            step = (max_freq - min_freq) / (bands - 1) if bands > 1 else 1.0
            o3 = min_freq + torch.arange(bands, device=device, dtype=torch.float32) * step
            p4 = 2 * math.pi * torch.rand(bands, device=device, dtype=torch.float32)
        elif mode == "orthogonal":
            # Exact DFT Harmonic basis: omega_b = 2 * pi * b / B with kappa = 1.0
            # Guarantees (1/B) * sum_{b=0}^{B-1} cos(omega_b (t - tau)) == 1 if t == tau else 0 (for |t - tau| < B)
            self.kappa = 1.0
            o3 = (2.0 * math.pi * torch.arange(bands, device=device, dtype=torch.float32)) / bands
            p4 = torch.zeros(bands, device=device, dtype=torch.float32)
        elif mode == "incommensurate":
            # Golden-ratio / low-discrepancy irrational frequency distribution for T >> B (anti-aliasing)
            self.kappa = 1.0
            phi = (1.0 + math.sqrt(5.0)) / 2.0
            idx = torch.arange(bands, device=device, dtype=torch.float32)
            # Combine uniform coverage of [0, 2*pi) with irrational sub-band offset to destroy periodic aliasing
            o3 = (2.0 * math.pi * idx / bands) + (2.0 * math.pi / (bands * phi)) * torch.sin(idx * phi)
            p4 = 2.0 * math.pi * torch.rand(bands, device=device, dtype=torch.float32)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.register_buffer("o3", o3)
        self.register_buffer("p4", p4)
        self.current_t = 0

    def reset_state(self):
        self.K_re.zero_()
        self.K_im.zero_()
        self.V_re.zero_()
        self.V_im.zero_()
        self.current_t = 0

    def write_kv(self, k: torch.Tensor, v: torch.Tensor):
        """
        Vectorized KV write into the phase manifold.
        k, v: [batch_size, num_kv_heads, seq_len, head_dim] or [batch_size, num_kv_heads, head_dim]
        """
        if k.dim() == 3:
            k = k.unsqueeze(2)
            v = v.unsqueeze(2)

        batch_size, _, seq_len, _ = k.shape
        if self.K_re.shape[0] != batch_size:
            self.K_re = self.K_re.expand(batch_size, -1, -1, -1).clone()
            self.K_im = self.K_im.expand(batch_size, -1, -1, -1).clone()
            self.V_re = self.V_re.expand(batch_size, -1, -1, -1).clone()
            self.V_im = self.V_im.expand(batch_size, -1, -1, -1).clone()

        k_f = k.float()
        v_f = v.float()

        t_idx = torch.arange(
            self.current_t, self.current_t + seq_len, device=k.device, dtype=torch.float32
        )
        # angle: [seq_len, bands]
        angle = self.kappa * t_idx.unsqueeze(1) * self.o3.unsqueeze(0) + self.p4.unsqueeze(0)
        cr = torch.cos(angle)  # [S, B]
        ci = torch.sin(angle)  # [S, B]

        # Contract over seq_len S: [b, h_kv, S, d] x [S, K] -> [b, h_kv, K, d]
        self.K_re += torch.einsum("bhsd, sk -> bhkd", k_f, cr)
        self.K_im += torch.einsum("bhsd, sk -> bhkd", k_f, ci)
        self.V_re += torch.einsum("bhsd, sk -> bhkd", v_f, cr)
        self.V_im += torch.einsum("bhsd, sk -> bhkd", v_f, ci)

        self.current_t += seq_len

    def forward_query(self, q: torch.Tensor, chunk_size: int = 4096) -> torch.Tensor:
        """
        Decode attention output from the phase manifold for query `q`.
        q: [batch_size, num_heads, q_len, head_dim] (causal over [0 .. current_t - 1])
        Returns: [batch_size, num_heads, q_len, head_dim]
        """
        orig_dtype = q.dtype
        q_f = q.float()
        batch_size, num_heads, q_len, _ = q_f.shape

        # Expand KV manifold across GQA groups only during contraction (or repeat_kv)
        K_re = repeat_kv(self.K_re, self.num_key_value_groups)  # [b, H, K, d]
        K_im = repeat_kv(self.K_im, self.num_key_value_groups)
        V_re = repeat_kv(self.V_re, self.num_key_value_groups)
        V_im = repeat_kv(self.V_im, self.num_key_value_groups)

        # Z_re, Z_im: [b, H, q_len, K]
        Z_re = torch.einsum("bhqd, bhkd -> bhqk", q_f, K_re)
        Z_im = torch.einsum("bhqd, bhkd -> bhqk", q_f, K_im)

        max_a = torch.full(
            (batch_size, num_heads, q_len, 1), float("-inf"), device=q.device, dtype=torch.float32
        )
        sum_exp = torch.zeros(
            (batch_size, num_heads, q_len, 1), device=q.device, dtype=torch.float32
        )
        W_re = torch.zeros(
            (batch_size, num_heads, q_len, self.bands), device=q.device, dtype=torch.float32
        )
        W_im = torch.zeros(
            (batch_size, num_heads, q_len, self.bands), device=q.device, dtype=torch.float32
        )

        # Query positions correspond to [current_t - q_len .. current_t - 1]
        q_pos = torch.arange(
            self.current_t - q_len, self.current_t, device=q.device, dtype=torch.float32
        )  # [q_len]

        # Scale factor: in orthogonal cosine mode, self-term (t==tau) has average 1.0 (for b=0) + 0.5 (for b>0),
        # or if we include factor 2/B for non-DC bands, exact delta reconstruction is achieved!
        for start_t in range(0, self.current_t, chunk_size):
            end_t = min(start_t + chunk_size, self.current_t)
            t_range = torch.arange(start_t, end_t, device=q.device, dtype=torch.float32)

            angle = self.kappa * t_range.unsqueeze(1) * self.o3.unsqueeze(0) + self.p4.unsqueeze(0)
            cr = torch.cos(angle)  # [T_c, K]
            ci = torch.sin(angle)  # [T_c, K]

            a_chunk = (
                torch.einsum("bhqk, tk -> bhqt", Z_re, cr)
                + torch.einsum("bhqk, tk -> bhqt", Z_im, ci)
            )
            a_chunk = (a_chunk / self.bands) / math.sqrt(self.head_dim)

            # Causal mask for prefill (when q_len > 1): t <= q_pos
            if q_len > 1:
                causal_mask = t_range.unsqueeze(0) <= q_pos.unsqueeze(1)  # [q_len, T_c]
                a_chunk = a_chunk.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

            chunk_max = torch.max(a_chunk, dim=-1, keepdim=True)[0]
            new_max = torch.maximum(max_a, chunk_max)

            scale = torch.exp(max_a - new_max)
            W_re = W_re * scale
            W_im = W_im * scale
            sum_exp = sum_exp * scale

            exp_a = torch.exp(a_chunk - new_max)
            sum_exp = sum_exp + torch.sum(exp_a, dim=-1, keepdim=True)

            W_re = W_re + torch.einsum("bhqt, tk -> bhqk", exp_a, cr)
            W_im = W_im + torch.einsum("bhqt, tk -> bhqk", exp_a, -ci)
            max_a = new_max

        if self.current_t > 0:
            W_re = W_re / sum_exp
            W_im = W_im / sum_exp

        out_re = torch.einsum("bhkd, bhqk -> bhqd", V_re, W_re)
        out_im = torch.einsum("bhkd, bhqk -> bhqd", V_im, W_im)
        out = (out_re - out_im) / self.bands

        return out.to(orig_dtype)


# ==============================================================================
# 2. PART 1: GROUND-TRUTH ATTENTION FIDELITY TEST (SINGLE LAYER)
# ==============================================================================

def test_attention_fidelity():
    print("=" * 110)
    print("🔬 PART 1: GROUND-TRUTH ATTENTION FIDELITY (EXACT SOFTMAX ATTENTION VS. KALPANA-RIF)")
    print("=" * 110)

    torch.manual_seed(42)
    B, H, D = 1, 8, 64
    bands = 512

    print(f"{'Context (T)':<12} | {'Bands':<6} | {'Original MSE (Cos)':<24} | {'Orthogonal MSE (Cos)':<24} | {'Incommensurate MSE (Cos)':<24}")
    print("-" * 110)

    for T in [64, 256, 512, 1024, 2048]:
        k = torch.randn(B, H, T, D)
        v = torch.randn(B, H, T, D)
        q = torch.randn(B, H, 1, D)

        # Ground-truth Exact Scaled Dot-Product Attention
        scores_gt = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(D)
        probs_gt = torch.softmax(scores_gt, dim=-1)
        out_gt = torch.matmul(probs_gt, v)

        # 1. User's original frequency grid
        rif_orig = KalpanaRIFCacheLayer(H, H, D, bands=bands, mode="original")
        rif_orig.write_kv(k, v)
        out_orig = rif_orig.forward_query(q)
        mse_orig = F.mse_loss(out_orig, out_gt).item()
        cos_orig = F.cosine_similarity(out_orig.flatten(), out_gt.flatten(), dim=0).item()

        # 2. Orthogonal harmonic grid
        rif_orth = KalpanaRIFCacheLayer(H, H, D, bands=bands, mode="orthogonal")
        rif_orth.write_kv(k, v)
        out_orth = rif_orth.forward_query(q)
        mse_orth = F.mse_loss(out_orth, out_gt).item()
        cos_orth = F.cosine_similarity(out_orth.flatten(), out_gt.flatten(), dim=0).item()

        # 3. Incommensurate anti-aliasing grid
        rif_inc = KalpanaRIFCacheLayer(H, H, D, bands=bands, mode="incommensurate")
        rif_inc.write_kv(k, v)
        out_inc = rif_inc.forward_query(q)
        mse_inc = F.mse_loss(out_inc, out_gt).item()
        cos_inc = F.cosine_similarity(out_inc.flatten(), out_gt.flatten(), dim=0).item()

        print(
            f"{T:<12} | {bands:<6} | {mse_orig:.6f} ({cos_orig:.4f})   | {mse_orth:.8f} ({cos_orth:.6f}) | {mse_inc:.6f} ({cos_inc:.4f})"
        )
    print("=" * 110 + "\n")


# ==============================================================================
# 3. PART 2: DROP-IN INTEGRATION INTO PRETRAINED LLAMA (TinyLlama-1.1B-Chat)
# ==============================================================================

class LlamaRIFAttentionWrapper(nn.Module):
    """
    Wraps a pretrained HuggingFace LlamaAttention module to route KV storage
    and attention retrieval through KalpanaRIFCacheLayer while preserving
    pretrained Q/K/V/O projections and RoPE positional embeddings.
    """
    def __init__(self, orig_attn: nn.Module, bands: int = 512, mode: str = "original"):
        super().__init__()
        self.orig_attn = orig_attn
        self.config = orig_attn.config
        self.head_dim = orig_attn.head_dim
        self.num_heads = self.config.num_attention_heads
        self.num_kv_heads = self.config.num_key_value_heads

        device = next(orig_attn.parameters()).device
        dtype = next(orig_attn.parameters()).dtype

        self.rif_cache = KalpanaRIFCacheLayer(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            bands=bands,
            mode=mode,
            device=device,
            dtype=dtype,
        )

    def reset_cache(self):
        self.rif_cache.reset_state()

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.orig_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.orig_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.orig_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # Write RoPE-rotated Key and Value states into the fixed-size RIF phase manifold
        self.rif_cache.write_kv(key_states, value_states)

        # Retrieve attention output directly from the phase manifold
        attn_output = self.rif_cache.forward_query(query_states)

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.orig_attn.o_proj(attn_output)
        return attn_output, None


def run_llama_integration_test():
    print("=" * 110)
    print("🦙 PART 2: PRETRAINED LLAMA-1.1B END-TO-END INFERENCE & NEEDLE-IN-A-HAYSTACK TEST")
    print("=" * 110)

    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    print(f"[*] Loading pretrained Llama model from local cache: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float32, local_files_only=True
    )
    model.eval()

    prompt = (
        "<|system|>\nYou are a helpful AI assistant.</s>\n"
        "<|user|>\nThe secret passkey for project Kalpana is 7492-OMEGA. "
        "What is the secret passkey for project Kalpana?</s>\n"
        "<|assistant|>\nThe secret passkey for project Kalpana is"
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    seq_len = inputs["input_ids"].shape[1]
    print(f"[*] Prompt token length: {seq_len} tokens")

    # 1. Baseline Standard Llama KV Cache
    with torch.no_grad():
        out_base = model(**inputs)
        logits_base = out_base.logits[:, -1, :]
        gen_ids = model.generate(
            **inputs, max_new_tokens=10, do_sample=False
        )
        baseline_text = tokenizer.decode(gen_ids[0][seq_len:], skip_special_tokens=True)

    print(f"\n[1] Standard Llama KV Cache Output : {baseline_text!r}")

    # Test both 'original' RIF grid and 'orthogonal' RIF grid inside all 22 Llama layers
    for mode in ["original", "orthogonal"]:
        bands = 256
        # Patch all layers
        for layer in model.model.layers:
            if isinstance(layer.self_attn, LlamaRIFAttentionWrapper):
                orig = layer.self_attn.orig_attn
            else:
                orig = layer.self_attn
            layer.self_attn = LlamaRIFAttentionWrapper(orig, bands=bands, mode=mode)

        with torch.no_grad():
            # Prefill prompt
            for layer in model.model.layers:
                layer.self_attn.reset_cache()
            out_rif = model(**inputs, use_cache=False)
            logits_rif = out_rif.logits[:, -1, :]

            logit_mse = F.mse_loss(logits_rif, logits_base).item()
            logit_cos = F.cosine_similarity(logits_rif.flatten(), logits_base.flatten(), dim=0).item()

            # Greedy token-by-token generation using ONLY the RIF phase manifold (1 token fed per step!)
            cur_ids = inputs["input_ids"]
            generated = []
            for step in range(10):
                next_token = torch.argmax( logits_rif if step == 0 else step_out.logits[:, -1, :], dim=-1, keepdim=True )
                generated.append(next_token.item())
                pos_id = torch.tensor([[cur_ids.shape[1]]], dtype=torch.long)
                cur_ids = torch.cat([cur_ids, next_token], dim=-1)
                step_out = model(input_ids=next_token, position_ids=pos_id, use_cache=False)

            gen_text = tokenizer.decode(generated, skip_special_tokens=True)

        print(f"\n[2] Kalpana-RIF ({mode.upper()} mode, B={bands} bands across all 22 Llama layers):")
        print(f"    • Final-Layer Logit Cosine Similarity vs Standard Llama : {logit_cos:.6f}")
        print(f"    • Final-Layer Logit MSE vs Standard Llama               : {logit_mse:.8f}")
        print(f"    • Autoregressive Generation (1-token-at-a-time from RIF): {gen_text!r}")

    print("=" * 110)


if __name__ == "__main__":
    test_attention_fidelity()
    run_llama_integration_test()
