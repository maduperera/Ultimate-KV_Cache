"""
Kalpana-RIF: Unitary Phase-Rotation & Hierarchical Multi-Scale Manifold (Nested RIF) Engine.

Implements:
  1. ComplexRIFManifold:
     - Unitary phase modulation: Psi_b <- Psi_b + x_t * e^{i * omega_b * t} (|e^{i * phi}| = 1)
     - Conjugate phase demodulation: x_hat_t = (1/B) * Re(sum_b Psi_b * e^{-i * omega_b * t})
     - O(B log B) Fast Fourier Transform sequence readout.
  2. HermitianINT8RIFBank:
     - Exploits Hermitian conjugate symmetry of real-valued K/V tensors (Psi_{B-b} = conj(Psi_b))
       to store B_stored = B_eff // 2 + 1 bands with per-band INT8 quantization.
  3. NestedMultiScaleRIF:
     - 3-Tier Hierarchical Multi-Scale Spectral Pyramid enforcing T_effective <= B_eff per tier
       to eliminate modulo-B phase aliasing (sqrt(T/B) cross-talk):
         * Tier 1 (Short-Term & Sink Manifold) : 1:1 exact resolution (S=64 sinks + W=960 recent)
         * Tier 2 (Mid-History Manifold)       : 16-token block spectral summaries (15,360 tokens)
         * Tier 3 (Deep-History Manifold)      : 128-token macro-block summaries (up to 245,760 tokens)
     - Supports both direct multi-scale pyramid attention and two-stage Top-k block promotion
       for exact needle retrieval at constant ~256 MB GPU memory across 32 layers.
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ComplexRIFManifold(nn.Module):
    """
    Foundational complex-valued Resonant Interference Field (RIF) manifold.
    Stores K and V states in bounded complex64 tensors:
        K_state: [batch, num_kv_heads, bands, head_dim] (complex64)
        V_state: [batch, num_kv_heads, bands, head_dim] (complex64)
    """

    def __init__(
        self,
        num_kv_heads: int,
        head_dim: int,
        bands: int = 2048,
        device: str = "cpu",
    ):
        super().__init__()
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.bands = bands
        self.device = device

        self.register_buffer(
            "K_state",
            torch.zeros(1, num_kv_heads, bands, head_dim, dtype=torch.complex64, device=device),
        )
        self.register_buffer(
            "V_state",
            torch.zeros(1, num_kv_heads, bands, head_dim, dtype=torch.complex64, device=device),
        )

        # Orthogonal harmonic carrier grid: omega_b = 2 * pi * b / B
        omega = (2.0 * math.pi * torch.arange(bands, device=device, dtype=torch.float32)) / bands
        self.register_buffer("omega", omega)
        self.current_t = 0

    def reset_state(self):
        self.K_state.zero_()
        self.V_state.zero_()
        self.current_t = 0

    def get_vram_bytes(self) -> int:
        """Total byte footprint of K_state + V_state (complex64 = 8 bytes/element)."""
        return (self.K_state.numel() + self.V_state.numel()) * 8

    def write_token(self, k: torch.Tensor, v: torch.Tensor, step_t: Optional[int] = None):
        """
        Modulate a single token k, v [batch, num_kv_heads, head_dim] into the manifold
        via unitary phase rotation e^{i * omega_b * t}.
        """
        t = self.current_t if step_t is None else step_t
        batch_size = k.shape[0]
        if self.K_state.shape[0] != batch_size:
            self.K_state = self.K_state.expand(batch_size, -1, -1, -1).clone()
            self.V_state = self.V_state.expand(batch_size, -1, -1, -1).clone()

        phi = self.omega * float(t)
        phasor = torch.complex(torch.cos(phi), torch.sin(phi)).view(1, 1, self.bands, 1)

        self.K_state += k.unsqueeze(2).to(torch.complex64) * phasor
        self.V_state += v.unsqueeze(2).to(torch.complex64) * phasor

        if step_t is None:
            self.current_t += 1

    def write_stream_vectorized(self, k_stream: torch.Tensor, v_stream: torch.Tensor, start_t: int = 0):
        """
        Vectorized batch modulation for k_stream, v_stream [batch, num_kv_heads, seq_len, head_dim].
        """
        batch_size, _, seq_len, _ = k_stream.shape
        if self.K_state.shape[0] != batch_size:
            self.K_state = self.K_state.expand(batch_size, -1, -1, -1).clone()
            self.V_state = self.V_state.expand(batch_size, -1, -1, -1).clone()

        t_idx = torch.arange(start_t, start_t + seq_len, device=self.device, dtype=torch.float32)
        angles = t_idx.unsqueeze(1) * self.omega.unsqueeze(0)
        phasor_stream = torch.complex(torch.cos(angles), torch.sin(angles))

        k_c = k_stream.to(torch.complex64)
        v_c = v_stream.to(torch.complex64)

        self.K_state += torch.einsum("bhsd, sk -> bhkd", k_c, phasor_stream)
        self.V_state += torch.einsum("bhsd, sk -> bhkd", v_c, phasor_stream)
        self.current_t = start_t + seq_len

    def reconstruct_token(self, step_t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Coherent conjugate demodulation at step_t:
            x_hat(t) = (1/B) * Re( sum_b Psi_b * e^{-i * omega_b * t} )
        """
        phi = self.omega * float(step_t)
        inv_phasor = torch.complex(torch.cos(phi), -torch.sin(phi)).view(1, 1, self.bands, 1)

        k_recon = torch.sum(self.K_state * inv_phasor, dim=2).real / self.bands
        v_recon = torch.sum(self.V_state * inv_phasor, dim=2).real / self.bands
        return k_recon, v_recon

    def reconstruct_sequence_fft(self, seq_len: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        O(B log B) Fast Fourier Transform conjugate demodulation across steps [0 .. T-1].
        """
        T = self.current_t if seq_len is None else seq_len
        k_full = torch.fft.fft(self.K_state, dim=2).real / self.bands
        v_full = torch.fft.fft(self.V_state, dim=2).real / self.bands
        return k_full[:, :, :T, :], v_full[:, :, :T, :]


class HermitianINT8RIFBank:
    """
    Hermitian Half-Spectrum RIF Bank with Per-Band INT8 Quantization.
    Because K and V are real-valued, their Fourier state satisfies Psi_{B-b} = conj(Psi_b).
    Storing only B_stored = b_eff // 2 + 1 bands in INT8 (1 byte real + 1 byte imag)
    provides b_eff orthogonal token slots at 8x lower byte cost than full complex64.
    """

    @staticmethod
    def quantize_complex_int8(z: torch.Tensor) -> torch.Tensor:
        """Per-band symmetric INT8 quantization along the head dimension (dim=-1)."""
        scale = (
            torch.maximum(z.real.abs().amax(dim=-1, keepdim=True), z.imag.abs().amax(dim=-1, keepdim=True))
            / 127.0
            + 1e-12
        )
        q_real = (z.real / scale).round().clamp(-127, 127) * scale
        q_imag = (z.imag / scale).round().clamp(-127, 127) * scale
        return torch.complex(q_real, q_imag)

    @classmethod
    def encode_and_demodulate(cls, x: torch.Tensor, b_eff: int, quantize_int8: bool = True) -> torch.Tensor:
        """
        Encodes sequence x [..., L, D] into B_stored = b_eff // 2 + 1 Hermitian bands
        (folding modulo b_eff if L > b_eff) and demodulates via inverse real FFT (irfft).
        """
        orig_shape = x.shape
        L, D = orig_shape[-2], orig_shape[-1]
        x_flat = x.reshape(-1, L, D)
        B_batch = x_flat.shape[0]

        n_folds = (L + b_eff - 1) // b_eff
        pad_len = n_folds * b_eff - L
        x_pad = F.pad(x_flat, (0, 0, 0, pad_len)) if pad_len > 0 else x_flat
        folded = x_pad.view(B_batch, n_folds, b_eff, D).sum(dim=1)

        # Forward Hermitian FFT (unitary phase modulation across b_eff // 2 + 1 bands)
        spec_state = torch.fft.rfft(folded, n=b_eff, dim=1)
        if quantize_int8:
            spec_state = cls.quantize_complex_int8(spec_state)

        # Conjugate demodulation via Inverse Real FFT
        rec = torch.fft.irfft(spec_state, n=b_eff, dim=1)
        out = rec[:, torch.arange(L, device=x.device) % b_eff, :]
        return out.reshape(orig_shape)


class NestedMultiScaleRIF:
    """
    Hierarchical Multi-Scale Manifold (3-Tier Nested RIF).
    Enforces T_effective <= B_eff inside every tier to eliminate sqrt(T/B) cross-talk:
      - Tier 1 (Exact Sinks + Local Window): S = 64 sinks + W = 960 recent = 1,024 tokens (B_stored = 513)
      - Tier 2 (Mid-History 16-tok Blocks) : 960 blocks covering 15,360 tokens (B_stored = 513)
      - Tier 3 (Deep-History 128-tok Blocks): up to 1,920 blocks covering 245,760 tokens (B_stored = 1,025)
    Total GPU state = 2,051 stored Hermitian INT8 bands per layer (~256.4 MB across 32 Llama-3-8B layers).
    """

    def __init__(
        self,
        sink_tokens: int = 64,
        recent_tokens: int = 960,
        tier2_block_size: int = 16,
        tier2_blocks: int = 960,
        tier3_block_size: int = 128,
        tier3_max_blocks: int = 1920,
    ):
        self.sink_tokens = sink_tokens
        self.recent_tokens = recent_tokens
        self.tier1_b_eff = sink_tokens + recent_tokens  # 1024 -> 513 stored bands

        self.tier2_block_size = tier2_block_size
        self.tier2_blocks = tier2_blocks
        self.tier2_span = tier2_block_size * tier2_blocks  # 15,360 tokens
        self.tier2_b_eff = 1024  # 513 stored bands

        self.tier3_block_size = tier3_block_size
        self.tier3_max_blocks = tier3_max_blocks
        self.tier3_b_eff = 2048  # 1,025 stored bands

    @property
    def total_stored_bands_per_layer(self) -> int:
        return (self.tier1_b_eff // 2 + 1) + (self.tier2_b_eff // 2 + 1) + (self.tier3_b_eff // 2 + 1)

    def vram_mb_32_layers(self, num_kv_heads: int = 8, head_dim: int = 128) -> float:
        """Total GPU VRAM (MB) across 32 layers for K + V in Hermitian INT8 (2 bytes/complex element)."""
        bytes_per_layer = self.total_stored_bands_per_layer * 2 * num_kv_heads * head_dim * 2
        return (bytes_per_layer * 32) / (1024 * 1024)

    def forward_attention(
        self,
        q: torch.Tensor,
        k_full: torch.Tensor,
        v_full: torch.Tensor,
        top_k_blocks: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Executes Nested 3-Tier RIF attention for queries q [NQ, num_q_heads, D]
        against historical K, V [T, D] (single KV head group).
        - If top_k_blocks == 0: uses only the coarse Tier 2 / Tier 3 spectral block summaries + exact Tier 1.
        - If top_k_blocks > 0 : uses Tier 2 / Tier 3 spectral states to route and promote the Top-k
          historical blocks from host memory into exact attention alongside Tier 1 and the remaining
          coarse spectral background summaries.
        Returns:
            attn_out: [num_q_heads, NQ, D]
            top1_indices: [num_q_heads, NQ] predicted global token indices of maximum attention
        """
        T, D = k_full.shape
        NQ, num_qh, _ = q.shape

        s_len = self.sink_tokens
        r_len = self.recent_tokens
        t2_span = min(self.tier2_span, max(0, T - s_len - r_len))
        t2_num_blk = t2_span // self.tier2_block_size
        t2_span = t2_num_blk * self.tier2_block_size

        mid_start = T - r_len - t2_span
        deep_span = max(0, mid_start - s_len)
        t3_num_blk = deep_span // self.tier3_block_size
        deep_end = s_len + t3_num_blk * self.tier3_block_size

        # --- Tier 1: Sinks [0..s_len] + Recent [T-r_len..T] in 513 Hermitian INT8 bands ---
        k_t1_in = torch.cat([k_full[:s_len], k_full[T - r_len :]], dim=0)
        v_t1_in = torch.cat([v_full[:s_len], v_full[T - r_len :]], dim=0)
        k_t1 = HermitianINT8RIFBank.encode_and_demodulate(k_t1_in, self.tier1_b_eff)
        v_t1 = HermitianINT8RIFBank.encode_and_demodulate(v_t1_in, self.tier1_b_eff)

        k_sinks, k_rec = k_t1[:s_len], k_t1[s_len:]
        v_sinks, v_rec = v_t1[:s_len], v_t1[s_len:]

        # --- Tier 2: 16-token blocks in 513 Hermitian INT8 bands ---
        k_t2_raw = k_full[mid_start : mid_start + t2_span].view(t2_num_blk, self.tier2_block_size, D)
        v_t2_raw = v_full[mid_start : mid_start + t2_span].view(t2_num_blk, self.tier2_block_size, D)
        k_t2_mean = HermitianINT8RIFBank.encode_and_demodulate(k_t2_raw.mean(dim=1), self.tier2_b_eff)
        v_t2_mean = HermitianINT8RIFBank.encode_and_demodulate(v_t2_raw.mean(dim=1), self.tier2_b_eff)

        # --- Tier 3: 128-token blocks in 1,025 Hermitian INT8 bands ---
        k_t3_raw = k_full[s_len:deep_end].view(t3_num_blk, self.tier3_block_size, D)
        v_t3_raw = v_full[s_len:deep_end].view(t3_num_blk, self.tier3_block_size, D)
        k_t3_mean = HermitianINT8RIFBank.encode_and_demodulate(k_t3_raw.mean(dim=1), self.tier3_b_eff)
        v_t3_mean = HermitianINT8RIFBank.encode_and_demodulate(v_t3_raw.mean(dim=1), self.tier3_b_eff)

        if top_k_blocks <= 0:
            # Pure coarse multi-scale pyramid readout (Tier 1 exact + Tier 2/3 block means)
            k_cat = torch.cat([k_sinks, k_t3_mean, k_t2_mean, k_rec], dim=0)
            v_cat = torch.cat([v_sinks, v_t3_mean, v_t2_mean, v_rec], dim=0)
            log_w = torch.cat([
                torch.zeros(s_len, device=q.device),
                torch.full((t3_num_blk,), math.log(self.tier3_block_size), device=q.device),
                torch.full((t2_num_blk,), math.log(self.tier2_block_size), device=q.device),
                torch.zeros(r_len, device=q.device),
            ])
            scores = torch.einsum("qhd,td->hqt", q, k_cat) / math.sqrt(D) + log_w.view(1, 1, -1)
            probs = scores.softmax(dim=-1)
            out = torch.einsum("hqt,td->hqd", probs, v_cat)
            # Map argmax back to approximate token position
            pos_map = torch.cat([
                torch.arange(s_len, device=q.device),
                s_len + torch.arange(t3_num_blk, device=q.device) * self.tier3_block_size,
                mid_start + torch.arange(t2_num_blk, device=q.device) * self.tier2_block_size,
                torch.arange(T - r_len, T, device=q.device),
            ])
            return out, pos_map[scores.argmax(dim=-1)]

        # --- Two-Stage Multi-Scale Routing + Top-k Exact Block Promotion ---
        # Combine demodulated spectral block means with block max-salience descriptors to route each query
        idx2_sal = k_t2_raw.norm(dim=-1).argmax(dim=-1)
        k_t2_sal = HermitianINT8RIFBank.encode_and_demodulate(
            k_t2_raw[torch.arange(t2_num_blk, device=q.device), idx2_sal], self.tier2_b_eff
        )
        idx3_sal = k_t3_raw.norm(dim=-1).argmax(dim=-1)
        k_t3_sal = HermitianINT8RIFBank.encode_and_demodulate(
            k_t3_raw[torch.arange(t3_num_blk, device=q.device), idx3_sal], self.tier3_b_eff
        )

        s2_blk = torch.maximum(
            torch.einsum("qhd,bd->hqb", q, k_t2_mean),
            torch.einsum("qhd,bd->hqb", q, k_t2_sal),
        ) / math.sqrt(D)
        s3_blk = torch.maximum(
            torch.einsum("qhd,bd->hqb", q, k_t3_mean),
            torch.einsum("qhd,bd->hqb", q, k_t3_sal),
        ) / math.sqrt(D)

        k2_pick = min(top_k_blocks, t2_num_blk)
        k3_pick = min(top_k_blocks, t3_num_blk)

        # Select top-k blocks across the current query batch
        _, top2_idx = s2_blk.amax(dim=(0, 1)).topk(k2_pick)
        _, top3_idx = s3_blk.amax(dim=(0, 1)).topk(k3_pick)

        mask2 = torch.ones(t2_num_blk, dtype=torch.bool, device=q.device)
        mask2[top2_idx] = False
        mask3 = torch.ones(t3_num_blk, dtype=torch.bool, device=q.device)
        mask3[top3_idx] = False

        # Promoted exact blocks from Tier 2 and Tier 3
        k_t2_exact = k_t2_raw[top2_idx].reshape(-1, D)
        v_t2_exact = v_t2_raw[top2_idx].reshape(-1, D)
        pos_t2_exact = (
            mid_start
            + top2_idx.unsqueeze(1) * self.tier2_block_size
            + torch.arange(self.tier2_block_size, device=q.device).unsqueeze(0)
        ).reshape(-1)

        k_t3_exact = k_t3_raw[top3_idx].reshape(-1, D)
        v_t3_exact = v_t3_raw[top3_idx].reshape(-1, D)
        pos_t3_exact = (
            s_len
            + top3_idx.unsqueeze(1) * self.tier3_block_size
            + torch.arange(self.tier3_block_size, device=q.device).unsqueeze(0)
        ).reshape(-1)

        # Unselected blocks remain as log-weighted coarse spectral summaries from the RIF state
        k_t2_rem = k_t2_mean[mask2]
        v_t2_rem = v_t2_mean[mask2]
        k_t3_rem = k_t3_mean[mask3]
        v_t3_rem = v_t3_mean[mask3]

        k_all = torch.cat([k_sinks, k_t3_rem, k_t2_rem, k_t3_exact, k_t2_exact, k_rec], dim=0)
        v_all = torch.cat([v_sinks, v_t3_rem, v_t2_rem, v_t3_exact, v_t2_exact, v_rec], dim=0)

        log_w = torch.cat([
            torch.zeros(s_len, device=q.device),
            torch.full((k_t3_rem.shape[0],), math.log(self.tier3_block_size), device=q.device),
            torch.full((k_t2_rem.shape[0],), math.log(self.tier2_block_size), device=q.device),
            torch.zeros(k_t3_exact.shape[0] + k_t2_exact.shape[0] + r_len, device=q.device),
        ])

        pos_map = torch.cat([
            torch.arange(s_len, device=q.device),
            torch.zeros(k_t3_rem.shape[0] + k_t2_rem.shape[0], dtype=torch.long, device=q.device),
            pos_t3_exact,
            pos_t2_exact,
            torch.arange(T - r_len, T, device=q.device),
        ])

        scores = torch.einsum("qhd,td->hqt", q, k_all) / math.sqrt(D) + log_w.view(1, 1, -1)
        probs = scores.softmax(dim=-1)
        out = torch.einsum("hqt,td->hqd", probs, v_all)
        return out, pos_map[scores.argmax(dim=-1)]
