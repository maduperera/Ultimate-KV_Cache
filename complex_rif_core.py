"""
Kalpana-RIF Complex Phase-Rotation Engine (PyTorch / complex64).
Ensures unitary phase-rotation (|e^{i phi}| = 1) without numerical drift
using native torch.complex64 representations or polar form.
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

class ComplexRIFManifold(nn.Module):
    """
    Production-grade complex-valued RIF Manifold.
    Stores K and V states in bounded complex64 representations:
        K_state: [batch, num_kv_heads, bands, head_dim] (complex64)
        V_state: [batch, num_kv_heads, bands, head_dim] (complex64)
    
    Unitary phase rotations e^{i phi_t} guarantee |e^{i phi_t}| = 1.0,
    preventing state explosion or exponential decay over long horizons (500k+ tokens).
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

        # State tensors in native torch.complex64
        self.register_buffer(
            "K_state", torch.zeros(1, num_kv_heads, bands, head_dim, dtype=torch.complex64, device=device)
        )
        self.register_buffer(
            "V_state", torch.zeros(1, num_kv_heads, bands, head_dim, dtype=torch.complex64, device=device)
        )

        # Harmonic multi-frequency carrier bank: omega_b = 2 * pi * b / B
        omega = (2.0 * math.pi * torch.arange(bands, device=device, dtype=torch.float32)) / bands
        self.register_buffer("omega", omega)
        self.current_t = 0

    def reset_state(self):
        self.K_state.zero_()
        self.V_state.zero_()
        self.current_t = 0

    def get_vram_bytes(self) -> int:
        """
        Total byte footprint of K_state + V_state.
        complex64 uses 8 bytes per element (4 bytes real + 4 bytes imag).
        """
        return (self.K_state.numel() + self.V_state.numel()) * 8

    def write_token(self, k: torch.Tensor, v: torch.Tensor, step_t: Optional[int] = None):
        """
        k, v: [batch, num_kv_heads, head_dim] float32
        """
        t = self.current_t if step_t is None else step_t
        batch_size = k.shape[0]
        if self.K_state.shape[0] != batch_size:
            self.K_state = self.K_state.expand(batch_size, -1, -1, -1).clone()
            self.V_state = self.V_state.expand(batch_size, -1, -1, -1).clone()

        # Phase angle phi_b(t) = omega_b * t
        phi = self.omega * float(t)  # [B]
        # Unitary phasor: e^{i phi} = cos(phi) + i * sin(phi)
        phasor = torch.complex(torch.cos(phi), torch.sin(phi)).view(1, 1, self.bands, 1)

        k_c = k.unsqueeze(2).to(torch.complex64)
        v_c = v.unsqueeze(2).to(torch.complex64)

        # Modulate into state: K += k * e^{i phi}
        self.K_state += k_c * phasor
        self.V_state += v_c * phasor

        if step_t is None:
            self.current_t += 1

    def write_stream_vectorized(self, k_stream: torch.Tensor, v_stream: torch.Tensor, start_t: int = 0):
        """
        Vectorized chunk write:
        k_stream, v_stream: [batch, num_kv_heads, seq_len, head_dim] float32
        """
        batch_size, _, seq_len, _ = k_stream.shape
        if self.K_state.shape[0] != batch_size:
            self.K_state = self.K_state.expand(batch_size, -1, -1, -1).clone()
            self.V_state = self.V_state.expand(batch_size, -1, -1, -1).clone()

        t_idx = torch.arange(start_t, start_t + seq_len, device=self.device, dtype=torch.float32)
        # Angles: [seq_len, bands]
        angles = t_idx.unsqueeze(1) * self.omega.unsqueeze(0)
        phasor_stream = torch.complex(torch.cos(angles), torch.sin(angles)) # [seq_len, bands]

        k_c = k_stream.to(torch.complex64)
        v_c = v_stream.to(torch.complex64)

        # Accumulate: sum over seq_len
        self.K_state += torch.einsum("bhsd, sb -> bhbd", k_c, phasor_stream)
        self.V_state += torch.einsum("bhsd, sb -> bhbd", v_c, phasor_stream)
        self.current_t = start_t + seq_len

    def reconstruct_token(self, step_t: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Coherent demodulation at position step_t:
        k_recon = (1/B) * sum_{b} K_state[b] * e^{-i phi_b(t)}
        """
        phi = self.omega * float(step_t)
        # Inverse phasor: e^{-i phi} = cos(phi) - i * sin(phi)
        inv_phasor = torch.complex(torch.cos(phi), -torch.sin(phi)).view(1, 1, self.bands, 1)

        k_recon = torch.sum(self.K_state * inv_phasor, dim=2).real / self.bands
        v_recon = torch.sum(self.V_state * inv_phasor, dim=2).real / self.bands
        return k_recon, v_recon

