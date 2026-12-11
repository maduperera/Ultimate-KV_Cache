"""B2 spectral block index: an incremental, per-KV-head low-frequency spectral state of the cached (post-RoPE) keys.

Convention (identical to token_filter() in routing_matched_filter.py, which is the reference):
    S[f]   = sum_t k_t * exp(-2*pi*i*f*t / Tmax),   f = 0..M-1          (== rfft(K, dim=token)[:M])
    A[f]   = sum_d S[f, d] * q[d]                                       (no conjugate: q is real)
    ell[t] = irfft(A zero-padded to Tmax//2+1 bins, n=Tmax)[t]           (low-pass filtered q.k_t)
    score(unit u) = max over the unit's tokens of ell ; GQA group rule = max over the query heads sharing the KV head.
M = (Tmax // 2 + 1) // rho  (rho = 16 or 8 ...), exactly as `full_bins // rho` in the reference.
The state is held in float32 (real + imaginary parts) so that tokens can be appended one block at a time; an optional INT8
view (per-band scale, same quantiser as the reference) can be used for scoring (`quant=True`).
"""
import math
import torch


PHASE_CACHE = None            # dict while a prefill conversion runs (see start_phase_cache), else None


def start_phase_cache():
    global PHASE_CACHE
    PHASE_CACHE = {}


def stop_phase_cache():
    global PHASE_CACHE
    PHASE_CACHE = None


def quant_ri(Sr, Si):
    """per-band symmetric INT8 round trip of a complex state (matches quant_ri() in routing_matched_filter.py)"""
    sc = torch.maximum(Sr.abs().amax(-1, keepdim=True), Si.abs().amax(-1, keepdim=True)) / 127.0 + 1e-12
    return (Sr / sc).round().clamp(-127, 127) * sc, (Si / sc).round().clamp(-127, 127) * sc


class SpectralIndex:
    def __init__(self, n_kv, D, Tmax, rho=16, unit=128, device="cpu", quant=False, add_chunk=1024):
        assert Tmax % unit == 0, "Tmax must be a multiple of the routing unit"
        self.n_kv, self.D, self.T, self.rho, self.unit = n_kv, D, Tmax, rho, unit
        self.M = max(2, (Tmax // 2 + 1) // rho)
        self.device, self.quant, self.add_chunk = device, quant, add_chunk
        self.Sr = torch.zeros(n_kv, self.M, D, dtype=torch.float32, device=device)
        self.Si = torch.zeros_like(self.Sr)
        self.f = torch.arange(self.M, dtype=torch.int64, device=device)
        self._q = None                                    # cached INT8 view, invalidated by add()

    # ---- bookkeeping -----------------------------------------------------------------------------------------------
    def state_bytes(self, int8=True):
        """bytes of the state per KV head-layer: int8 complex (2*D bytes + 4 B scale per band) or the fp32 working copy"""
        per_band = (2 * self.D + 4) if int8 else 8 * self.D
        return self.n_kv * self.M * per_band

    # ---- update ----------------------------------------------------------------------------------------------------
    def phases(self, start, n):
        """exp(-2 pi i f t / T) for t in [start, start+n): the angle is reduced mod T in exact int64 arithmetic first
        (so float32 is accurate even at f*t ~ 1e8). Shared by all layers while PHASE_CACHE is active (prefill conversion)."""
        key = (self.T, self.M, start, n, str(self.device))
        if PHASE_CACHE is not None and key in PHASE_CACHE:
            return PHASE_CACHE[key]
        t = torch.arange(start, start + n, dtype=torch.int64, device=self.device)
        ang = ((self.f[None, :] * t[:, None]) % self.T).float() * (2.0 * math.pi / self.T)
        out = torch.cos(ang), -torch.sin(ang)                              # real, imag of exp(-i ang)  : [n, M]
        if PHASE_CACHE is not None:
            PHASE_CACHE[key] = out
        return out

    def add(self, K, start):
        """K: [n_kv, n, D] post-RoPE keys at absolute positions start..start+n-1 (must be < Tmax)"""
        n = K.shape[1]
        assert start + n <= self.T, "index capacity (Tmax) exceeded"
        K = K.float()
        for s in range(0, n, self.add_chunk):
            e = min(n, s + self.add_chunk)
            pr, pi = self.phases(start + s, e - s)
            self.Sr += torch.einsum("tm,htd->hmd", pr, K[:, s:e])
            self.Si += torch.einsum("tm,htd->hmd", pi, K[:, s:e])
        self._q = None

    # ---- scoring ---------------------------------------------------------------------------------------------------
    def _state(self):
        if not self.quant:
            return self.Sr, self.Si
        if self._q is None:
            self._q = quant_ri(self.Sr, self.Si)
        return self._q

    def logits(self, q):
        """q: [n_kv*G, D] post-RoPE query heads (head i uses KV head i // G) -> low-pass logit sequence [n_kv*G, Tmax]"""
        H, D = q.shape
        G = H // self.n_kv
        Sr, Si = self._state()
        qg = q.float().view(self.n_kv, G, D)
        Ar = torch.einsum("hmd,hgd->hgm", Sr, qg).reshape(H, self.M)
        Ai = torch.einsum("hmd,hgd->hgm", Si, qg).reshape(H, self.M)
        full = torch.zeros(H, self.T // 2 + 1, dtype=torch.complex64, device=q.device)
        full[:, : self.M] = torch.complex(Ar, Ai)
        return torch.fft.irfft(full, n=self.T, dim=1)

    def unit_scores(self, q):
        """-> [n_kv, Tmax // unit]: block-max of the demodulated logits, max over the GQA group (== reference token_filter)"""
        ell = self.logits(q)
        G = q.shape[0] // self.n_kv
        return ell.view(self.n_kv, G, self.T // self.unit, self.unit).amax(-1).amax(1)

