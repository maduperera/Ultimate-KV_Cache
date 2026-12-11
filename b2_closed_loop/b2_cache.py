"""B2 tiered KV cache: exact K/V blocks in (pinned) host RAM, a small GPU-resident working set, and a routing policy.

Memory tiers per layer (batch size 1):
  host  : ALL completed 128-token blocks of exact K and V        host_k/host_v [n_kv, NB, block, D]   (pinned if CUDA)
  GPU   : sink  = the first `sink` tokens (exact)                 sink_k/sink_v [n_kv, sink, D]
          tail  = the most recent tokens not yet evicted (exact)  tail_k/tail_v [n_kv, cap, D], always >= `window` tokens
          index = router state (policy dependent; see below)
Each decode step the policy scores the routable units in [sink, T - tail) with the current post-RoPE query, the top-K units are
copied host -> GPU, and exact softmax attention runs over sink + selected + tail.
Policies:  dense (plain HF cache) | b2 (spectral carriers) | quest (min/max page bounds) | exact_topk (oracle q.k, needs all keys on GPU)
           | meansal (old mean / max-norm key router) | window (sink + tail only).
`topk` is counted in routing units of `unit` tokens (default 128), so the promoted-token budget is topk * unit.
"""
import time
import torch
from dataclasses import dataclass, field
from transformers import DynamicCache
from b2_index import SpectralIndex, start_phase_cache, stop_phase_cache


@dataclass
class B2Config:
    policy: str = "b2"
    topk: int = 16
    unit: int = 128          # routing / fetch granularity (tokens); must divide `block`
    block: int = 128         # host eviction granularity
    sink: int = 128          # multiple of `block`
    window: int = 1024
    rho: int = 16            # spectral band fraction 1/rho
    tmax: int = 0            # index capacity (prompt + generated tokens), set by the caller
    quant: bool = False      # INT8 view of the spectral state for scoring
    dense_bypass_tokens: int = 32768   # b2_3tier only: prompt tokens <= this -> plain dense attention on GPU
    gpu_cache_blocks: int = 64         # b2_3tier only: GPU hot-block LRU slots per (layer, KV head); raised to topk if smaller


STORE_CLASSES = {}           # policy name -> LayerStore subclass (b2_3tier registers itself here)


class NeedleTracker:
    """records, per routed step, whether the selected units contain the ground-truth needle block(s). Diagnostic only (no effect on decoding)."""
    def __init__(self, needles):
        import numpy as np
        self.np, self.needles = np, {k: np.asarray(v) for k, v in needles.items()}
        self.cover = {k: 0.0 for k in self.needles}; self.anyh = {k: 0.0 for k in self.needles}; self.n = 0

    def record(self, selc):
        """selc: [n_kv, k] selected unit ids (numpy)"""
        for k, b in self.needles.items():
            m = self.np.isin(selc, b).any(1)
            self.cover[k] += float(m.mean()); self.anyh[k] += float(m.any())
        self.n += 1

    def summary(self):
        if not self.n:
            return {}
        return dict(needle_cover_heads=sum(self.cover.values()) / len(self.cover) / self.n,      # mean over needles, layers, steps, KV heads
                    needle_cover_anyhead=sum(self.anyh.values()) / len(self.anyh) / self.n)       # >=1 KV head of the layer fetched the needle block


class StageTimer:
    """cuda.synchronize-guarded wall timers; disabled by default (zero overhead)"""
    def __init__(self, enabled=False, cuda=False):
        self.enabled, self.cuda, self.t, self.n = enabled, cuda, {}, {}

    def __call__(self, name):
        return _Section(self, name)

    def reset(self):
        self.t, self.n = {}, {}


class _Section:
    def __init__(self, timer, name):
        self.timer, self.name = timer, name

    def __enter__(self):
        if self.timer.enabled:
            if self.timer.cuda:
                torch.cuda.synchronize()
            self.t0 = time.perf_counter()

    def __exit__(self, *a):
        tm = self.timer
        if tm.enabled:
            if tm.cuda:
                torch.cuda.synchronize()
            tm.t[self.name] = tm.t.get(self.name, 0.0) + time.perf_counter() - self.t0
            tm.n[self.name] = tm.n.get(self.name, 0) + 1


class LayerStore:
    def __init__(self, cfg, n_kv, D, dtype, device):
        self.cfg, self.n_kv, self.D, self.dtype, self.device = cfg, n_kv, D, dtype, device
        NB = cfg.tmax // cfg.block
        pin = torch.cuda.is_available() and torch.device(device).type == "cuda"
        try:
            self.host_k = torch.zeros(n_kv, NB, cfg.block, D, dtype=dtype, pin_memory=pin)
            self.host_v = torch.zeros_like(self.host_k)
        except RuntimeError:                                            # pinned allocation refused -> pageable (slower, still exact)
            pin = False
            self.host_k = torch.zeros(n_kv, NB, cfg.block, D, dtype=dtype)
            self.host_v = torch.zeros_like(self.host_k)
        self.pinned = pin
        self.stage_k = self.stage_v = None                              # pinned staging for the per-step gather (allocated lazily)
        self.nh = 0                                                    # completed blocks in host
        self.tracker = None
        self.sink_k = torch.zeros(n_kv, 0, D, dtype=dtype, device=device)
        self.sink_v = torch.zeros_like(self.sink_k)
        cap = cfg.window + 2 * cfg.block + 8
        self.tail_k = torch.zeros(n_kv, cap, D, dtype=dtype, device=device)
        self.tail_v = torch.zeros_like(self.tail_k)
        self.tl = 0                                                    # tail length
        U = cfg.tmax // cfg.unit
        p = cfg.policy
        if p == "quest":
            self.mn = torch.zeros(n_kv, U, D, dtype=dtype, device=device); self.mx = torch.zeros_like(self.mn)
        if p == "meansal":
            self.mean = torch.zeros(n_kv, U, D, dtype=dtype, device=device); self.sal = torch.zeros_like(self.mean)
        if p == "exact_topk":
            self.allk = torch.zeros(n_kv, cfg.tmax, D, dtype=dtype, device=device)
        if p == "b2":
            self.index = SpectralIndex(n_kv, D, cfg.tmax, rho=cfg.rho, unit=cfg.unit, device=device, quant=cfg.quant)

    @property
    def total(self):
        return self.nh * self.cfg.block + self.tl

    # ---- host eviction ---------------------------------------------------------------------------------------------
    def evict(self, K, V, j0):
        """K, V: [n_kv, nblk*block, D] exact keys/values of blocks j0 .. j0+nblk-1 (leaving the GPU working set)"""
        c, n = self.cfg, K.shape[1]
        nblk = n // c.block
        self.host_k[:, j0:j0 + nblk] = K.view(self.n_kv, nblk, c.block, self.D).to("cpu")
        self.host_v[:, j0:j0 + nblk] = V.view(self.n_kv, nblk, c.block, self.D).to("cpu")
        start = j0 * c.block
        sink_have = self.sink_k.shape[1]
        if sink_have < c.sink:                                         # sink fills from the first evicted blocks
            take = min(c.sink - sink_have, n)
            self.sink_k = torch.cat([self.sink_k, K[:, :take]], 1)
            self.sink_v = torch.cat([self.sink_v, V[:, :take]], 1)
        u0, nu = start // c.unit, n // c.unit
        if c.policy == "quest":
            kk = K.view(self.n_kv, nu, c.unit, self.D)
            self.mn[:, u0:u0 + nu], self.mx[:, u0:u0 + nu] = kk.amin(2), kk.amax(2)
        elif c.policy == "meansal":
            kk = K.view(self.n_kv, nu, c.unit, self.D)
            self.mean[:, u0:u0 + nu] = kk.float().mean(2).to(self.dtype)
            am = kk.float().norm(dim=-1).argmax(-1)
            self.sal[:, u0:u0 + nu] = torch.gather(kk, 2, am[..., None, None].expand(-1, -1, 1, self.D))[:, :, 0]
        elif c.policy == "exact_topk":
            self.allk[:, start:start + n] = K
        elif c.policy == "b2":
            self.index.add(K, start)
        self.nh += nblk

    def finalize_prefill(self, K, V):
        """K, V: [n_kv, T, D] dense prefill cache of this layer"""
        c, T = self.cfg, K.shape[1]
        nfull = max(0, (T - c.window) // c.block)
        if nfull:
            self.evict(K[:, :nfull * c.block], V[:, :nfull * c.block], 0)
        r = T - nfull * c.block
        self.tail_k[:, :r], self.tail_v[:, :r] = K[:, nfull * c.block:], V[:, nfull * c.block:]
        self.tl = r

    def append(self, k, v):
        """k, v: [n_kv, 1, D] the new token (post-RoPE key)"""
        c = self.cfg
        self.tail_k[:, self.tl:self.tl + 1], self.tail_v[:, self.tl:self.tl + 1] = k, v
        self.tl += 1
        if self.tl >= c.window + c.block:                              # oldest block leaves the GPU working set
            K, V = self.tail_k[:, :c.block].clone(), self.tail_v[:, :c.block].clone()
            self.tail_k[:, :self.tl - c.block] = self.tail_k[:, c.block:self.tl].clone()
            self.tail_v[:, :self.tl - c.block] = self.tail_v[:, c.block:self.tl].clone()
            self.tl -= c.block
            self.evict(K, V, self.nh)

    # ---- routing -----------------------------------------------------------------------------------------------------
    def unit_range(self):
        c = self.cfg
        return c.sink // c.unit, self.nh * c.block // c.unit            # routable unit ids [lo, hi)

    def scores(self, q, timer):
        """q: [n_kv*G, D] -> [n_kv, U_routable] scores for units lo..hi-1"""
        c = self.cfg
        lo, hi = self.unit_range()
        G = q.shape[0] // self.n_kv
        qg = q.view(self.n_kv, G, self.D)
        with timer("score"):
            if c.policy == "b2":
                s = self.index.unit_scores(q)[:, lo:hi]
            elif c.policy == "quest":
                mn, mx = self.mn[:, lo:hi].float(), self.mx[:, lo:hi].float()
                s = torch.maximum(qg.float()[:, :, None, :] * mn[:, None], qg.float()[:, :, None, :] * mx[:, None]).sum(-1).amax(1)
            elif c.policy == "meansal":
                qf = qg.float()
                m = torch.einsum("hgd,hud->hgu", qf, self.mean[:, lo:hi].float())
                a = torch.einsum("hgd,hud->hgu", qf, self.sal[:, lo:hi].float())
                s = torch.maximum(m, a).amax(1)
            elif c.policy == "exact_topk":
                lg = torch.einsum("hgd,htd->hgt", qg.float(), self.allk[:, lo * c.unit:hi * c.unit].float())
                s = lg.view(self.n_kv, G, hi - lo, c.unit).amax(-1).amax(1)
            else:
                raise ValueError(c.policy)
        return s

    def attend(self, q, scaling, timer):
        """q: [n_kv*G, D]; returns [n_kv*G, D]. The new token is already in the tail."""
        c = self.cfg
        G = q.shape[0] // self.n_kv
        parts_k, parts_v = [self.sink_k], [self.sink_v]
        lo, hi = self.unit_range()
        if c.policy not in ("window", "dense") and hi > lo:
            k = min(c.topk, hi - lo)
            if k >= hi - lo:                                           # everything routable is promoted
                sel = torch.arange(lo, hi, device=q.device)[None].expand(self.n_kv, -1)
            else:
                s = self.scores(q, timer)
                with timer("topk"):
                    sel = s.topk(k, dim=1).indices.sort(1).values + lo
            with timer("transfer"):
                U = c.tmax // c.unit
                hk = self.host_k.view(self.n_kv, U, c.unit, self.D)
                hv = self.host_v.view(self.n_kv, U, c.unit, self.D)
                selc = sel.cpu()
                if self.tracker is not None:
                    self.tracker.record(selc.numpy())
                if self.stage_k is None or self.stage_k.shape[1] < k:
                    self.stage_k = torch.empty(self.n_kv, c.topk, c.unit, self.D, dtype=self.dtype, pin_memory=self.pinned)
                    self.stage_v = torch.empty_like(self.stage_k)
                for h in range(self.n_kv):                                # exact K/V blocks gathered from host RAM into pinned staging
                    torch.index_select(hk[h], 0, selc[h], out=self.stage_k[h, :k])
                    torch.index_select(hv[h], 0, selc[h], out=self.stage_v[h, :k])
                gk, gv = self.stage_k[:, :k], self.stage_v[:, :k]
                if q.device.type == "cuda":
                    gk, gv = gk.to(q.device, non_blocking=True), gv.to(q.device, non_blocking=True)
                parts_k.append(gk.reshape(self.n_kv, -1, self.D)); parts_v.append(gv.reshape(self.n_kv, -1, self.D))
        parts_k.append(self.tail_k[:, :self.tl]); parts_v.append(self.tail_v[:, :self.tl])
        with timer("attn"):
            Kc, Vc = torch.cat(parts_k, 1), torch.cat(parts_v, 1)
            qg = q.view(self.n_kv, G, self.D)
            lg = torch.einsum("hgd,hld->hgl", qg, Kc).float() * scaling
            p = torch.softmax(lg, dim=-1).to(Vc.dtype)
            out = torch.einsum("hgl,hld->hgd", p, Vc)
        return out.reshape(-1, self.D)

    # ---- accounting ------------------------------------------------------------------------------------------------
    def gpu_bytes(self):
        t = lambda *xs: sum(x.numel() * x.element_size() for x in xs)
        b = t(self.sink_k, self.sink_v, self.tail_k, self.tail_v)
        for n in ("mn", "mx", "mean", "sal", "allk"):
            if hasattr(self, n):
                b += t(getattr(self, n))
        if hasattr(self, "index"):
            b += self.index.Sr.numel() * 4 * 2
        return b

    def index_bytes(self):
        """routing metadata only (what the policy needs besides the exact working set)"""
        t = lambda x: x.numel() * x.element_size()
        if self.cfg.policy == "b2":
            return self.index.state_bytes(int8=True), self.index.state_bytes(int8=False)
        if self.cfg.policy == "quest":
            return t(self.mn) + t(self.mx), t(self.mn) + t(self.mx)
        if self.cfg.policy == "meansal":
            return t(self.mean) + t(self.sal), t(self.mean) + t(self.sal)
        if self.cfg.policy == "exact_topk":
            return t(self.allk), t(self.allk)
        return 0, 0

    def host_bytes(self):
        return (self.host_k.numel() + self.host_v.numel()) * self.host_k.element_size()


class B2Cache(DynamicCache):
    """Dense DynamicCache during (chunked) prefill; `finalize_prefill()` converts it to the tiered B2 store."""
    def __init__(self, config, b2cfg):
        super().__init__(config=config)
        self.b2 = b2cfg
        self.mode = "dense"
        self.stores = None
        self.tracker = None
        self.timer = StageTimer()
        dc = config.get_text_config(decoder=True)
        self.n_kv, self.D = dc.num_key_value_heads, getattr(dc, "head_dim", dc.hidden_size // dc.num_attention_heads)

    def finalize_prefill(self):
        if self.b2.policy == "dense":
            return
        cfg = self.b2
        assert cfg.tmax and cfg.tmax % cfg.block == 0 and cfg.block % cfg.unit == 0 and cfg.sink % cfg.block == 0
        self.stores = []
        start_phase_cache()
        for lay in self.layers:
            K, V = lay.keys[0], lay.values[0]                          # [n_kv, T, D]
            st = STORE_CLASSES.get(cfg.policy, LayerStore)(cfg, self.n_kv, self.D, K.dtype, K.device)
            st.tracker = self.tracker
            st.finalize_prefill(K, V)
            self.stores.append(st)
            lay.keys = torch.empty(0, dtype=K.dtype, device=K.device)  # free the dense GPU copy
            lay.values = torch.empty(0, dtype=K.dtype, device=K.device)
        stop_phase_cache()
        self.mode = "routed"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if self.mode == "dense":
            return super().update(key_states, value_states, layer_idx, cache_kwargs)
        assert key_states.shape[2] == 1 and key_states.shape[0] == 1, "routed decode supports batch 1, one token per step"
        self.stores[layer_idx].append(key_states[0], value_states[0])
        return key_states, value_states

    def get_seq_length(self, layer_idx=0):
        if self.mode == "dense":
            return super().get_seq_length(layer_idx)
        return self.stores[layer_idx].total

    def get_mask_sizes(self, cache_position, layer_idx):
        if self.mode == "dense":
            return super().get_mask_sizes(cache_position, layer_idx)
        return self.get_seq_length(layer_idx) + cache_position.shape[0], 0

    def attend(self, layer_idx, q, scaling):
        return self.stores[layer_idx].attend(q, scaling, self.timer)
