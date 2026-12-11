"""b2_3tier: B2 spectral routing + a GPU-resident hot-block LRU cache in front of the host-RAM block store.

  Tier 1A  dense pass-through : prompt tokens <= dense_bypass_tokens  -> plain dense GPU attention (handled in b2_attention.generate_from)
  Tier 1B  GPU hot-block cache : per (layer, KV head) `gpu_cache_blocks` slots of unit-sized exact K/V blocks, LRU eviction
  Tier 2   B2 spectral index   : on GPU, identical to the `b2` policy (same scores, same top-K selection)
  Tier 3   exact K/V blocks    : pinned host RAM, identical to every other routed policy

Selection is exactly the baseline `b2` selection; the only difference is HOW the selected exact blocks reach the GPU: cache hits are gathered on the GPU,
only misses cross PCIe. Because blocks are immutable once evicted to the host, a cached copy is never stale, so the attention inputs (and hence the
generated tokens) are bit-identical to baseline `b2` with the same K. The cache is sized max(gpu_cache_blocks, topk) so one step's selection always fits.
"""
from dataclasses import replace
import numpy as np
import torch
from b2_cache import LayerStore, STORE_CLASSES


class ThreeTierStore(LayerStore):
    def __init__(self, cfg, n_kv, D, dtype, device):
        super().__init__(replace(cfg, policy="b2"), n_kv, D, dtype, device)       # tiers 2+3 and scoring are the baseline b2 code
        c = self.cfg
        self.kmax = min(cfg.topk, cfg.tmax // cfg.unit)                           # largest selection that can ever occur
        self.S = max(cfg.gpu_cache_blocks, self.kmax)
        self.cache_k = torch.zeros(n_kv * self.S, c.unit, D, dtype=dtype, device=device)
        self.cache_v = torch.zeros_like(self.cache_k)
        self.slot_id = np.full((n_kv, self.S), -1, dtype=np.int64)               # unit id held by each slot (-1 = empty)
        self.slot_last = np.full((n_kv, self.S), -1, dtype=np.int64)             # LRU clock
        self.tick = 0
        self.hits = self.n_req = self.fetched = 0
        self.stage_k = self.stage_v = None
        self.head_off = (np.arange(n_kv, dtype=np.int64) * self.S)[:, None]

    def gpu_bytes(self):
        return super().gpu_bytes() + (self.cache_k.numel() + self.cache_v.numel()) * self.cache_k.element_size()

    # ---- LRU bookkeeping + miss fetch ------------------------------------------------------------------------------
    def _lookup(self, selc):
        """selc: [n_kv, k] int64 unit ids. Fetches the cache misses host->GPU, returns slots [n_kv, k] holding each selected unit."""
        c, H, S = self.cfg, self.n_kv, self.S
        ids, last = self.slot_id, self.slot_last
        eq = ids[:, :, None] == selc[:, None, :]                                 # [H, S, k]
        need_hit, hit_slot = eq.any(1), eq.any(2)
        slot_of = eq.argmax(1)                                                   # valid where need_hit
        miss = ~need_hit
        nmiss = int(miss.sum())
        if nmiss:
            key = np.where(hit_slot, np.iinfo(np.int64).max, last)               # slots needed this step are never evicted
            order = np.argsort(key, axis=1, kind="stable")                       # oldest (and empty) first
            rank = np.cumsum(miss, 1) - 1
            hs, js = np.nonzero(miss)
            slot_new = order[hs, rank[hs, js]]
            blocks = selc[hs, js]
            U = c.tmax // c.unit
            src = torch.from_numpy(hs * U + blocks)
            hk = self.host_k.view(H * U, c.unit, self.D)
            hv = self.host_v.view(H * U, c.unit, self.D)
            if self.stage_k is None:
                pin = self.pinned
                self.stage_k = torch.empty(H * self.kmax, c.unit, self.D, dtype=self.dtype, pin_memory=pin)
                self.stage_v = torch.empty_like(self.stage_k)
            torch.index_select(hk, 0, src, out=self.stage_k[:nmiss])             # exact blocks gathered from host RAM (misses only)
            torch.index_select(hv, 0, src, out=self.stage_v[:nmiss])
            dst = torch.from_numpy(hs * S + slot_new).to(self.device)
            dev = self.device
            self.cache_k.index_copy_(0, dst, self.stage_k[:nmiss].to(dev, non_blocking=True))
            self.cache_v.index_copy_(0, dst, self.stage_v[:nmiss].to(dev, non_blocking=True))
            slot_of[hs, js] = slot_new
            ids[hs, slot_new] = blocks
        self.tick += 1
        last[np.arange(H)[:, None], slot_of] = self.tick
        self.hits += int(need_hit.sum()); self.n_req += need_hit.size; self.fetched += nmiss
        return slot_of

    # ---- decode attention --------------------------------------------------------------------------------------------
    def attend(self, q, scaling, timer):
        c = self.cfg
        G = q.shape[0] // self.n_kv
        parts_k, parts_v = [self.sink_k], [self.sink_v]
        lo, hi = self.unit_range()
        if hi > lo:
            k = min(c.topk, hi - lo)
            if k >= hi - lo:
                sel = torch.arange(lo, hi, device=q.device)[None].expand(self.n_kv, -1)
            else:
                s = self.scores(q, timer)                                        # identical spectral scoring to baseline b2
                with timer("topk"):
                    sel = s.topk(k, dim=1).indices.sort(1).values + lo
            with timer("transfer"):                                              # PCIe: cache misses only (+ the selection readback)
                selc = sel.cpu().numpy().astype(np.int64)
                if self.tracker is not None:
                    self.tracker.record(selc)
                slots = self._lookup(selc)
            with timer("cache_gather"):                                          # hits and freshly fetched blocks gathered on the GPU
                idx = torch.from_numpy((self.head_off + slots).reshape(-1)).to(q.device)
                gk = self.cache_k.index_select(0, idx).view(self.n_kv, k * c.unit, self.D)
                gv = self.cache_v.index_select(0, idx).view(self.n_kv, k * c.unit, self.D)
            parts_k.append(gk); parts_v.append(gv)
        parts_k.append(self.tail_k[:, :self.tl]); parts_v.append(self.tail_v[:, :self.tl])
        with timer("attn"):
            Kc, Vc = torch.cat(parts_k, 1), torch.cat(parts_v, 1)
            qg = q.view(self.n_kv, G, self.D)
            lg = torch.einsum("hgd,hld->hgl", qg, Kc).float() * scaling
            p = torch.softmax(lg, dim=-1).to(Vc.dtype)
            out = torch.einsum("hgl,hld->hgd", p, Vc)
        return out.reshape(-1, self.D)


STORE_CLASSES["b2_3tier"] = ThreeTierStore
