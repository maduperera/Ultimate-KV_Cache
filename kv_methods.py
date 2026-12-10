"""
kv_methods.py - matched KV-cache methods for head_dim = 128 (one KV head, one layer at a time; CPU or GPU).

Every method is built from the exact (post-RoPE) prefix K/V of ONE kv head, [Tp, D], and answers
    attend(q4, ans_k, ans_v) -> (out [4, D], xfer_bytes)
for the 4 query heads sharing this KV head; ans_k/ans_v are the exact K/V of the tokens decoded so far.
Memory numbers are byte counts of the ACTUAL stored tensors (numel * element_size), never formulas.

Methods
  ExactKV      exact attention over the whole prefix (fp16-equivalent byte count)
  Int4Full     whole prefix packed 4-bit on the GPU (no retrieval)
  WindowInt4   sinks + recent window only, packed 4-bit (lower bound)
  QuestInt4    Quest pages: per-page channel min/max of K on GPU, page K/V on host (packed 4-bit), top-k fetched
  HierQuest    Quest min/max routing over the SAME 3-tier layout as nested RIF (tier2 16-token / tier3 128-token blocks)
  NestedRIF    3-tier pyramid; GPU summaries (block-mean K/V, salient K, exact window) stored as
               store="spectral": Hermitian-spectral INT8   |   store="plain": packed 4-bit (spectral ablation)
               raw blocks on host (packed 4-bit), top-k promoted per tier; unselected blocks keep coarse summaries
"""
import math
import torch

D = 128
GROUP = 32
SCALE = 1.0 / math.sqrt(D)
N_KV_HEADS, N_LAYERS = 8, 32
MiB = 1024 ** 2


def configure(n_kv_heads, n_layers):
    global N_KV_HEADS, N_LAYERS
    N_KV_HEADS, N_LAYERS = n_kv_heads, n_layers


def nbytes(*tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def total_gpu_bytes(m):
    """Whole-model GPU bytes: persistent state of every (layer, kv head) + ONE reusable fetch buffer."""
    return m.gpu_bytes() * N_KV_HEADS * N_LAYERS + m.buffer_bytes() * N_KV_HEADS


# ----------------------------------------------------------------------------- packed 4-bit
class Packed4:
    """Asymmetric 4-bit along the last dim (D), group 32, fp16 scale + zero per group, 2 nibbles per uint8.
    Per token per tensor: 64 B data + 8 B scale + 8 B zero = 80 B."""

    def __init__(self, x=None):
        if x is None:
            return
        shp = x.shape
        xg = x.reshape(*shp[:-1], D // GROUP, GROUP)
        mn, mx = xg.amin(-1, keepdim=True), xg.amax(-1, keepdim=True)
        s = ((mx - mn) / 15.0).clamp_min(1e-6)
        q = ((xg - mn) / s).round().clamp(0, 15).to(torch.uint8).reshape(*shp[:-1], D)
        self.q = (q[..., 0::2] | (q[..., 1::2] << 4)).contiguous()
        self.s, self.z = s.squeeze(-1).half(), mn.squeeze(-1).half()

    @property
    def nbytes(self):
        return nbytes(self.q, self.s, self.z)

    def __getitem__(self, idx):
        o = Packed4()
        o.q, o.s, o.z = self.q[idx], self.s[idx], self.z[idx]
        return o

    def dequant(self):
        lo, hi = (self.q & 0xF).float(), (self.q >> 4).float()
        q = torch.stack([lo, hi], -1).reshape(*self.q.shape[:-1], D)
        qg = q.reshape(*q.shape[:-1], D // GROUP, GROUP)
        return (qg * self.s.float().unsqueeze(-1) + self.z.float().unsqueeze(-1)).reshape(*q.shape)


class PlainStore(Packed4):
    """Plain packed-4-bit summary store (ablation of the spectral store); same interface as SpecInt8."""
    def load(self):
        return self.dequant()


class SpecInt8:
    """x [L, D] -> Hermitian half-spectrum (rfft), per-band INT8 (re, im) + fp32 scale. Same math as
    HermitianINT8RIFBank (complex_rif_core.py) with the INT8 state actually stored."""

    def __init__(self, x):
        self.L = x.shape[0]
        self.n = self.L + (self.L % 2)
        spec = torch.fft.rfft(x, n=self.n, dim=0)
        sc = torch.maximum(spec.real.abs().amax(-1, keepdim=True), spec.imag.abs().amax(-1, keepdim=True)) / 127.0 + 1e-12
        self.re = (spec.real / sc).round().clamp(-127, 127).to(torch.int8)
        self.im = (spec.imag / sc).round().clamp(-127, 127).to(torch.int8)
        self.sc = sc.squeeze(-1).float()

    @property
    def nbytes(self):
        return nbytes(self.re, self.im, self.sc)

    def load(self):
        spec = torch.complex(self.re.float() * self.sc[:, None], self.im.float() * self.sc[:, None])
        return torch.fft.irfft(spec, n=self.n, dim=0)[: self.L]


def _quant_ri(spec):
    sc = torch.maximum(spec.real.abs().amax(-1, keepdim=True), spec.imag.abs().amax(-1, keepdim=True)) / 127.0 + 1e-12
    return torch.complex((spec.real / sc).round().clamp(-127, 127) * sc, (spec.imag / sc).round().clamp(-127, 127) * sc)


class SpecShadow:
    """FP32 shadow accumulator: the Hermitian half-spectrum is kept as complex64 (8 B per complex element, exact, so an
    incremental sliding update does not drift); reads derive the same INT8-quantised view on the fly. Bytes = the shadow."""

    def __init__(self, x):
        self.L = x.shape[0]
        self.n = self.L + (self.L % 2)
        self.spec = torch.fft.rfft(x, n=self.n, dim=0).to(torch.complex64)

    @property
    def nbytes(self):
        return nbytes(self.spec)

    def load(self):
        return torch.fft.irfft(_quant_ri(self.spec), n=self.n, dim=0)[: self.L]


def _attn(q4, ks, vs, lw=None, want_probs=False):
    K, V = torch.cat(ks), torch.cat(vs)
    s = (q4 @ K.T) * SCALE
    if lw is not None:
        s = s + torch.cat(lw)
    p = s.softmax(-1)
    return (p @ V, p) if want_probs else p @ V


def _minmax_scores(q4, mn, mx):
    """Quest upper bound sum_d max(q_d*min_d, q_d*max_d), max over the 4 query heads sharing the KV head."""
    return torch.maximum(q4[:, None, :] * mn[None], q4[:, None, :] * mx[None]).sum(-1).amax(0)


def layout(Tp, sink, recent, b2, nb2max, b3):
    """3-tier layout: exact head [0,lo3) + recent [rec_lo,Tp); tier2 blocks [hi3,rec_lo); tier3 blocks [lo3,hi3)."""
    rec_lo = max(sink, Tp - recent)
    nb2 = max(0, min(nb2max, (rec_lo - sink) // b2))
    hi3 = rec_lo - nb2 * b2
    nb3 = max(0, (hi3 - sink) // b3)
    lo3 = hi3 - nb3 * b3
    return rec_lo, nb2, hi3, nb3, lo3


# ----------------------------------------------------------------------------- baselines
class ExactKV:
    def __init__(self, Kp, Vp):
        self.K, self.V = Kp, Vp

    def gpu_bytes(self): return (self.K.numel() + self.V.numel()) * 2     # fp16-equivalent
    def buffer_bytes(self): return 0
    def host_bytes(self): return 0
    def promoted_tokens(self): return 0

    def attend(self, q4, ak, av, use_cache=True):
        return _attn(q4, [self.K, ak], [self.V, av]), 0


class Int4Full:
    def __init__(self, Kp, Vp):
        self.pk, self.pv = Packed4(Kp), Packed4(Vp)

    def gpu_bytes(self): return self.pk.nbytes + self.pv.nbytes
    def buffer_bytes(self): return 0
    def host_bytes(self): return 0
    def promoted_tokens(self): return 0

    def attend(self, q4, ak, av, use_cache=True):
        return _attn(q4, [self.pk.dequant(), ak], [self.pv.dequant(), av]), 0


class WindowInt4:
    def __init__(self, Kp, Vp, sink=64, recent=960):
        dev, Tp = Kp.device, Kp.shape[0]
        idx = torch.cat([torch.arange(sink, device=dev), torch.arange(max(sink, Tp - recent), Tp, device=dev)])
        self.pk, self.pv = Packed4(Kp[idx]), Packed4(Vp[idx])

    def gpu_bytes(self): return self.pk.nbytes + self.pv.nbytes
    def buffer_bytes(self): return 0
    def host_bytes(self): return 0
    def promoted_tokens(self): return 0

    def attend(self, q4, ak, av, use_cache=True):
        return _attn(q4, [self.pk.dequant(), ak], [self.pv.dequant(), av]), 0


class QuestInt4:
    name = "quest"

    def __init__(self, Kp, Vp, sink=64, recent=960, page=16, topk=16):
        dev, Tp = Kp.device, Kp.shape[0]
        hi = max(sink, Tp - recent)
        nb = max(0, (hi - sink) // page)
        lo = hi - nb * page
        idx = torch.cat([torch.arange(lo, device=dev), torch.arange(hi, Tp, device=dev)])
        self.wk, self.wv = Packed4(Kp[idx]), Packed4(Vp[idx])
        self.nb, self.page, self.topk, self.lo, self.win_pos = nb, page, min(topk, nb), lo, idx
        if nb:
            rk, rv = Kp[lo:hi].reshape(nb, page, D), Vp[lo:hi].reshape(nb, page, D)
            self.pmin, self.pmax = rk.amin(1).half(), rk.amax(1).half()
            self.pk, self.pv = Packed4(rk), Packed4(rv)

    def gpu_bytes(self):
        return self.wk.nbytes + self.wv.nbytes + (nbytes(self.pmin, self.pmax) if self.nb else 0)

    def buffer_bytes(self):
        return (self.pk[: self.topk].nbytes + self.pv[: self.topk].nbytes) if self.nb else 0

    def host_bytes(self): return (self.pk.nbytes + self.pv.nbytes) if self.nb else 0
    def promoted_tokens(self): return self.topk * self.page

    def _select(self, q4):
        return _minmax_scores(q4, self.pmin.float(), self.pmax.float()).topk(self.topk).indices

    def positions_for(self, q4):
        """(promoted token positions, always-visible window positions) - for routing diagnostics"""
        dev = self.win_pos.device
        if not self.nb:
            return torch.zeros(0, dtype=torch.long, device=dev), self.win_pos
        sel = self._select(q4)
        return (self.lo + sel[:, None] * self.page + torch.arange(self.page, device=dev)[None]).reshape(-1), self.win_pos

    def attend(self, q4, ak, av, use_cache=True):
        ks, vs, xfer = [self.wk.dequant(), ak], [self.wv.dequant(), av], 0
        if self.nb:
            sel = self._select(q4)
            gk, gv = self.pk[sel], self.pv[sel]
            xfer = gk.nbytes + gv.nbytes
            ks.append(gk.dequant().reshape(-1, D)); vs.append(gv.dequant().reshape(-1, D))
        return _attn(q4, ks, vs), xfer


class HierQuest:
    """Quest min/max routing over the 3-tier layout; unselected blocks are dropped (no coarse summaries)."""
    name = "hier_quest"

    def __init__(self, Kp, Vp, sink=64, recent=960, b2=16, nb2max=960, b3=128, topk=16):
        dev, Tp = Kp.device, Kp.shape[0]
        rec_lo, nb2, hi3, nb3, lo3 = layout(Tp, sink, recent, b2, nb2max, b3)
        idx = torch.cat([torch.arange(lo3, device=dev), torch.arange(rec_lo, Tp, device=dev)])
        self.wk, self.wv = Packed4(Kp[idx]), Packed4(Vp[idx])
        self.topk, self.tiers, self.win_pos = topk, [], idx
        for lo, hi, nb, bs in ((hi3, rec_lo, nb2, b2), (lo3, hi3, nb3, b3)):
            if nb == 0:
                continue
            rk, rv = Kp[lo:hi].reshape(nb, bs, D), Vp[lo:hi].reshape(nb, bs, D)
            self.tiers.append(dict(nb=nb, bs=bs, lo=lo, mn=rk.amin(1).half(), mx=rk.amax(1).half(), pk=Packed4(rk), pv=Packed4(rv)))

    def gpu_bytes(self):
        return self.wk.nbytes + self.wv.nbytes + sum(nbytes(t["mn"], t["mx"]) for t in self.tiers)

    def buffer_bytes(self):
        return sum(t["pk"][: min(self.topk, t["nb"])].nbytes + t["pv"][: min(self.topk, t["nb"])].nbytes for t in self.tiers)

    def host_bytes(self): return sum(t["pk"].nbytes + t["pv"].nbytes for t in self.tiers)
    def promoted_tokens(self): return sum(min(self.topk, t["nb"]) * t["bs"] for t in self.tiers)

    def _select(self, t, q4):
        return _minmax_scores(q4, t["mn"].float(), t["mx"].float()).topk(min(self.topk, t["nb"])).indices

    def positions_for(self, q4):
        dev = self.win_pos.device
        pos = [(t["lo"] + self._select(t, q4)[:, None] * t["bs"] + torch.arange(t["bs"], device=dev)[None]).reshape(-1) for t in self.tiers]
        return (torch.cat(pos) if pos else torch.zeros(0, dtype=torch.long, device=dev)), self.win_pos

    def attend(self, q4, ak, av, use_cache=True):
        ks, vs, xfer = [self.wk.dequant(), ak], [self.wv.dequant(), av], 0
        for t in self.tiers:
            sel = self._select(t, q4)
            gk, gv = t["pk"][sel], t["pv"][sel]
            xfer += gk.nbytes + gv.nbytes
            ks.append(gk.dequant().reshape(-1, D)); vs.append(gv.dequant().reshape(-1, D))
        return _attn(q4, ks, vs), xfer


class NestedRIF:
    """3-tier pyramid. route: 'meansal' (block-mean K + max-norm key score, the original router) or 'minmax' (Quest channel
    bounds). residual: how un-promoted blocks are represented: 'logsize' (coarse block-mean K/V, softmax weight x block size,
    the original), 'unit' (same summaries, weight 1), 'drop' (nothing, like Quest)."""
    name = "nested"

    def __init__(self, Kp, Vp, sink=64, recent=960, b2=16, nb2max=960, b3=128, topk=16, store="spectral",
                 route="meansal", residual="logsize"):
        Store = {"spectral": SpecInt8, "plain": PlainStore, "shadow": SpecShadow}[store]
        dev, Tp = Kp.device, Kp.shape[0]
        rec_lo, nb2, hi3, nb3, lo3 = layout(Tp, sink, recent, b2, nb2max, b3)
        self.topk, self.route, self.residual, self.collect, self.last_stats = topk, route, residual, False, None
        self.bounds = (lo3, hi3, rec_lo)
        self.win_pos = torch.cat([torch.arange(lo3, device=dev), torch.arange(rec_lo, Tp, device=dev)])
        self.hk = Store(torch.cat([Kp[:lo3], Kp[rec_lo:]]))
        self.hv = Store(torch.cat([Vp[:lo3], Vp[rec_lo:]]))
        self.tiers = []
        need_mk = route == "meansal" or residual != "drop"
        for lo, hi, nb, bs in ((hi3, rec_lo, nb2, b2), (lo3, hi3, nb3, b3)):
            if nb == 0:
                continue
            rk, rv = Kp[lo:hi].reshape(nb, bs, D), Vp[lo:hi].reshape(nb, bs, D)
            t = dict(bs=bs, nb=nb, lo=lo, pk=Packed4(rk), pv=Packed4(rv))
            if need_mk:
                t["mk"] = Store(rk.mean(1))
            if residual != "drop":
                t["mv"] = Store(rv.mean(1))
            if route == "meansal":
                t["sk"] = Store(rk[torch.arange(nb, device=dev), rk.norm(dim=-1).argmax(-1)])
            else:
                t["mn"], t["mx"] = rk.amin(1).half(), rk.amax(1).half()
            self.tiers.append(t)
        self._c = {}

    def _get(self, key, st):
        if key not in self._c:
            self._c[key] = st.load()
        return self._c[key]

    def gpu_bytes(self):
        b = self.hk.nbytes + self.hv.nbytes
        for t in self.tiers:
            b += sum(t[k].nbytes for k in ("mk", "mv", "sk") if k in t)
            if "mn" in t:
                b += nbytes(t["mn"], t["mx"])
        return b

    def buffer_bytes(self):
        if not self.topk:
            return 0
        return sum(t["pk"][: min(self.topk, t["nb"])].nbytes + t["pv"][: min(self.topk, t["nb"])].nbytes for t in self.tiers)

    def host_bytes(self): return sum(t["pk"].nbytes + t["pv"].nbytes for t in self.tiers)
    def promoted_tokens(self): return sum(min(self.topk, t["nb"]) * t["bs"] for t in self.tiers) if self.topk else 0

    def _select(self, ti, q4):
        t = self.tiers[ti]
        if self.route == "minmax":
            sc = _minmax_scores(q4, t["mn"].float(), t["mx"].float())
        else:
            sc = torch.maximum(q4 @ self._get((ti, "mk"), t["mk"]).T, q4 @ self._get((ti, "sk"), t["sk"]).T).amax(0)
        return sc.topk(min(self.topk, t["nb"])).indices

    def positions_for(self, q4):
        dev = self.win_pos.device
        pos = [(t["lo"] + self._select(ti, q4)[:, None] * t["bs"] + torch.arange(t["bs"], device=dev)[None]).reshape(-1)
               for ti, t in enumerate(self.tiers)] if self.topk else []
        return (torch.cat(pos) if pos else torch.zeros(0, dtype=torch.long, device=dev)), self.win_pos

    def attend(self, q4, ak, av, use_cache=True):
        if not use_cache:
            self._c.clear()
        hk, hv = self._get("hk", self.hk), self._get("hv", self.hv)
        dev = hk.device
        ks, vs = [hk, ak], [hv, av]
        lw = [torch.zeros(len(hk) + len(ak), device=dev)]
        labels = [("win", len(hk)), ("ans", len(ak))]
        xfer = 0
        for ti, t in enumerate(self.tiers):
            nb, bs = t["nb"], t["bs"]
            have_res = self.residual != "drop"
            mk = self._get((ti, "mk"), t["mk"]) if have_res else None
            mv = self._get((ti, "mv"), t["mv"]) if have_res else None
            if self.topk:
                sel = self._select(ti, q4)
                keep = torch.ones(nb, dtype=torch.bool, device=dev)
                keep[sel] = False
                gk, gv = t["pk"][sel], t["pv"][sel]
                xfer += gk.nbytes + gv.nbytes
                ks.append(gk.dequant().reshape(-1, D)); vs.append(gv.dequant().reshape(-1, D))
                lw.append(torch.zeros(len(sel) * bs, device=dev)); labels.append(("promo", len(sel) * bs))
                if have_res:
                    nk = int(keep.sum())
                    ks.append(mk[keep]); vs.append(mv[keep])
                    lw.append(torch.full((nk,), math.log(bs) if self.residual == "logsize" else 0.0, device=dev)); labels.append(("resid", nk))
            elif have_res:
                ks.append(mk); vs.append(mv)
                lw.append(torch.full((nb,), math.log(bs) if self.residual == "logsize" else 0.0, device=dev)); labels.append(("resid", nb))
        if self.collect:
            out, p = _attn(q4, ks, vs, lw, want_probs=True)
            off, share = 0, 0.0
            for name, n in labels:
                if name == "resid":
                    share += float(p[:, off:off + n].sum(-1).mean())
                off += n
            self.last_stats = dict(residual_share=share)
            return out, xfer
        return _attn(q4, ks, vs, lw), xfer


GEOM_DEFAULT = dict(sink=64, recent=960, b2=16, nb2max=960, b3=128)
GEOM_SCALED = dict(sink=64, recent=128, b2=16, nb2max=120, b3=128)


def match_quest(Kp, Vp, budget_total_bytes, topk_tokens, sink=64):
    """Smallest Quest page size (16,32,64,128) with the largest recent window that fits the whole-model GPU budget;
    top-k chosen so promoted tokens ~= topk_tokens (matched transfer)."""
    for page in (16, 32, 64, 128):
        topk = max(1, round(topk_tokens / page))
        lo, hi, best = 64, min(4096, Kp.shape[0] - sink), None
        while lo <= hi:                                          # bisection on R (bytes are monotone in R)
            mid = (lo + hi) // 2
            if total_gpu_bytes(QuestInt4(Kp, Vp, sink=sink, recent=mid, page=page, topk=topk)) <= budget_total_bytes:
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
        if best is not None:
            return dict(page=page, recent=best, topk=topk)
    print("WARNING: Quest cannot fit the budget; using page=128, recent=64 (over budget)")
    return dict(page=128, recent=64, topk=max(1, round(topk_tokens / 128)))


def match_recent(builder, budget_total_bytes, Tp, sink=64):
    """Largest recent window R (bisection) whose whole-model GPU bytes fit the budget; builder(R) -> method."""
    lo, hi, best = 64, min(4096, Tp - sink), None
    while lo <= hi:
        mid = (lo + hi) // 2
        if total_gpu_bytes(builder(mid)) <= budget_total_bytes:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    if best is None:
        print("WARNING: cannot fit budget even with the smallest window; using R=64 (over budget)")
    return best if best is not None else 64
