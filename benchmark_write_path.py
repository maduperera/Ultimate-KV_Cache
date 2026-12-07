"""
benchmark_write_path.py - decode-step latency of the matched KV methods with the WRITE path, routing, attention and the
host->GPU fetch measured separately (GPU wall-clock with CUDA sync, or CPU when no GPU), plus exact VRAM / host bytes and
the drift of an INT8 spectral state updated in place.  ONE layer's worth of work = 8 KV heads executed as a Python loop
(launch-overhead bound, NOT a fused kernel); "per token" multiplies by the number of layers.

Per decoded token each method must
  WRITE : 4-bit pack the token and append it to the host store (real device->pinned-host copy); update tiers
          (nested spectral: Hermitian sliding update + INT8 requant + irfft refresh; plain/Quest: pack, block mean or min/max)
  ROUTE : score blocks/pages and top-k (Quest bound, or mean/salient scores)
  FETCH : gather the promoted blocks from a pinned host store and copy them to the GPU (real index_select + H2D copy)
  ATTEND: dequantise fetched blocks + softmax attention over [window, fetched, summaries, new tokens]
The fetch is measured on a pinned host store of the right size; compute/transfer overlap is NOT modelled (they are summed).
Synthetic K/V (per-channel scales/offsets) - timings do not depend on values.

Usage: python3 -u benchmark_write_path.py [--device cuda] [--steps 20480] [--lengths 8192 65536 262144] [--layers 36] [--out res.json]
"""
import argparse, json, math, statistics, time
import torch
import kv_methods as KM
from kv_methods import (Packed4, QuestInt4, HierQuest, NestedRIF, Int4Full, ExactKV, GEOM_DEFAULT, total_gpu_bytes, MiB, D)

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--steps", type=int, default=20480)
ap.add_argument("--lengths", type=int, nargs="+", default=[8192, 65536, 262144])
ap.add_argument("--layers", type=int, default=36)
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--out", default=None)
args = ap.parse_args()
DEV = torch.device(args.device)
CUDA = DEV.type == "cuda"
H, LAYERS, N_STEPS = 8, args.layers, args.steps
KM.configure(H, LAYERS)
torch.manual_seed(0)
sync = torch.cuda.synchronize if CUDA else (lambda: None)
pin = dict(pin_memory=True) if CUDA else {}


def timed(fn, reps=None):
    reps = reps or args.reps
    fn(); sync()
    ts = []
    for _ in range(reps):
        sync(); t0 = time.perf_counter(); fn(); sync(); ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


scale_c = torch.exp(0.7 * torch.randn(D, device=DEV))
off_c = 2.0 * torch.randn(D, device=DEV)
K = torch.randn(N_STEPS, D, device=DEV) * scale_c + off_c
V = torch.randn(N_STEPS, D, device=DEV) * scale_c * 0.5


def quant_ri(psi):
    sc = torch.maximum(psi.real.abs().amax(-1, keepdim=True), psi.imag.abs().amax(-1, keepdim=True)) / 127.0 + 1e-12
    return torch.complex((psi.real / sc).round().clamp(-127, 127) * sc, (psi.imag / sc).round().clamp(-127, 127) * sc)


class SpecTier:
    """Hermitian half-spectrum state over n slots. 'inplace': only the INT8-requantised state is kept (drifts);
    'shadow': an fp32 complex accumulator is kept (no drift, 4x memory) and the INT8 view is derived from it."""
    def __init__(self, n, mode):
        self.n, self.nb, self.mode = n, n // 2 + 1, mode
        self.omega = 2 * math.pi * torch.arange(self.nb, device=DEV).float() / n
        self.pk = torch.zeros(self.nb, D, dtype=torch.complex64, device=DEV)
        self.pv = torch.zeros(self.nb, D, dtype=torch.complex64, device=DEV)

    def add(self, s, dk, dv):
        ph = torch.polar(torch.ones(self.nb, device=DEV), -self.omega * s)[:, None]
        self.pk += ph * dk[None, :]
        self.pv += ph * dv[None, :]
        if self.mode == "inplace":
            self.pk, self.pv = quant_ri(self.pk), quant_ri(self.pv)
        else:
            _ = quant_ri(self.pk), quant_ri(self.pv)

    def refresh(self):
        pk, pv = (self.pk, self.pv) if self.mode == "inplace" else (quant_ri(self.pk), quant_ri(self.pv))
        return torch.fft.irfft(pk, n=self.n, dim=0), torch.fft.irfft(pv, n=self.n, dim=0)


class HostStore:
    """Packed-4-bit token store in pinned host memory (token writes are real device->host copies)."""
    def __init__(self, n):
        self.q = [torch.zeros(n, D // 2, dtype=torch.uint8, **pin), torch.zeros(n, D // 2, dtype=torch.uint8, **pin)]
        self.s = [torch.zeros(n, D // 32, dtype=torch.float16, **pin) for _ in range(2)]
        self.z = [torch.zeros(n, D // 32, dtype=torch.float16, **pin) for _ in range(2)]

    def put(self, t, pk, pv):
        for i, p in enumerate((pk, pv)):
            self.q[i][t], self.s[i][t], self.z[i][t] = p.q[0], p.s[0], p.z[0]

    def get(self, t):
        out = []
        for i in range(2):
            p = Packed4(); p.q, p.s, p.z = (self.q[i][t:t + 1].to(DEV), self.s[i][t:t + 1].to(DEV), self.z[i][t:t + 1].to(DEV))
            out.append(p.dequant()[0])
        return out


class NestedWriter:
    def __init__(self, mode, old_from_host):
        self.t1, self.t2, self.t3 = SpecTier(1024, mode), SpecTier(1024, mode), SpecTier(2048, mode)
        self.ringK, self.ringV = torch.zeros(1024, D, device=DEV), torch.zeros(1024, D, device=DEV)
        self.host = HostStore(N_STEPS)
        self.old_from_host, self.blk, self.mb2, self.n2, self.n3, self.mean2 = old_from_host, [], [], 0, 0, []

    def step(self, t, k, v):
        pk, pv = Packed4(k[None]), Packed4(v[None])
        self.host.put(t, pk, pv)
        s = t % 1024
        if t >= 1024:
            ok, ov = self.host.get(t - 1024) if self.old_from_host else (self.ringK[s].clone(), self.ringV[s].clone())
        else:
            ok = ov = torch.zeros(D, device=DEV)
        self.t1.add(s, k - ok, v - ov)
        wk, _ = self.t1.refresh()
        if t >= 1024:
            self.blk.append((ok, ov))
            if len(self.blk) == 16:
                mk, mv = torch.stack([b[0] for b in self.blk]).mean(0), torch.stack([b[1] for b in self.blk]).mean(0)
                self.blk = []
                if self.n2 >= 960:
                    om = self.mean2[self.n2 - 960]
                    self.t2.add((self.n2 - 960) % 1024, -om[0], -om[1])
                self.t2.add(self.n2 % 1024, mk, mv)
                self.mean2.append((mk, mv)); self.n2 += 1
                _ = self.t2.refresh()
                self.mb2.append((mk, mv))
                if len(self.mb2) == 8:
                    ak, av = torch.stack([b[0] for b in self.mb2]).mean(0), torch.stack([b[1] for b in self.mb2]).mean(0)
                    self.mb2 = []
                    self.t3.add(self.n3 % 2048, ak, av); self.n3 += 1
                    _ = self.t3.refresh()
        self.ringK[s], self.ringV[s] = k, v
        return wk


class PlainWriter:
    """plain 4-bit pyramid / Hier-Quest / Quest / pack-only (packed 4-bit KV) write paths."""
    def __init__(self, kind):
        self.kind, self.b, self.b3, self.ring, self.host = kind, [], [], [None] * 1024, HostStore(N_STEPS)

    def step(self, t, k, v):
        pk, pv = Packed4(k[None]), Packed4(v[None])
        self.host.put(t, pk, pv)                                   # every method writes the token to the host store
        if self.kind == "pack":
            return
        old, self.ring[t % 1024] = self.ring[t % 1024], (pk, pv)
        if old is None:
            return
        self.b.append((old[0].dequant()[0], old[1].dequant()[0]))
        if len(self.b) == 16:
            bk, bv = torch.stack([x[0] for x in self.b]), torch.stack([x[1] for x in self.b])
            self.b = []
            if self.kind == "plain":
                _ = Packed4(bk.mean(0, keepdim=True)), Packed4(bv.mean(0, keepdim=True)), Packed4(bk[bk.norm(dim=-1).argmax()][None])
            else:
                _ = bk.amin(0).half(), bk.amax(0).half()
            if self.kind != "quest":
                self.b3.append(bk)
                if len(self.b3) == 8:
                    big = torch.cat(self.b3); self.b3 = []
                    if self.kind == "plain":
                        _ = Packed4(big.mean(0, keepdim=True)), Packed4(big[big.norm(dim=-1).argmax()][None])
                    else:
                        _ = big.amin(0).half(), big.amax(0).half()


def time_writer(w):
    sync(); t0 = time.perf_counter()
    for t in range(N_STEPS):
        w.step(t, K[t], V[t])
    sync()
    return (time.perf_counter() - t0) / N_STEPS * 1000


out = dict(device=str(DEV), gpu=torch.cuda.get_device_name(0) if CUDA else "cpu", layers=LAYERS, write={}, drift={}, read=[])
print(f"device: {out['gpu']} | {LAYERS} layers x {H} kv heads | steps {N_STEPS}")
print("\n=== WRITE PATH (amortised ms per token per KV head, includes the real device->host copy of the packed token) ===")
WRITE = {}
for name, mk_ in (("pack-only (packed 4-bit KV)", lambda: PlainWriter("pack")), ("Quest (pages of 16)", lambda: PlainWriter("quest")),
                  ("Hier-Quest (min/max, 3 tiers)", lambda: PlainWriter("hier")), ("Plain 4-bit pyramid", lambda: PlainWriter("plain")),
                  ("Nested spectral, in place INT8, exact old values (needs raw window)", lambda: NestedWriter("inplace", False)),
                  ("Nested spectral, in place INT8, old values from 4-bit host", lambda: NestedWriter("inplace", True)),
                  ("Nested spectral, FP32 shadow state (no drift)", lambda: NestedWriter("shadow", False))):
    WRITE[name] = time_writer(mk_())
    print(f"{name:<70} {WRITE[name]:>8.3f} ms/token/head")
out["write"] = WRITE

print(f"\n=== DRIFT of the tier-1 INT8 spectral window after {N_STEPS} sliding updates ===")
for label, mode, host in (("in-place INT8, exact old values", "inplace", False), ("in-place INT8, old values from 4-bit host", "inplace", True),
                          ("FP32 shadow + INT8 view", "shadow", False)):
    w = NestedWriter(mode, host)
    for t in range(N_STEPS):
        w.step(t, K[t], V[t])
    true = K[N_STEPS - 1024:][torch.argsort(torch.arange(N_STEPS - 1024, N_STEPS, device=DEV) % 1024)]
    rec, _ = w.t1.refresh()
    fresh = torch.fft.irfft(quant_ri(torch.fft.rfft(true, n=1024, dim=0)), n=1024, dim=0)
    e, f = ((rec - true).norm() / true.norm()).item(), ((fresh - true).norm() / true.norm()).item()
    out["drift"][label] = dict(rel_l2=e, fresh_floor=f)
    print(f"{label:<44} rel.L2 vs true window: {e:.4f} | fresh INT8 floor: {f:.4f}")

# ---------------------------------------------------------------------------------------------- read + fetch
q4s = torch.randn(H, 4, D, device=DEV)
aks, avs = torch.randn(H, 1, D, device=DEV), torch.randn(H, 1, D, device=DEV)


def fetch_plan(m):
    if isinstance(m, QuestInt4):
        return [(m.nb, m.page, m.topk)] if m.nb else []
    if isinstance(m, (HierQuest, NestedRIF)):
        return [(t["nb"], t["bs"], min(m.topk, t["nb"])) for t in m.tiers] if getattr(m, "topk", 0) else []
    return []


def make_fetch(plan):
    """closure doing the real gather from a pinned host store + H2D copy for one layer (all KV heads); returns (gather_fn, copy_fn)."""
    if not CUDA or not plan:
        return None
    items = []
    for nb, bs, k in plan:
        store = torch.zeros(H * nb, bs * 160, dtype=torch.uint8, **pin)
        stage = torch.zeros(H * k, bs * 160, dtype=torch.uint8, **pin)
        dst = torch.zeros(H * k, bs * 160, dtype=torch.uint8, device=DEV)
        items.append((nb, k, store, stage, dst))

    def idx(nb, k):
        return (torch.arange(H)[:, None] * nb + torch.randint(0, nb, (H, k))).flatten()

    def gather():
        for nb, k, store, stage, _ in items:
            torch.index_select(store, 0, idx(nb, k), out=stage)

    def copy():
        for _, _, _, stage, dst in items:
            dst.copy_(stage, non_blocking=True)
    return gather, copy


def route_closure(m, q):
    if isinstance(m, QuestInt4) and m.nb:
        mn, mx = m.pmin.float(), m.pmax.float()
        return lambda: torch.maximum(q[:, None, :] * mn[None], q[:, None, :] * mx[None]).sum(-1).amax(0).topk(m.topk)
    if isinstance(m, HierQuest):
        ts = [(t["mn"].float(), t["mx"].float(), min(m.topk, t["nb"])) for t in m.tiers]
        return lambda: [torch.maximum(q[:, None, :] * a[None], q[:, None, :] * b[None]).sum(-1).amax(0).topk(k) for a, b, k in ts]
    if isinstance(m, NestedRIF) and m.topk:
        ts = [(t["mk"].load(), t["sk"].load(), min(m.topk, t["nb"])) for t in m.tiers]
        return lambda: [torch.maximum(q @ mk.T, q @ sk.T).amax(0).topk(k) for mk, sk, k in ts]
    return None


print("\n=== DECODE STEP per layer (8 KV heads as a Python loop) and per token (x layers); ms ===")
hdr = f"{'T':>8} | {'method':<36} | {'route':>6} | {'attend':>7} | {'write':>6} | {'gather':>6} | {'H2D':>6} | {'layer':>7} | {'token (all layers)':>18} | {'GPU MiB':>8} | {'host MiB':>9} | {'xfer MiB/tok':>12}"
print(hdr)
for T in args.lengths:
    if not CUDA and T > 65536:
        continue
    Kp = torch.randn(H, T, D, device=DEV) * scale_c + off_c
    Vp = torch.randn(H, T, D, device=DEV) * scale_c * 0.5
    specs = [("exact attention", lambda h: ExactKV(Kp[h], Vp[h]), True, 0.0),
             ("packed 4-bit KV (full)", lambda h: Int4Full(Kp[h], Vp[h]), True, WRITE["pack-only (packed 4-bit KV)"]),
             ("Quest+int4 (page16, top-16)", lambda h: QuestInt4(Kp[h], Vp[h], 64, 960, 16, 16), True, WRITE["Quest (pages of 16)"]),
             ("Hier-Quest (3-tier, top-16)", lambda h: HierQuest(Kp[h], Vp[h], topk=16, **GEOM_DEFAULT), True, WRITE["Hier-Quest (min/max, 3 tiers)"]),
             ("Plain-4bit pyramid (top-16)", lambda h: NestedRIF(Kp[h], Vp[h], topk=16, store="plain", **GEOM_DEFAULT), True, WRITE["Plain 4-bit pyramid"]),
             ("Nested spectral INT8 (tiers cached)", lambda h: NestedRIF(Kp[h], Vp[h], topk=16, **GEOM_DEFAULT), True, WRITE["Nested spectral, FP32 shadow state (no drift)"]),
             ("Nested spectral INT8 (irfft each step)", lambda h: NestedRIF(Kp[h], Vp[h], topk=16, **GEOM_DEFAULT), False, WRITE["Nested spectral, FP32 shadow state (no drift)"]),
             ("Nested FP32-shadow (irfft each step)", lambda h: NestedRIF(Kp[h], Vp[h], topk=16, store="shadow", **GEOM_DEFAULT), False, WRITE["Nested spectral, FP32 shadow state (no drift)"])]
    base = None
    for name, build, cache, wms in specs:
        ms_ = [build(h) for h in range(H)]
        att = timed(lambda: [m.attend(q4s[h], aks[h], avs[h], use_cache=cache) for h, m in enumerate(ms_)])
        xb = sum(m.attend(q4s[h], aks[h], avs[h])[1] for h, m in enumerate(ms_))
        rc = [route_closure(m, q4s[h]) for h, m in enumerate(ms_)]
        route = timed(lambda: [r() for r in rc if r is not None]) if rc[0] is not None else 0.0
        fetch = make_fetch(fetch_plan(ms_[0]))
        gather = timed(fetch[0]) if fetch else 0.0
        h2d = timed(fetch[1]) if fetch else 0.0
        write = wms * H
        layer = att + write + gather + h2d
        tok = layer * LAYERS
        gm = (sum(m.gpu_bytes() for m in ms_) * LAYERS + max(m.buffer_bytes() for m in ms_) * H) / MiB
        hm = sum(m.host_bytes() for m in ms_) * LAYERS / MiB
        rec = dict(T=T, method=name, route_ms=route, attend_ms=att, write_ms=write, gather_ms=gather, h2d_ms=h2d, layer_ms=layer,
                   token_ms=tok, gpu_mib=gm, host_mib=hm, xfer_mib_per_token=xb * LAYERS / MiB)
        out["read"].append(rec)
        print(f"{T:>8,d} | {name:<36} | {route:>6.2f} | {att:>7.2f} | {write:>6.2f} | {gather:>6.2f} | {h2d:>6.3f} | {layer:>7.2f} | {tok:>18.1f} | {gm:>8.1f} | {hm:>9.1f} | {xb * LAYERS / MiB:>12.2f}")
        del ms_, rc, fetch
        if CUDA:
            torch.cuda.empty_cache()
    print("-" * len(hdr))
    del Kp, Vp
print("(route is included in attend; layer = attend + write + gather + H2D, fetch not overlapped with compute; token = layer x layers)")
if args.out:
    json.dump(out, open(args.out, "w"), indent=1)
