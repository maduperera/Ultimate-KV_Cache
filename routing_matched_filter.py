"""
routing_matched_filter.py - CPU experiment: can a phase-coded spectral (RIF) key index route to the needle block better than the
current mean/salient-key router?  Uses REAL (Q, K) of retrieval head-query pairs dumped from a model (eval_kv_methods.py with DUMP_PATH).

Context construction: from the real prefix keys of one (layer, KV head) we build a long synthetic context of N blocks x 128 tokens:
the real needle block(s) of the queried key + the other needles' blocks (realistic semantic distractors) + real background blocks resampled
with replacement (block 0 = sink and the last blocks = recent window are excluded). Optional `sink-injected` condition copies the real
first-token (sink) key into a random token of 25% of the blocks - the worst case for max-norm/mean routers. Position phases of the keys are
those of the original run (statistics are real; absolute RoPE offsets of resampled blocks are not re-created - a stated limitation).

Routers (score each 128-token block, top-16 blocks promoted = 2,048 tokens; Quest@32 uses top-64 pages = same tokens):
  oracle      exact max_t q.k_t per block (upper bound; needs all keys)
  A           current: max(q.mean_k, q.max_norm_k)
  Q128 / Q32  Quest channel min/max bound at 128-token blocks / 32-token pages
  B1          block carriers: S_f = sum_b mean_k[b] e^{-i 2 pi f b/N}; score_b = IDFT_b(q . S_f), M_b of the N/2+1 bands kept (lossless = q.mean_k)
  B2          token carriers: S_f = sum_t k_t e^{-i 2 pi f t/T} (the RIF manifold), only M = rho*(T/2+1) bands kept (INT8 per band);
              demodulate l_t = IDFT(q . S_f) (matched filter), score_b = max_{t in b} l_t
  C1 / C2     sink-orthogonalised keys (top-r right-singular directions of the highest-norm keys removed) fed to A / B2
Metrics: hit@top (target block/page among promoted), median rank, z = (s_target - mean_others)/std_others, gap = (s_target - max_other)/std_others.
Usage: python3 routing_matched_filter.py dump.pt [--N 256 512] [--groups 60] [--max-q 4] [--seed 0]
"""
import argparse, math, random, time
import torch

ap = argparse.ArgumentParser()
ap.add_argument("dump")
ap.add_argument("--N", type=int, nargs="+", default=[256, 512])
ap.add_argument("--groups", type=int, default=60)
ap.add_argument("--max-q", type=int, default=4)
ap.add_argument("--resamples", type=int, default=1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None)
args = ap.parse_args()
torch.manual_seed(args.seed)
rng = random.Random(args.seed)
BS, TOPB = 128, 16


def quant_ri(spec):
    sc = torch.maximum(spec.real.abs().amax(-1, keepdim=True), spec.imag.abs().amax(-1, keepdim=True)) / 127.0 + 1e-12
    return torch.complex((spec.real / sc).round().clamp(-127, 127) * sc, (spec.imag / sc).round().clamp(-127, 127) * sc)


def build_context(blocks, tgt_ids, other_ids, pool_ids, N, inject, sink_key):
    n_bg = N - len(tgt_ids) - len(other_ids)
    bg = [rng.choice(pool_ids) for _ in range(n_bg)]
    items = [("t", i) for i in tgt_ids] + [("o", i) for i in other_ids] + [("b", i) for i in bg]
    rng.shuffle(items)
    ctx = torch.stack([blocks[i] for _, i in items]).clone()                       # [N, BS, D]
    if inject:
        for b, (kind, _) in enumerate(items):
            if kind == "b" and rng.random() < 0.25:
                ctx[b, rng.randrange(BS)] = sink_key
    tgt_blocks = [b for b, (kind, _) in enumerate(items) if kind == "t"]
    return ctx, tgt_blocks


class Ctx:
    """per-context precomputation shared by all queries"""
    def __init__(self, ctx):
        self.N, self.D = ctx.shape[0], ctx.shape[2]
        self.T = self.N * BS
        self.blocks, self.Kt = ctx, ctx.reshape(self.T, self.D)
        self._cache = {}

    def get(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def stats(self, tag, blocks):
        def f():
            return dict(mean=blocks.mean(1), sal=blocks[torch.arange(self.N), blocks.norm(dim=-1).argmax(-1)],
                        mn=blocks.amin(1), mx=blocks.amax(1))
        return self.get(("stats", tag), f)

    def pages(self, tag, blocks):
        def f():
            p = blocks.reshape(self.N * 4, BS // 4, self.D)
            return p.amin(1), p.amax(1)
        return self.get(("pages", tag), f)

    def spec_tok(self, tag, Kt):
        return self.get(("spec", tag), lambda: torch.fft.rfft(Kt, dim=0))

    def sink_dirs(self, r):
        def f():
            idx = self.Kt.norm(dim=1).topk(max(8, int(0.01 * self.T))).indices
            return torch.linalg.svd(self.Kt[idx], full_matrices=False)[2][:r].T
        return self.get(("sink", r), f)


def minmax(Q, mn, mx):
    return torch.maximum(Q[:, None, :] * mn[None], Q[:, None, :] * mx[None]).sum(-1).amax(0)


def token_filter(c, tag, Kt, Q, M, quant=True):
    S = c.spec_tok(tag, Kt)[:M]
    if quant:
        S = c.get(("q", tag, M), lambda: quant_ri(S))
    A = torch.einsum("fd,hd->hf", S, Q.to(torch.complex64))
    full = torch.zeros(Q.shape[0], c.T // 2 + 1, dtype=torch.complex64)
    full[:, :M] = A
    ell = torch.fft.irfft(full, n=c.T, dim=1)                                      # matched-filter demodulation of the logit sequence
    return ell.reshape(Q.shape[0], c.N, BS).amax(-1).amax(0)


def block_filter(c, Q, Mb):
    S = c.get(("bs",), lambda: torch.fft.rfft(c.stats("raw", c.blocks)["mean"], dim=0))[:Mb]
    A = torch.einsum("fd,hd->hf", S, Q.to(torch.complex64))
    full = torch.zeros(Q.shape[0], c.N // 2 + 1, dtype=torch.complex64)
    full[:, :Mb] = A
    return torch.fft.irfft(full, n=c.N, dim=1).amax(0)


def token_filter_dec(c, tag, Kt, Q, rho):
    """decimated demodulation: M-1 = T/(2 rho) bands -> inverse DFT of length T/rho = samples every rho tokens (no information lost beyond the band limit)"""
    M = c.T // (2 * rho) + 1
    S = c.get(("qd", tag, M), lambda: quant_ri(c.spec_tok(tag, Kt)[:M]))
    A = torch.einsum("fd,hd->hf", S, Q.to(torch.complex64))
    ell = torch.fft.irfft(A, n=2 * (M - 1), dim=1)
    return ell.reshape(Q.shape[0], c.N, BS // rho).amax(-1).amax(0)


def run_scorers(c, Q, timed):
    """-> {name: (scores [units], unit_tokens, ms)}  (ms is only recorded when timed=True, i.e. caches are warm)"""
    N, T = c.N, c.T
    st = c.stats("raw", c.blocks)
    out = {}

    def add(name, fn, unit=BS):
        t0 = time.perf_counter()
        sc = fn()
        out[name] = (sc, unit, (time.perf_counter() - t0) * 1000 if timed else None)

    ell = Q @ c.Kt.T                                                                    # exact logits [4, T]
    add("oracle max-logit", lambda: ell.reshape(Q.shape[0], N, BS).amax(-1).amax(0))
    for w in (8, 16):
        add(f"oracle boxcar-{w} smoothed max", lambda w=w: torch.nn.functional.avg_pool1d(ell[:, None, :], kernel_size=w, stride=1, padding=w // 2)[:, 0, :T].reshape(Q.shape[0], N, BS).amax(-1).amax(0))
    add("A current mean/salient", lambda: torch.maximum(Q @ st["mean"].T, Q @ st["sal"].T).amax(0))
    add("Q128 min/max", lambda: minmax(Q, st["mn"], st["mx"]))
    pmn, pmx = c.pages("raw", c.blocks)
    add("Q32 min/max (top64)", lambda: minmax(Q, pmn, pmx), BS // 4)
    for frac, nm in ((N // 2 + 1, "lossless"), (N // 4, "N/4"), (N // 8, "N/8")):
        add(f"B1 block carriers {nm}", lambda frac=frac: block_filter(c, Q, frac))
    full_bins = T // 2 + 1
    for rho in (4, 8, 16, 32):
        add(f"B2 token carriers rho=1/{rho} INT8", lambda rho=rho: token_filter(c, "raw", c.Kt, Q, max(2, full_bins // rho)))
    add("B2 token carriers rho=1/16 fp32", lambda: token_filter(c, "raw", c.Kt, Q, max(2, full_bins // 16), quant=False))
    for rho in (8, 16):
        add(f"B2 decimated rho=1/{rho} INT8", lambda rho=rho: token_filter_dec(c, "raw", c.Kt, Q, rho))
    for r in (1, 2):
        V = c.sink_dirs(r)
        Kp = c.get(("Kp", r), lambda: c.Kt - (c.Kt @ V) @ V.T)
        sp = c.stats(f"sink{r}", Kp.reshape(N, BS, c.D))
        add(f"C1 A + sink-orth r={r}", lambda sp=sp: torch.maximum(Q @ sp["mean"].T, Q @ sp["sal"].T).amax(0))
        add(f"C2 B2 rho=1/16 + sink-orth r={r}", lambda r=r, Kp=Kp: token_filter(c, f"sink{r}", Kp, Q, max(2, full_bins // 16)))
    return out


def self_check(c, Q):
    """exactness checks of the spectral scorers (must be ~0 up to float error)"""
    st = c.stats("raw", c.blocks)
    d1 = (block_filter(c, Q, c.N // 2 + 1) - (Q @ st["mean"].T).amax(0)).abs().max().item()
    ell = (Q @ c.Kt.T).reshape(Q.shape[0], c.N, BS).amax(-1).amax(0)
    d2 = (token_filter(c, "raw", c.Kt, Q, c.T // 2 + 1, quant=False) - ell).abs().max().item()
    print(f"self-check: lossless B1 vs q.mean_k max|diff| = {d1:.2e} | lossless B2 vs exact max-logit max|diff| = {d2:.2e}", flush=True)


def evaluate(scores, unit, tgt_tokens, top_units):
    n_units = scores.shape[0]
    tgt = sorted({t // unit for t in tgt_tokens})
    s_t = scores[tgt].max()
    others = torch.ones(n_units, dtype=torch.bool)
    others[tgt] = False
    so = scores[others]
    rank = int((scores[others] > s_t).sum()) + 1
    z = float((s_t - so.mean()) / (so.std() + 1e-9))
    gap = float((s_t - so.max()) / (so.std() + 1e-9))
    return dict(hit=float(rank <= top_units), rank=rank, z=z, gap=gap)


dump = torch.load(args.dump)
groups = sorted(dump.items(), key=lambda kv: -sum(p["nmass"] for p in kv[1]["pairs"]) / len(kv[1]["pairs"]))[: args.groups]
print(f"dump: {len(dump)} (prompt,layer,head) groups, {sum(len(v['pairs']) for v in dump.values())} retrieval pairs | using the {len(groups)} with the largest needle mass", flush=True)
res = {}
t0 = time.time()
for (w, l, g), d in groups:
    K = d["K"].float()
    nb_real = K.shape[0] // BS
    blocks = K[: nb_real * BS].reshape(nb_real, BS, K.shape[1])
    needle_blocks = {}
    for p in d["pairs"]:
        needle_blocks.setdefault(p["key"], set()).update(int(x) // BS for x in p["npos"] if int(x) // BS < nb_real)
    all_needle = set().union(*needle_blocks.values())
    pool = [b for b in range(1, nb_real - 8) if b not in all_needle]
    if len(pool) < 8:
        continue
    for key, tblocks in needle_blocks.items():
        pairs = [p for p in d["pairs"] if p["key"] == key]
        rng.shuffle(pairs)
        others = [next(iter(v)) for k, v in needle_blocks.items() if k != key]
        for N in args.N:
            for cond in ("natural", "sink-injected"):
                for _ in range(args.resamples):
                    ctx, tgt_b = build_context(blocks, sorted(tblocks), others, pool, N, cond == "sink-injected", K[0])
                    c = Ctx(ctx)
                    if not res:
                        self_check(c, pairs[0]["q4"].float())
                    for qi, p in enumerate(pairs[: args.max_q]):
                        Q = p["q4"].float()
                        tgt_tokens = [tb * BS + int(x) % BS for tb in tgt_b for x in p["npos"] if int(x) // BS in tblocks]
                        for name, (sc, unit, ms) in run_scorers(c, Q, qi > 0).items():
                            top = TOPB * (BS // unit)
                            r_ = evaluate(sc, unit, tgt_tokens, top)
                            if ms is not None:
                                r_["ms"] = ms
                            res.setdefault((N, cond, name), []).append(r_)
    print(f"  group prompt{w} layer{l} head{g} done ({time.time() - t0:.0f}s)", flush=True)

bytes_per_block = {"oracle max-logit": "all keys", "oracle boxcar-8 smoothed max": "all keys", "oracle boxcar-16 smoothed max": "all keys", "A current mean/salient": "512 (fp16 mean+salient)", "Q128 min/max": "512 (2*D*fp16)",
                   "Q32 min/max (top64)": "2048 (4 pages x 512)"}
D = blocks.shape[2]
def b1(frac): return f"{frac * (D * 2 + 4):.0f}"
for N in args.N:
    print(f"\n=== N = {N} blocks of {BS} tokens ({N * BS:,} tokens); top-{TOPB} blocks promoted; random-guess hit@16 = {TOPB / N:.3f} ===")
    for cond in ("natural", "sink-injected"):
        print(f"\n[{cond}]  {'router':<40} {'queries':>7} {'hit@top':>8} {'med.rank':>9} {'z':>7} {'gap':>7} {'ms/q(cpu)':>9}   bytes per 128-token block per KV head-layer")
        for (n, cd, name), rs in res.items():
            if n != N or cd != cond:
                continue
            hit = sum(r["hit"] for r in rs) / len(rs)
            rk = sorted(r["rank"] for r in rs)[len(rs) // 2]
            z = sum(r["z"] for r in rs) / len(rs)
            gp = sum(r["gap"] for r in rs) / len(rs)
            if name.startswith("B1"):
                frac = {"lossless": 0.5, "N/4": 0.25, "N/8": 0.125}[name.split()[-1]]
                by = b1(frac)
            elif name.startswith("B2") or name.startswith("C2"):  # decimated variants store the same bands
                rho = int(name.split("1/")[1].split()[0])
                by = f"{(1 / rho) * 64 * (D * 2 + 4):.0f} (INT8 complex)" if "fp32" not in name else f"{(1 / rho) * 64 * D * 8:.0f} (complex64)"
            elif name.startswith("C1"):
                by = "512 (fp16 mean+salient)"
            else:
                by = bytes_per_block.get(name, "")
            ms_list = sorted(r["ms"] for r in rs if "ms" in r)
            ms = f"{ms_list[len(ms_list) // 2]:9.2f}" if ms_list else "        -"
            print(f"        {name:<40} {len(rs):>7} {hit:>8.3f} {rk:>9} {z:>7.2f} {gp:>7.2f} {ms}   {by}")
if args.out:
    import json
    json.dump({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in res.items()}, open(args.out, "w"))
