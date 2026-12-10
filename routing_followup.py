"""
routing_followup.py - three follow-up CPU experiments on the real Qwen3-8B retrieval-head dump (see routing_matched_filter.py for the router
definitions and the context construction).  Local only; appends its tables to RESULTS_ROUTING.md.

  --exp 1  needle width: ~10-token contiguous span (real) vs a SINGLE-token needle (the other needle tokens are replaced by random background
           tokens, keeping the token with the highest real logit for that query)
  --exp 2  true long-range RoPE phases: real keys are un-rotated (pre-RoPE) and re-rotated at their position in the 32k / 64k context; the
           query is re-rotated at the end of the context, so q.k carries the true relative offset (Qwen3-8B: head_dim 128, rope theta 1e6)
  --exp 3  fixed-slot O(1) index memory: token-carrier index with a FIXED number of bins M (1024..8192) at 32k/64k/128k/262k tokens, with true
           RoPE offsets; exact bytes per 128-token block per head-layer, MiB for the whole model (36 layers x 8 KV heads), CPU ms per query

Usage: python3 routing_followup.py --exp 1|2|3 [--dump /tmp/rt/dump_qwen3_8b.pt] [--groups 20] [--max-q 2] [--md RESULTS_ROUTING.md]
"""
import argparse, json, math, random, time
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--exp", type=int, required=True)
ap.add_argument("--dump", default="/tmp/rt/dump_qwen3_8b.pt")
ap.add_argument("--groups", type=int, default=20)
ap.add_argument("--max-q", type=int, default=2)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--md", default="RESULTS_ROUTING.md")
ap.add_argument("--raw", default=None, help="save per-query raw results (json) here")
args = ap.parse_args()
random.seed(args.seed); torch.manual_seed(args.seed)
rng = random.Random(args.seed)
BS, D, THETA, TOPB = 128, 128, 1.0e6, 16
LAYERS, KV_HEADS = 36, 8
INV = 1.0 / (THETA ** (torch.arange(0, D, 2, dtype=torch.float64) / D))


def rot(x):
    return torch.cat([-x[..., D // 2:], x[..., :D // 2]], -1)


def rope(x, pos, inverse=False):
    """x [n, D] float32, pos [n]; rotate by RoPE at the given absolute positions (angles in float64)"""
    ang = pos.double()[:, None] * INV[None]
    cs = torch.cat([ang, ang], -1)
    c, s = cs.cos().float(), cs.sin().float()
    return x * c - rot(x) * s if inverse else x * c + rot(x) * s


def quant_ri(spec):
    sc = torch.maximum(spec.real.abs().amax(-1, keepdim=True), spec.imag.abs().amax(-1, keepdim=True)) / 127.0 + 1e-12
    return torch.complex((spec.real / sc).round().clamp(-127, 127) * sc, (spec.imag / sc).round().clamp(-127, 127) * sc)


# ---------------------------------------------------------------------------------------------- data
dump = torch.load(args.dump)
groups = sorted(dump.items(), key=lambda kv: -sum(p["nmass"] for p in kv[1]["pairs"]) / len(kv[1]["pairs"]))[: args.groups]
G = []
for (w, l, g), d in groups:
    K = d["K"].float()
    Tp = K.shape[0]
    nb = Tp // BS
    needle_blocks = {}
    for p in d["pairs"]:
        needle_blocks.setdefault(p["key"], set()).update(int(x) // BS for x in p["npos"] if int(x) // BS < nb)
    allneedle = set().union(*needle_blocks.values())
    pool = [b for b in range(1, nb - 8) if b not in allneedle]
    if len(pool) < 8:
        continue
    G.append(dict(id=(w, l, g), K=K, K0=rope(K, torch.arange(Tp), inverse=True), Tp=Tp, nb=nb, needle_blocks=needle_blocks, pool=pool, pairs=d["pairs"]))
print(f"{len(G)} groups used | exp {args.exp}", flush=True)


def assemble(grp, key, N, inject, rope_on, keep_tok=None, pair_npos=None):
    """-> blocks_ctx [N, BS, D] (keys as seen at their position in the context), tgt token positions"""
    src = (grp["K0"] if rope_on else grp["K"])[: grp["nb"] * BS].reshape(grp["nb"], BS, D)
    tgt_src = sorted(grp["needle_blocks"][key])
    others = [next(iter(v)) for k, v in grp["needle_blocks"].items() if k != key]
    bg = [rng.choice(grp["pool"]) for _ in range(N - len(tgt_src) - len(others))]
    items = [("t", i) for i in tgt_src] + [("o", i) for i in others] + [("b", i) for i in bg]
    rng.shuffle(items)
    ctx = torch.stack([src[i] for _, i in items]).clone()
    where = {i: b for b, (k, i) in enumerate(items) if k == "t"}
    if keep_tok is not None:                                                         # single-token needle: neutralise the other needle tokens
        for x in pair_npos:
            x = int(x)
            if x != keep_tok and x // BS in where:
                sb, so = rng.choice(grp["pool"]), rng.randrange(BS)
                ctx[where[x // BS], x % BS] = src[sb, so]
    if inject:
        sink = src[0, 0]
        for b, (k, _) in enumerate(items):
            if k == "b" and rng.random() < 0.25:
                ctx[b, rng.randrange(BS)] = sink
    T = N * BS
    Kt = ctx.reshape(T, D)
    if rope_on:
        Kt = rope(Kt, torch.arange(T))
    toks = [int(x) for x in pair_npos] if pair_npos is not None else sorted({int(x) for p in grp["pairs"] if p["key"] == key for x in p["npos"]})
    if keep_tok is not None:
        toks = [keep_tok]
    tgt = [where[x // BS] * BS + x % BS for x in toks if x // BS in where]
    return Kt, tgt


def query_for(grp, p, T, rope_on):
    q = p["q4"].float()
    if not rope_on:
        return q
    pq = torch.full((q.shape[0],), float(grp["Tp"] + p["i"]))
    return rope(rope(q, pq, inverse=True), torch.full((q.shape[0],), float(T + p["i"])))


class Ctx:
    def __init__(self, Kt, N):
        self.N, self.T, self.Kt = N, N * BS, Kt
        self.blocks = Kt.reshape(N, BS, D)
        self._c = {}

    def get(self, key, fn):
        if key not in self._c:
            self._c[key] = fn()
        return self._c[key]


def minmax(Q, mn, mx):
    return torch.maximum(Q[:, None, :] * mn[None], Q[:, None, :] * mx[None]).sum(-1).amax(0)


def carriers(c, Q, M):
    M = min(M, c.T // 2 + 1)
    S = c.get(("S", M), lambda: quant_ri(torch.fft.rfft(c.Kt, dim=0)[:M]))
    A = torch.einsum("fd,hd->hf", S, Q.to(torch.complex64))
    full = torch.zeros(Q.shape[0], c.T // 2 + 1, dtype=torch.complex64)
    full[:, :M] = A
    return torch.fft.irfft(full, n=c.T, dim=1).reshape(Q.shape[0], c.N, BS).amax(-1).amax(0)


def run_scorers(c, Q, want, timed, fixed_ms=()):
    out = {}
    N, T = c.N, c.T

    def add(name, fn, unit=BS):
        if name in want:
            t0 = time.perf_counter()
            sc = fn()
            out[name] = (sc, unit, (time.perf_counter() - t0) * 1000 if timed else None)

    st = c.get("st", lambda: dict(mean=c.blocks.mean(1), sal=c.blocks[torch.arange(N), c.blocks.norm(dim=-1).argmax(-1)], mn=c.blocks.amin(1), mx=c.blocks.amax(1)))
    pg = c.get("pg", lambda: (c.blocks.reshape(N * 4, BS // 4, D).amin(1), c.blocks.reshape(N * 4, BS // 4, D).amax(1)))
    ell = Q @ c.Kt.T
    add("oracle max-logit", lambda: ell.reshape(Q.shape[0], N, BS).amax(-1).amax(0))
    add("oracle boxcar-8 smoothed", lambda: torch.nn.functional.avg_pool1d(ell[:, None, :], 8, 1, 4)[:, 0, :T].reshape(Q.shape[0], N, BS).amax(-1).amax(0))
    add("A mean/max-norm", lambda: torch.maximum(Q @ st["mean"].T, Q @ st["sal"].T).amax(0))
    add("Quest128 min/max", lambda: minmax(Q, st["mn"], st["mx"]))
    add("Quest32 min/max", lambda: minmax(Q, *pg), BS // 4)
    for rho in (8, 16, 32):
        add(f"carriers 1/{rho} bins", lambda rho=rho: carriers(c, Q, max(2, (T // 2 + 1) // rho)))
    for M in fixed_ms:
        add(f"carriers fixed M={M}", lambda M=M: carriers(c, Q, M))
    return out


def evaluate(scores, unit, tgt_tokens, top_units):
    tgt = sorted({t // unit for t in tgt_tokens})
    s_t = scores[tgt].max()
    others = torch.ones(scores.shape[0], dtype=torch.bool)
    others[tgt] = False
    so = scores[others]
    rank = int((so > s_t).sum()) + 1
    return dict(hit=float(rank <= top_units), rank=rank, z=float((s_t - so.mean()) / (so.std() + 1e-9)))


def logit_pick(grp, p):
    """token of the needle span with the highest real (original-position) logit for this query"""
    npos = [int(x) for x in p["npos"]]
    lg = (p["q4"].float() @ grp["K"][npos].T).amax(0)
    return npos[int(lg.argmax())]


def agg(rs):
    ms = sorted(r["ms"] for r in rs if "ms" in r)
    return dict(n=len(rs), hit=sum(r["hit"] for r in rs) / len(rs), rank=sorted(r["rank"] for r in rs)[len(rs) // 2],
                z=sum(r["z"] for r in rs) / len(rs), ms=ms[len(ms) // 2] if ms else None)


def save_md(title, text):
    with open(args.md, "a") as f:
        f.write(f"\n\n## {title}\n\n{text}\n")
    print(f"appended section '{title}' to {args.md}", flush=True)


t0 = time.time()
res = {}
if args.exp in (1, 2):
    WANT = {"oracle max-logit", "oracle boxcar-8 smoothed", "A mean/max-norm", "Quest128 min/max", "Quest32 min/max", "carriers 1/8 bins", "carriers 1/16 bins", "carriers 1/32 bins"}
    for gi, grp in enumerate(G):
        for key in grp["needle_blocks"]:
            pairs = [p for p in grp["pairs"] if p["key"] == key]
            rng.shuffle(pairs)
            pairs = pairs[: args.max_q]
            for N in (256, 512):
                for cond in ("natural", "sink-injected"):
                    if args.exp == 1:
                        modes = [("span (10 tok)", False), ("1 token", False), ("span (10 tok)+RoPE", True), ("1 token+RoPE", True)]
                    else:
                        modes = [("original offsets", False), ("true RoPE offsets", True)]
                    for mode, rope_on in modes:
                        single = mode.startswith("1 token")
                        shared = None
                        for qi, p in enumerate(pairs):
                            if single or shared is None:
                                keep = logit_pick(grp, p) if single else None
                                Kt, tgt = assemble(grp, key, N, cond == "sink-injected", rope_on, keep, p["npos"] if single else None)
                                c = Ctx(Kt, N)
                                shared = None if single else (c, tgt)
                            else:
                                c, tgt = shared
                            Q = query_for(grp, p, N * BS, rope_on)
                            for name, (sc, unit, ms) in run_scorers(c, Q, WANT, qi > 0 or not single).items():
                                r = evaluate(sc, unit, tgt, TOPB * (BS // unit))
                                if ms is not None:
                                    r["ms"] = ms
                                res.setdefault((N, cond, mode, name), []).append(r)
        print(f"  group {gi + 1}/{len(G)} {grp['id']} done ({time.time() - t0:.0f}s)", flush=True)
    order = ["oracle max-logit", "oracle boxcar-8 smoothed", "A mean/max-norm", "Quest128 min/max", "Quest32 min/max", "carriers 1/8 bins", "carriers 1/16 bins", "carriers 1/32 bins"]
    bytes_blk = {"A mean/max-norm": "512 (fp16)", "Quest128 min/max": "512", "Quest32 min/max": "2048", "carriers 1/8 bins": "2080", "carriers 1/16 bins": "1040", "carriers 1/32 bins": "520"}
    lines = []
    for N in (256, 512):
        for cond in ("natural", "sink-injected"):
            modes = sorted({k[2] for k in res if k[0] == N and k[1] == cond}, key=lambda m: ["span (10 tok)", "1 token", "span (10 tok)+RoPE", "1 token+RoPE", "original offsets", "true RoPE offsets"].index(m))
            lines.append(f"\n**N = {N} blocks ({N * BS:,} tokens), {cond}** - hit@top-16 blocks (median rank), per needle/phase setting; CPU ms per query in the last column of the first setting\n")
            lines.append("| router | bytes/128-tok block | " + " | ".join(modes) + " |")
            lines.append("|---|---|" + "---|" * len(modes))
            for name in order:
                cells = []
                for m in modes:
                    rs = res.get((N, cond, m, name))
                    a = agg(rs) if rs else None
                    cells.append(f"{a['hit']:.3f} (r{a['rank']})" if a else "-")
                lines.append(f"| {name} | {bytes_blk.get(name, 'all keys')} | " + " | ".join(cells) + " |")
            n_q = len(res[(N, cond, modes[0], order[0])])
            lines.append(f"\n({n_q} queries per cell; oracle rows use all keys)")
    text = "\n".join(lines)
    print(text)
    if args.exp == 1:
        save_md("Follow-up 1 - needle width: ~10-token span vs single token (real Qwen3-8B retrieval heads, CPU, top-16 of N blocks)",
                "Single-token needle = the other needle tokens are replaced by random background keys; the kept token is the one with the highest real logit for that query. "
                "`+RoPE` rows re-apply true RoPE phases at 32k/64k positions (see follow-up 2).\n" + text)
    else:
        save_md("Follow-up 2 - true long-range RoPE phases (keys un-rotated and re-rotated at their context position, query at the end)",
                "Same real keys/queries as before; `original offsets` = keys keep the phases of the 4k prompt they came from, `true RoPE offsets` = re-rotated at 32k/64k positions. "
                "The oracle rows show what the exact logits allow under each setting.\n" + text)

else:   # ---------------------------------------------------------------------------------------- experiment 3
    FIXED = (1024, 2048, 4096, 8192)
    WANT = {"oracle max-logit", "oracle boxcar-8 smoothed", "A mean/max-norm", "Quest128 min/max", "Quest32 min/max", "carriers 1/16 bins"} | {f"carriers fixed M={m}" for m in FIXED}
    SIZES = (256, 512, 1024, 2048)
    for gi, grp in enumerate(G):
        for key in grp["needle_blocks"]:
            pairs = [p for p in grp["pairs"] if p["key"] == key]
            rng.shuffle(pairs)
            pairs = pairs[: args.max_q]
            for N in SIZES:
                for cond in ("natural", "sink-injected"):
                    Kt, tgt = assemble(grp, key, N, cond == "sink-injected", True)
                    c = Ctx(Kt, N)
                    for qi, p in enumerate(pairs):
                        Q = query_for(grp, p, N * BS, True)
                        for name, (sc, unit, ms) in run_scorers(c, Q, WANT, qi > 0, FIXED).items():
                            r = evaluate(sc, unit, tgt, TOPB * (BS // unit))
                            if ms is not None:
                                r["ms"] = ms
                            res.setdefault((N, cond, name), []).append(r)
        print(f"  group {gi + 1}/{len(G)} {grp['id']} done ({time.time() - t0:.0f}s)", flush=True)
    MiB = 1024 ** 2
    band = D * 2 + 4                                                                  # INT8 complex per channel + fp32 scale per band
    def state_bytes(name, N):       # bytes per head-layer
        T = N * BS
        if name.startswith("carriers fixed"):
            return int(name.split("M=")[1]) * band
        if name == "carriers 1/16 bins":
            return ((T // 2 + 1) // 16) * band
        return {"A mean/max-norm": N * 512, "Quest128 min/max": N * 512, "Quest32 min/max": N * 2048}.get(name, 0)
    names = ["oracle max-logit", "oracle boxcar-8 smoothed", "A mean/max-norm", "Quest128 min/max", "Quest32 min/max", "carriers 1/16 bins"] + [f"carriers fixed M={m}" for m in FIXED]
    lines = []
    for cond in ("natural", "sink-injected"):
        lines.append(f"\n**{cond}** - for each context length: hit@top-16 / bytes per 128-token block per head-layer / index MiB for the whole model ({LAYERS} layers x {KV_HEADS} KV heads) / CPU ms per query\n")
        lines.append("| router | " + " | ".join(f"{N * BS // 1024}k tokens (N={N})" for N in SIZES) + " |")
        lines.append("|---|" + "---|" * len(SIZES))
        for name in names:
            cells = []
            for N in SIZES:
                rs = res.get((N, cond, name))
                if not rs:
                    cells.append("-"); continue
                a = agg(rs)
                sb = state_bytes(name, N)
                ms = f"{a['ms']:.1f}ms" if a["ms"] is not None else "-"
                mem = f"{sb / N:.0f} B/blk, {sb * LAYERS * KV_HEADS / MiB:.0f} MiB" if sb else "all keys"
                cells.append(f"{a['hit']:.3f} / {mem} / {ms}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    n_q = len(res[(256, "natural", "A mean/max-norm")])
    lines.append(f"\n({n_q} queries per cell; true RoPE offsets; fixed-M rows keep the state constant while T grows, so bins/total-bins shrinks 8x from 32k to 262k)")
    text = "\n".join(lines)
    print(text)
    save_md("Follow-up 3 - fixed-slot (O(1)) index memory vs context length, true RoPE offsets (real Qwen3-8B retrieval heads, CPU)",
            f"Index bytes per head-layer = M bins x (D=128 x 2 B INT8 complex + 4 B scale) = M x {band} B. Quest@128 = 512 B/block, Quest@32 = 2048 B/block, current mean+salient = 512 B/block (fp16). "
            "Whole-model MiB = bytes x 36 layers x 8 KV heads. CPU latency is per query (4 query heads), steady state, indicative only.\n" + text)
if args.raw:
    json.dump({"|".join(map(str, k)): v for k, v in res.items()}, open(args.raw, "w"))

