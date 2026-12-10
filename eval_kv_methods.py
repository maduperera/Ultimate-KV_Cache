"""
eval_kv_methods.py - matched KV-cache method comparison inside ALL layers of a dense model (Llama-3 / Qwen3), CPU or GPU.

The full model is run layer by layer from the safetensors shards (so an 8B model fits an 8 GB laptop on CPU, and
a 4B model runs on one GPU). Protocol (decode-time compression, standard for KV-compression studies):
  * exact prefill of the whole sequence -> baseline logits and the exact prefix K/V of every layer ("host RAM");
  * the last M tokens are scored/decoded teacher-forced; in EVERY layer they attend to the prefix through each
    method's compressed representation. Each decoded token routes/promotes its own blocks, per KV head.
Metrics: WikiText perplexity (paired dNLL +- s.e., KL, top-1) | needle code accuracy | exact GPU/host bytes and
host->GPU bytes per decoded token (from tensor byte counts, checked against the closed-form formula).

Examples
  python3 -u eval_kv_methods.py --model llama3-8b --task wikitext --lengths 8000 --M 192
  python3 -u eval_kv_methods.py --model qwen3-8b  --task needle   --lengths 8100
  python3 -u eval_kv_methods.py --model qwen3-4b-2507 --device cuda --task wikitext --lengths 8192 32768 65536 131072 262000 --windows 4
"""
import argparse, glob, json, math, os, random, time, urllib.request
import torch, torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

import kv_methods as KM
from kv_methods import (ExactKV, Int4Full, WindowInt4, QuestInt4, HierQuest, NestedRIF, match_quest, match_recent,
                        total_gpu_bytes, GEOM_DEFAULT, GEOM_SCALED, MiB)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="llama3-8b")
ap.add_argument("--task", choices=["wikitext", "needle"], default="wikitext")
ap.add_argument("--lengths", type=int, nargs="+", default=[8000])
ap.add_argument("--windows", type=int, default=1, help="wikitext windows / needle prompts per length")
ap.add_argument("--M", type=int, default=192, help="scored tokens (wikitext); needle uses the answer length")
ap.add_argument("--methods", default="exact,int4,quest_d,quest_s,nested_d,nested_s,plain_d,plain_s,hier_d,hier_s")
ap.add_argument("--device", default="cpu")
ap.add_argument("--depth-sets", default="0.15,0.45,0.75", help="needle depths per prompt; ';' separates prompts")
ap.add_argument("--sanity-prompt", default=None, help="print top-5 next tokens of this prompt and exit")
ap.add_argument("--out", default=None, help="write JSON results here")
ap.add_argument("--diag", action="store_true", help="needle routing diagnostic: router recall, residual share, attention-output error (needs method 'exact')")
args = ap.parse_args()
DEV = torch.device(args.device)
GPU = DEV.type == "cuda"
CDT = torch.bfloat16 if GPU else torch.float32           # prefill compute dtype
hub = os.path.expanduser("~/.cache/huggingface/hub")

MODELS = {
    "llama3-8b": dict(repo="meta-llama/Meta-Llama-3-8B-Instruct", tok="unsloth/llama-3-8b-Instruct", layers=32, H=8, QH=32,
                      hidden=4096, theta=500000.0, eps=1e-5, qk_norm=False, bos=128000,
                      user="<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n",
                      asst="<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"),
    "qwen3-8b": dict(repo="Qwen/Qwen3-8B", tok="Qwen/Qwen3-8B", layers=36, H=8, QH=32, hidden=4096, theta=1000000.0,
                     eps=1e-6, qk_norm=True, bos=None, user="<|im_start|>user\n",
                     asst="<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),          # enable_thinking=False
    "qwen3-4b-2507": dict(repo="Qwen/Qwen3-4B-Instruct-2507", tok="Qwen/Qwen3-4B-Instruct-2507", layers=36, H=8, QH=32,
                          hidden=2560, theta=5000000.0, eps=1e-6, qk_norm=True, bos=None, user="<|im_start|>user\n",
                          asst="<|im_end|>\n<|im_start|>assistant\n"),
}
S = MODELS[args.model]
L, H, QH, D = S["layers"], S["H"], S["QH"], 128
G = QH // H
KM.configure(H, L)


def local_snapshot(repo, patterns):
    g = glob.glob(f"{hub}/models--{repo.replace('/', '--')}/snapshots/*")
    if g and glob.glob(g[0] + "/config.json"):
        return g[0]
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, allow_patterns=patterns)


wd = local_snapshot(S["repo"], ["*.safetensors", "*.json", "merges.txt", "vocab.json"])
tok = AutoTokenizer.from_pretrained(local_snapshot(S["tok"], ["*.json", "merges.txt", "vocab.json", "tokenizer*"]))
if os.path.exists(f"{wd}/model.safetensors.index.json"):
    wm = json.load(open(f"{wd}/model.safetensors.index.json"))["weight_map"]
else:
    f0 = safe_open(f"{wd}/model.safetensors", framework="pt", device="cpu")
    wm = {k: "model.safetensors" for k in f0.keys()}
sh = {f: safe_open(f"{wd}/{f}", framework="pt", device="cpu") for f in set(wm.values())}
_wc = {}


def gw(name):
    if name in _wc:
        return _wc[name]
    t = sh[wm[name]].get_tensor(name).to(DEV)
    if GPU:
        _wc[name] = t
    return t


# ------------------------------------------------------------------ corpus / prompts
_corp = {}


def corpus(need):
    key = need > 250_000
    if key not in _corp:
        name = "wikitext-103-raw-v1/train-00000-of-00002.parquet" if key else "wikitext-2-raw-v1/test-00000-of-00001.parquet"
        pq = f"/tmp/{name.replace('/', '_')}"
        if not os.path.exists(pq):
            urllib.request.urlretrieve(f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/{name}", pq)
        import pandas as pd
        text = "".join(pd.read_parquet(pq)["text"].tolist())[: (12_000_000 if key else None)]
        _corp[key] = tok.encode(text, add_special_tokens=False)
    return _corp[key]


def wikitext_window(T, w):
    ids = corpus(T * (w + 1))
    bos = [S["bos"]] if S["bos"] is not None else []
    start = (w * T) % max(1, len(ids) - T)
    return torch.tensor(bos + ids[start:start + T - len(bos)]), T - args.M, None, None


def needle_prompt(target, w):
    depths = [float(x) for x in args.depth_sets.split(";")[w % len(args.depth_sets.split(";"))].split(",")]
    rng = random.Random(1000 + w)
    names = ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO"][: len(depths)]
    words = ["ZEPHYR", "KRYPTON", "OMEGA", "NEBULA", "QUASAR", "TUNDRA", "VORTEX", "HELIX"]
    codes = {n: f"{chr(65 + rng.randrange(26))}{chr(65 + rng.randrange(26))}-{rng.randrange(1000, 9999)}-{rng.choice(words)}" for n in names}
    filler = corpus(target + 2000)
    off = (w * 37001) % max(1, len(filler) - target - 10)
    head = S["user"] + f"Below is a long document. {len(names)} secret project codes are hidden inside it. Remember them.\n\n"
    tail = f"\n\nNow list the secret codes for {', '.join(names)}." + S["asst"]
    answer = "\n".join(f"{k}: {v}" for k, v in codes.items())
    F_total = target - 260
    bounds = [0.0] + depths + [1.0]
    for _ in range(8):
        text, pos = head, off
        for i in range(len(bounds) - 1):
            n = int(F_total * (bounds[i + 1] - bounds[i]))
            text += tok.decode(filler[pos:pos + n]); pos += n
            if i < len(names):
                text += f"\n\nThe secret code for Project {names[i]} is {codes[names[i]]}.\n\n"
        full = text + tail + answer
        enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
        if len(enc["input_ids"]) <= target:
            break
        F_total -= (len(enc["input_ids"]) - target) + 8
    offs = enc["offset_mapping"]
    a0 = next(i for i, (s, e) in enumerate(offs) if s >= len(text + tail))
    meta = dict(depths=depths, needle={}, needle_idx={}, code_idx={})
    for k, c in codes.items():
        ns = full.find(c); ne = ns + len(c)
        meta["needle"][k] = next(i for i, (s, e) in enumerate(offs) if e > ns and s < ne)
        meta["needle_idx"][k] = [i for i, (s, e) in enumerate(offs) if e > ns and s < ne]
        cs = full.rfind(c); ce = cs + len(c)
        meta["code_idx"][k] = [i for i, (s, e) in enumerate(offs) if e > cs and s < ce and i >= a0]
    return torch.tensor(enc["input_ids"]), a0, meta, None


# ------------------------------------------------------------------ numerics helpers
def rms(x, w, eps):
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()


rot = lambda z: torch.cat([-z[..., D // 2:], z[..., :D // 2]], -1)
SC = 1.0 / math.sqrt(D)
_rope = {}


def rope_tables(T):
    if T not in _rope:
        inv = 1.0 / (S["theta"] ** (torch.arange(0, D, 2, device=DEV).float() / D))
        fr = torch.outer(torch.arange(T, device=DEV).float(), inv)
        emb = torch.cat([fr, fr], -1)
        _rope.clear(); _rope[T] = (emb.cos(), emb.sin())
    return _rope[T]


def qkv(x, W, n, cos, sin):
    """x [n, hidden] float32 -> q [n,QH,D], k [n,H,D], v [n,H,D] float32 (Q/K-norm before RoPE for Qwen3)."""
    xc = x.to(CDT) if n > 4096 else x
    q = (xc @ W["q"].T.to(xc.dtype)).float().view(n, QH, D)
    k = (xc @ W["k"].T.to(xc.dtype)).float().view(n, H, D)
    v = (xc @ W["v"].T.to(xc.dtype)).float().view(n, H, D)
    if S["qk_norm"]:
        q, k = rms(q, W["qn"], S["eps"]), rms(k, W["kn"], S["eps"])
    return q * cos[:, None] + rot(q) * sin[:, None], k * cos[:, None] + rot(k) * sin[:, None], v


def prefill_attn(q, k, v, T):
    """q [QH,T,D], k/v [H,T,D] float32 -> [QH,T,D] exact causal attention."""
    ke, ve = k.repeat_interleave(G, 0), v.repeat_interleave(G, 0)
    if GPU:
        return F.scaled_dot_product_attention(q[None].to(CDT), ke[None].to(CDT), ve[None].to(CDT), is_causal=True)[0].float()
    out = torch.empty_like(q)
    for s in range(0, T, 512):
        e = min(s + 512, T)
        sc = torch.einsum("hqd,hkd->hqk", q[:, s:e], ke[:, :e]) * SC
        mask = torch.arange(e, device=DEV)[None, :] <= torch.arange(s, e, device=DEV)[:, None]
        out[:, s:e] = torch.einsum("hqk,hkd->hqd", sc.masked_fill(~mask, float("-inf")).softmax(-1), ve[:, :e])
    return out


def layer_weights(l):
    p = f"model.layers.{l}"
    W = {n: gw(f"{p}.self_attn.{n}_proj.weight") for n in "qkvo"}
    if S["qk_norm"]:
        W["qn"], W["kn"] = gw(f"{p}.self_attn.q_norm.weight"), gw(f"{p}.self_attn.k_norm.weight")
    W["ln1"], W["ln2"] = gw(f"{p}.input_layernorm.weight"), gw(f"{p}.post_attention_layernorm.weight")
    W["gate"], W["up"], W["down"] = [gw(f"{p}.mlp.{n}_proj.weight") for n in ("gate", "up", "down")]
    if not GPU:
        W = {k: v.float() for k, v in W.items()}
    return W


def mlp(h, W, chunk):
    eps = S["eps"]
    outs = []
    for c in range(0, h.shape[0], chunk):
        y = rms(h[c:c + chunk], W["ln2"], eps).to(CDT if h.shape[0] > 4096 else torch.float32)
        gt, up, dn = W["gate"].to(y.dtype), W["up"].to(y.dtype), W["down"].to(y.dtype)
        outs.append(((F.silu(y @ gt.T) * (y @ up.T)) @ dn.T).float())
    return h + torch.cat(outs)


# ------------------------------------------------------------------ method factory
NAMES = {"exact": "exact_stream (sanity)", "window": "window int4 (64+960)", "int4": "packed 4-bit KV (full)",
         "quest_d": "Quest+int4 @ default budget", "quest_s": "Quest+int4 @ scaled budget",
         "nested_d": "Nested spectral default", "nested_s": "Nested spectral scaled",
         "plain_d": "Plain-4bit pyramid default", "plain_s": "Plain-4bit pyramid scaled",
         "hier_d": "Hier-Quest default", "hier_s": "Hier-Quest scaled",
         "nested_sh_d": "Nested FP32-shadow default", "nested_sh_s": "Nested FP32-shadow scaled",
         "nested_nores_d": "Nested meansal, residual dropped", "nested_nores_s": "Nested meansal, residual dropped (scaled)",
         "nested_unit_d": "Nested meansal, residual weight 1", "nested_unit_s": "Nested meansal, residual weight 1 (scaled)",
         "hyb_d": "Hybrid: min/max routing + RIF residual", "hyb_s": "Hybrid: min/max routing + RIF residual (scaled)",
         "hyb_unit_d": "Hybrid: min/max routing + residual weight 1", "hyb_unit_s": "Hybrid: min/max + residual weight 1 (scaled)"}
GEOM = {"d": GEOM_DEFAULT, "s": GEOM_SCALED}
cfg = {}


def build_cfg(Kh, Vh):
    cfg.clear()
    Tp = Kh.shape[0]
    for key in "ds":
        nd = NestedRIF(Kh, Vh, topk=16, **GEOM[key])
        bud, prom = total_gpu_bytes(nd), nd.promoted_tokens()
        cfg["budget_" + key] = bud
        cfg["quest_" + key] = match_quest(Kh, Vh, bud, prom)
        cfg["plain_" + key] = match_recent(lambda R: NestedRIF(Kh, Vh, topk=16, store="plain", **{**GEOM[key], "recent": R}), bud, Tp)
        cfg["hier_" + key] = match_recent(lambda R: HierQuest(Kh, Vh, topk=16, **{**GEOM[key], "recent": R}), bud, Tp)
    print("matched configs:", {k: v for k, v in cfg.items()}, flush=True)


def make(name, Kh, Vh):
    if name == "exact": return ExactKV(Kh, Vh)
    if name == "window": return WindowInt4(Kh, Vh, 64, 960)
    if name == "int4": return Int4Full(Kh, Vh)
    k = name[-1]
    if name.startswith("nested_sh"): return NestedRIF(Kh, Vh, topk=16, store="shadow", **GEOM[k])
    if name.startswith("nested_nores"): return NestedRIF(Kh, Vh, topk=16, residual="drop", **GEOM[k])
    if name.startswith("nested_unit"): return NestedRIF(Kh, Vh, topk=16, residual="unit", **GEOM[k])
    if name.startswith("hyb_unit"): return NestedRIF(Kh, Vh, topk=16, route="minmax", residual="unit", **GEOM[k])
    if name.startswith("hyb"): return NestedRIF(Kh, Vh, topk=16, route="minmax", **GEOM[k])
    if name.startswith("quest"): return QuestInt4(Kh, Vh, sink=64, **cfg["quest_" + k])
    if name.startswith("nested"): return NestedRIF(Kh, Vh, topk=16, **GEOM[k])
    if name.startswith("plain"): return NestedRIF(Kh, Vh, topk=16, store="plain", **{**GEOM[k], "recent": cfg["plain_" + k]})
    if name.startswith("hier"): return HierQuest(Kh, Vh, topk=16, **{**GEOM[k], "recent": cfg["hier_" + k]})
    raise ValueError(name)


# ------------------------------------------------------------------ one pass (one window / prompt)
DIAG, CUR_T, THR = [], [0], float(os.environ.get("DIAG_THR", "0.10"))
DUMP_PATH, DUMP, CUR_W = os.environ.get("DUMP_PATH"), {}, [0]


def region_of(pos, bounds):
    lo3, hi3, rec_lo = bounds
    return "head" if pos < lo3 else ("tier3(128-tok blocks)" if pos < hi3 else ("tier2(16-tok blocks)" if pos < rec_lo else "recent"))


def diag_layer(l, qs, ks_, vs_, Kpre, Vpre, methods, names, meta, a0, s0):
    """Open-loop routing diagnostic on the EXACT stream's queries that predict the answer's code tokens.
    For retrieval-relevant (head, query) pairs (exact attention puts >= THR of its mass on the needle tokens): did each
    router's promoted-block set + always-visible window contain the needle tokens (hit / mass-weighted recall), how far is each
    method's attention output from exact (cosine / relative L2), and which share of the softmax mass sits on the coarse residual."""
    Tp = Kpre.shape[0]
    ref = next((methods[0][i] for i in range(len(names)) if isinstance(methods[0][i], NestedRIF)), None)
    for g in range(H):
        for key, cidx in meta["code_idx"].items():
            npos = torch.tensor(meta["needle_idx"][key], device=DEV)
            region = region_of(int(npos[0]), ref.bounds) if ref is not None else "?"
            for a in cidx:
                i = a - 1 - s0
                if i < 0:
                    continue
                q4 = qs[i, g * G:(g + 1) * G]
                Kall, Vall = torch.cat([Kpre[:, g], ks_[:i + 1, g]]), torch.cat([Vpre[:, g], vs_[:i + 1, g]])
                p = ((q4 @ Kall.T) * SC).softmax(-1)
                nm = p[:, npos].sum(-1)
                if float(nm.mean()) < THR:
                    continue
                o_ex = p @ Vall
                if DUMP_PATH:                                    # save real (Q, K) of retrieval head-query pairs for offline router experiments
                    d = DUMP.setdefault((CUR_W[0], l, g), dict(K=Kpre[:, g].cpu(), pairs=[]))
                    d["pairs"].append(dict(q4=q4.cpu(), npos=npos.cpu(), key=key, i=int(i), nmass=float(nm.mean())))
                for mi, n in enumerate(names):
                    m = methods[g][mi]
                    if n == "exact":
                        continue
                    rec = dict(T=CUR_T[0], name=n, region=region, layer=l, nmass=float(nm.mean()))
                    if hasattr(m, "positions_for"):
                        pos, win = m.positions_for(q4)
                        sel = torch.zeros(Tp, dtype=torch.bool, device=DEV)
                        sel[pos] = True; sel[win] = True
                        rec["hit"] = float(sel[npos].any())
                        rec["mass_rec"] = float(p[:, npos][:, sel[npos]].sum() / nm.sum())
                        rec["exact_unsel"] = float(p[:, :Tp][:, ~sel].sum(-1).mean())
                    o, _ = m.attend(q4, ks_[:i + 1, g], vs_[:i + 1, g])
                    rec["cos"] = float(F.cosine_similarity(o, o_ex, dim=-1).mean())
                    rec["rel"] = float(((o - o_ex).norm(dim=-1) / o_ex.norm(dim=-1)).mean())
                    if getattr(m, "last_stats", None):
                        rec["resid"] = m.last_stats["residual_share"]
                    DIAG.append(rec)


def summarize_diag(T):
    out, rows = [], [r for r in DIAG if r["T"] == T]
    for region in sorted({r["region"] for r in rows}) + ["ALL"]:
        for n in dict.fromkeys(r["name"] for r in rows):
            rs = [r for r in rows if r["name"] == n and (region == "ALL" or r["region"] == region)]
            if not rs:
                continue
            mean = lambda k, w=None: (sum(r[k] * (r["nmass"] if w else 1) for r in rs if k in r) / max(1e-9, sum((r["nmass"] if w else 1) for r in rs if k in r))) if any(k in r for r in rs) else None
            out.append(dict(region=region, method=n, pairs=len(rs), hit=mean("hit"), mass_recall=mean("mass_rec", 1), cos=mean("cos"), rel=mean("rel"),
                            resid_share=mean("resid"), exact_unsel_mass=mean("exact_unsel")))
    return out


def print_diag(T):
    rows = summarize_diag(T)
    if not rows:
        print(f"[diag T={T}] no retrieval-relevant (head, query) pairs found"); return rows
    print(f"\n[routing diagnostic T={T}] retrieval-relevant (head,query) pairs = exact attention puts >= {THR:.0%} of its mass on the needle tokens; "
          f"hit = needle block promoted (or in window); mass-recall = share of the needle's exact attention mass that is in promoted/window tokens;\n"
          f"cos/rel = attention output vs exact; resid = softmax mass on coarse residual summaries (exact mass on tokens outside promoted+window shown as 'unsel')")
    print(f"{'needle region':<24} {'method':<46} {'pairs':>6} {'hit':>6} {'mass-rec':>9} {'cos':>7} {'relL2':>7} {'resid':>7} {'unsel':>7}")
    f = lambda v: "   -  " if v is None else f"{v:6.3f}"
    for r in rows:
        print(f"{r['region']:<24} {NAMES.get(r['method'], r['method']):<46} {r['pairs']:>6} {f(r['hit'])} {f(r['mass_recall'])}  {f(r['cos'])} {f(r['rel'])} {f(r['resid_share'])} {f(r['exact_unsel_mass'])}")
    return rows


def run_pass(ids, a0, names, meta=None):
    T, s0 = len(ids), a0 - 1
    Mst, Tp = T - a0, s0
    cos, sin = rope_tables(T)
    NS = len(names)
    gpu_state, gpu_buf, host_tot, xfer_tot, t_att, promoted = [0] * NS, [0] * NS, [0] * NS, [0] * NS, [0.0] * NS, [0] * NS
    t0 = time.perf_counter()
    t_pref = 0.0
    if GPU:
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        emb = gw("model.embed_tokens.weight")
        h_base = emb[ids.to(DEV)].float()
        h_st = [emb[ids[s0:s0 + Mst].to(DEV)].float() for _ in names]
        for l in range(L):
            tl = time.perf_counter()
            W = layer_weights(l)
            tp0 = time.perf_counter()
            x = rms(h_base, W["ln1"], S["eps"])
            q, k, v = qkv(x, W, T, cos, sin)
            a = prefill_attn(q.permute(1, 0, 2).contiguous(), k.permute(1, 0, 2).contiguous(), v.permute(1, 0, 2).contiguous(), T)
            h_base = h_base + (a.permute(1, 0, 2).reshape(T, -1).to(CDT if T > 4096 else torch.float32) @ W["o"].T.to(CDT if T > 4096 else torch.float32)).float()
            h_base = mlp(h_base, W, 8192 if GPU else 1024)
            Kpre, Vpre = k[:Tp].clone(), v[:Tp].clone()
            del x, q, k, v, a
            if GPU:
                torch.cuda.synchronize()
            t_pref += time.perf_counter() - tp0
            Wf = {k_: v_.float() for k_, v_ in W.items()} if GPU else W        # stream pass in float32
            methods = []
            for g in range(H):
                if l == 0 and g == 0 and any(n not in ("exact", "window", "int4") for n in names):
                    build_cfg(Kpre[:, 0], Vpre[:, 0])
                methods.append([make(n, Kpre[:, g], Vpre[:, g]) for n in names])
            if args.diag:
                for g in range(H):
                    for m_ in methods[g]:
                        if hasattr(m_, "collect"):
                            m_.collect = True
            for si in range(NS):
                gpu_state[si] += sum(methods[g][si].gpu_bytes() for g in range(H))
                gpu_buf[si] = max(gpu_buf[si], sum(methods[g][si].buffer_bytes() for g in range(H)))
                host_tot[si] += sum(methods[g][si].host_bytes() for g in range(H))
                promoted[si] = methods[0][si].promoted_tokens()
            cs_, sn_ = cos[s0:s0 + Mst], sin[s0:s0 + Mst]
            for si in range(NS):
                h = h_st[si]
                qs, ks_, vs_ = qkv(rms(h, Wf["ln1"], S["eps"]), Wf, Mst, cs_, sn_)
                if args.diag and names[si] == "exact" and meta is not None:
                    diag_layer(l, qs, ks_, vs_, Kpre, Vpre, methods, names, meta, a0, s0)
                out = torch.empty(Mst, QH, D, device=DEV)
                ta = time.perf_counter()
                for i in range(Mst):
                    for g in range(H):
                        o, xb = methods[g][si].attend(qs[i, g * G:(g + 1) * G], ks_[:i + 1, g], vs_[:i + 1, g])
                        out[i, g * G:(g + 1) * G] = o
                        xfer_tot[si] += xb
                if GPU:
                    torch.cuda.synchronize()
                t_att[si] += time.perf_counter() - ta
                h = h + out.reshape(Mst, -1) @ Wf["o"].T
                h_st[si] = mlp(h, Wf, 4096)
            del W, Wf, methods
            if l % 4 == 0 or l == L - 1:
                print(f"  layer {l:>2d}/{L - 1} | {time.perf_counter() - tl:5.1f}s | elapsed {(time.perf_counter() - t0) / 60:5.1f} min", flush=True)
        nw = gw("model.norm.weight")
        hs = torch.cat([rms(h_base[s0:s0 + Mst], nw, S["eps"])] + [rms(h, nw, S["eps"]) for h in h_st])
        lm = gw("lm_head.weight") if "lm_head.weight" in wm else emb
        step = 16032
        logits = torch.cat([hs @ lm[i:i + step].float().T for i in range(0, lm.shape[0], step)], dim=1).view(1 + NS, Mst, -1)
    return logits, dict(gpu_state=gpu_state, gpu_buf=gpu_buf, host=host_tot, xfer=xfer_tot, t_att=t_att, promoted=promoted, Mst=Mst, Tp=Tp,
                        t_prefill=t_pref, peak_vram=(torch.cuda.max_memory_allocated() / MiB if GPU else 0.0))


# ------------------------------------------------------------------ driver
if args.sanity_prompt:
    ids = torch.tensor(tok.encode(args.sanity_prompt, add_special_tokens=False) + tok.encode(" ", add_special_tokens=False)[:1])
    logits, _ = run_pass(ids, len(ids) - 1, ["exact"])
    lp = logits[0, 0].log_softmax(-1)
    print("top-5 next tokens:", [(tok.decode([i]), round(p.exp().item(), 3)) for p, i in zip(*lp.topk(5))])
    raise SystemExit

names = args.methods.split(",")
if args.diag:
    assert args.task == "needle" and "exact" in names, "--diag needs --task needle and method 'exact'"
results = []
for T in args.lengths:
    acc = {n: dict(nll=[], dnll=[], kl=[], agree=[], cacc=[], first=[], cos=[], by_depth={}) for n in names}
    base_nll_all, base_acc_c, base_acc_f, last = [], [], [], None
    for w in range(args.windows):
        ids, a0, meta, _ = wikitext_window(T, w) if args.task == "wikitext" else needle_prompt(T, w)
        Tn = len(ids)
        targets = ids[a0:Tn].to(DEV)
        print(f"\n=== {args.model} | {args.task} | T={Tn} | window {w + 1}/{args.windows} | scored/answer tokens {Tn - a0} ===", flush=True)
        CUR_T[0], CUR_W[0] = T, w
        logits, info = run_pass(ids, a0, names, meta)
        last = info
        if DUMP_PATH:                                    # per-prompt dump: nothing is lost if the run is interrupted
            torch.save(DUMP, DUMP_PATH)
        base_lp = logits[0].log_softmax(-1)
        bpred = base_lp.argmax(-1)
        bnll = -base_lp.gather(-1, targets[:, None]).squeeze(-1)
        if args.task == "wikitext":
            base_nll_all.append(bnll.cpu())
        else:
            okb = (bpred == targets)
            for key, idxs in meta["code_idx"].items():
                rel = [i - a0 for i in idxs]
                base_acc_c.append(okb[rel].float().mean().item()); base_acc_f.append(float(okb[rel[0]]))
        for si, n in enumerate(names):
            lg = logits[si + 1]
            lp = lg.log_softmax(-1)
            A = acc[n]
            if args.task == "wikitext":
                nll = -lp.gather(-1, targets[:, None]).squeeze(-1)
                A["nll"].append(nll.cpu()); A["dnll"].append((nll - bnll).cpu())
                A["kl"].append((base_lp.exp() * (base_lp - lp)).sum(-1).cpu()); A["agree"].append((lp.argmax(-1) == bpred).float().cpu())
            else:
                pred = lg.argmax(-1)
                ok = (pred == targets)
                for key, idxs in meta["code_idx"].items():
                    rel = [i - a0 for i in idxs]
                    d = round(meta["needle"][key] / Tn, 2)
                    A["by_depth"].setdefault(d, []).append(float(ok[rel].float().mean()))
                    A["cacc"].append(ok[rel].float().mean().item()); A["first"].append(float(ok[rel[0]]))
                A["agree"].append((pred == bpred).float().mean().item())
                A["cos"].append(F.cosine_similarity(lg.flatten(), logits[0].flatten(), dim=0).item())
        del logits, base_lp
    # ---- table
    fp16 = last["Tp"] * L * H * D * 4 / MiB
    print("\n" + "=" * 168)
    print(f"{args.model} | task={args.task} | T={T} | {args.windows} window(s) | prefix {last['Tp']} tokens compressed in every layer | "
          f"GPU/host = byte counts of stored tensors, whole model ({H} kv heads x {L} layers, one fetch buffer)")
    hdr = f"{'variant':<30} {'GPU MiB':>8} {'vs fp16':>8} {'host MiB':>9} {'xfer MiB/tok':>12} {'formula':>9}"
    hdr += f" {'PPL':>8} {'dPPL':>7} {'dNLL +- s.e.':>17} {'KL':>8} {'top1':>6}" if args.task == "wikitext" else f" {'code acc':>8} {'1st-tok':>8} {'agree':>7} {'logit cos':>9}"
    print(hdr + f" {'attend s':>9}")
    row0 = f"{'EXACT baseline (fp16 KV)':<30} {fp16:>8.1f} {1.0:>7.1f}x {0.0:>9.1f} {0.0:>12.2f} {'-':>9}"
    if args.task == "wikitext":
        bn = torch.cat(base_nll_all)
        row0 += f" {bn.mean().exp().item():>8.3f} {0.0:>+6.2f}% {0.0:>+9.4f}+-0.0000 {0.0:>8.4f} {100.0:>5.1f}%"
    else:
        row0 += f" {100 * sum(base_acc_c) / len(base_acc_c):>7.1f}% {100 * sum(base_acc_f) / len(base_acc_f):>7.1f}% {100.0:>6.1f}% {1.0:>9.4f}"
    print(row0 + f" {0:>8.0f}s")
    out_rows = []
    for si, n in enumerate(names):
        A = acc[n]
        gm = (last["gpu_state"][si] + last["gpu_buf"][si]) / MiB
        xf = last["xfer"][si] / last["Mst"] / MiB
        form = last["promoted"][si] * 160 * H * L / MiB
        line = f"{NAMES[n]:<30} {gm:>8.1f} {fp16 / gm:>7.1f}x {last['host'][si] / MiB:>9.1f} {xf:>12.2f} {form:>9.2f}"
        rec = dict(method=n, gpu_mib=gm, host_mib=last["host"][si] / MiB, xfer_mib_per_token=xf, xfer_formula_mib=form)
        if args.task == "wikitext":
            nll, dn = torch.cat(A["nll"]), torch.cat(A["dnll"])
            ppl, bppl = nll.mean().exp().item(), torch.cat(base_nll_all).mean().exp().item()
            kl, ag = torch.cat(A["kl"]).mean().item(), torch.cat(A["agree"]).mean().item()
            line += f" {ppl:>8.3f} {100 * (ppl / bppl - 1):>+6.2f}% {dn.mean().item():>+9.4f}+-{dn.std().item() / math.sqrt(len(dn)):.4f} {kl:>8.4f} {100 * ag:>5.1f}%"
            rec.update(ppl=ppl, dppl_pct=100 * (ppl / bppl - 1), dnll=dn.mean().item(), dnll_se=dn.std().item() / math.sqrt(len(dn)), kl=kl, top1=ag)
        else:
            ca, fr_, ag, cs = (sum(A[k]) / len(A[k]) for k in ("cacc", "first", "agree", "cos"))
            line += f" {100 * ca:>7.1f}% {100 * fr_:>7.1f}% {100 * ag:>6.1f}% {cs:>9.4f}"
            rec.update(code_acc=ca, first_tok=fr_, agree=ag, logit_cos=cs, by_depth={str(k): sum(v) / len(v) for k, v in sorted(A["by_depth"].items())})
        print(line + f" {last['t_att'][si]:>8.0f}s")
        out_rows.append(rec)
    if args.task == "needle":
        print("code accuracy by needle depth:", {NAMES[n]: {d: round(sum(v) / len(v), 2) for d, v in sorted(acc[n]['by_depth'].items())} for n in names})
    for si, n in enumerate(names):
        if last["promoted"][si]:
            meas, form = last["xfer"][si] / last["Mst"], last["promoted"][si] * 160 * H * L
            print(f"transfer check {NAMES[n]:<30}: measured {meas:>12.0f} B/token | formula {form:>12.0f} B/token | {'MATCH' if abs(meas - form) < 1e-6 else 'MISMATCH'}")
    print("packed 4-bit per token per kv head (K+V): 160 B (64 data + 8 scale + 8 zero per tensor) = 31.2% of fp16", flush=True)
    print(f"exact prefill of the full sequence, all {L} layers (last window): {last['t_prefill']:.1f} s | peak GPU memory allocated: {last['peak_vram']:.0f} MiB", flush=True)
    results.append(dict(T=T, rows=out_rows, fp16_mib=fp16, matched={k: v for k, v in cfg.items()}, t_prefill_s=last["t_prefill"], peak_vram_mib=last["peak_vram"], windows=args.windows))
    if args.diag:
        results[-1]["diag"] = print_diag(T)
if args.out:
    json.dump(dict(model=args.model, task=args.task, args=vars(args), results=results), open(args.out, "w"), indent=1, default=str)
if DUMP_PATH:
    torch.save(DUMP, DUMP_PATH)
    print(f"dumped {sum(len(v['pairs']) for v in DUMP.values())} retrieval pairs over {len(DUMP)} (prompt, layer, head) -> {DUMP_PATH}", flush=True)
