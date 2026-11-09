"""
Spectral Block-Index Retrieval Test (Kalpana-RIF as a GPU-resident index).

Question this answers:
  If the full KV cache lives off-GPU and only a small per-block "signature" stays on the GPU,
  how often does the signature pick the block that actually contains the needle?
  And do RIF spectral signatures beat existing, simpler signatures at equal memory?

Setup:
  - Model: Qwen2.5-0.5B-Instruct (32K context), real post-RoPE keys/queries from all 24 layers.
  - Haystack: real WikiText-103 text. Needle: a passkey sentence inserted at a chosen depth.
  - Blocks of 64 tokens. For each block and KV head we store a signature; the final query
    (the token right before the answer) scores every block; scores are z-normalised per head
    and summed over all heads/layers; we check the rank of the block(s) holding the needle.

Signatures compared (memory per block per KV head, in units of head_dim floats):
  oracle      : exact max_t q.k_t over the block (needs all 64 keys = 64 units) -> upper bound
  mean        : q . mean(k)                        (1 unit)  [InfLLM-style representative]
  quest       : sum_c max(q_c*max_c, q_c*min_c)    (2 units) [Quest]
  subblock4   : max over 4 contiguous sub-block means  (4 units)
  subblock8   : max over 8 contiguous sub-block means  (8 units)
  rif_b2      : RIF low-pass, 2 complex bands  (3 units)  -> reconstruct k~_m, score max_m q.k~_m
  rif_b4      : RIF low-pass, 4 complex bands  (7 units)
  rif_b8      : RIF low-pass, 8 complex bands  (15 units)
"""
import os, sys, math, time, json, glob
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

torch.set_num_threads(4)
torch.manual_seed(0)
BLOCK = 64
CHUNK = 1024
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
LENGTHS = [int(x) for x in os.environ.get("LENGTHS", "4096,8192,16384").split(",")]
DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]

tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, local_files_only=True, attn_implementation="sdpa")
model.eval()
cfg = model.config
L, HQ, HKV = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
D = cfg.hidden_size // HQ
G = HQ // HKV

# ---------------- haystack text ----------------
pq = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--wikitext/snapshots/*/wikitext-103-raw-v1/validation-*.parquet"))[0]
wiki = " ".join(t.strip() for t in pd.read_parquet(pq)["text"].tolist() if len(t.strip()) > 40)
wiki_ids = tok(wiki, add_special_tokens=False)["input_ids"]

NEEDLE = " The secret passkey for Project Kalpana is 7492-OMEGA. Remember it. "
ANSWER = "7492-OMEGA"
pre_ids = tok("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nRead the document and answer the question.\n\n", add_special_tokens=False)["input_ids"]
post_ids = tok("\n\nQuestion: What is the secret passkey for Project Kalpana?<|im_end|>\n<|im_start|>assistant\nThe secret passkey for Project Kalpana is", add_special_tokens=False)["input_ids"]
needle_ids = tok(NEEDLE, add_special_tokens=False)["input_ids"]

# ---------------- capture final-token queries via hooks ----------------
captured_q = {}
def make_hook(li):
    def hook(module, args, kwargs):
        h = kwargs.get("hidden_states", args[0] if args else None)
        cos, sin = kwargs["position_embeddings"]
        q = module.q_proj(h).view(*h.shape[:-1], -1, D).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        captured_q[li] = q[:, :, -1, :].detach()  # [1, HQ, D] (last token of this call)
    return hook
for li, layer in enumerate(model.model.layers):
    layer.self_attn.register_forward_pre_hook(make_hook(li), with_kwargs=True)

def get_keys(cache, li):
    if hasattr(cache, "layers"):
        return cache.layers[li].keys
    return cache.key_cache[li]

# ---------------- signatures ----------------
def block_scores(q, k, nblocks):
    """q: [HQ, D]; k: [HKV, nblocks*BLOCK, D] (post-RoPE). Returns dict name -> [HQ, nblocks]."""
    kb = k.view(HKV, nblocks, BLOCK, D)                       # [HKV, N, 64, D]
    kq = kb.repeat_interleave(G, dim=0)                         # [HQ, N, 64, D]
    out = {}
    s_tok = torch.einsum("hd,hntd->hnt", q, kq)                 # exact token scores
    out["oracle"] = s_tok.max(-1).values
    out["mean"] = torch.einsum("hd,hnd->hn", q, kq.mean(2))
    kmax, kmin = kq.max(2).values, kq.min(2).values
    out["quest"] = torch.maximum(q[:, None, :] * kmax, q[:, None, :] * kmin).sum(-1)
    for g in (4, 8):
        sub = kq.view(HQ, nblocks, g, BLOCK // g, D).mean(3)
        out[f"subblock{g}"] = torch.einsum("hd,hngd->hng", q, sub).max(-1).values
    # RIF low-pass signature: keep the first nb DFT bands of the key trajectory inside the block
    m = torch.arange(BLOCK).float()
    for nb in (2, 4, 8):
        b = torch.arange(nb).float()
        ang = 2 * math.pi * m[:, None] * b[None] / BLOCK        # [64, nb]
        cr, ci = torch.cos(ang), torch.sin(ang)
        Kre = torch.einsum("hntd,tb->hnbd", kq, cr)            # write: modulate onto bands
        Kim = torch.einsum("hntd,tb->hnbd", kq, ci)
        w = torch.full((nb,), 2.0); w[0] = 1.0                  # real-signal inverse DFT weights
        Zre = torch.einsum("hd,hnbd->hnb", q, Kre) * w
        Zim = torch.einsum("hd,hnbd->hnb", q, Kim) * w
        a = (torch.einsum("hnb,tb->hnt", Zre, cr) + torch.einsum("hnb,tb->hnt", Zim, ci)) / BLOCK
        out[f"rif_b{nb}"] = a.max(-1).values                    # demodulate: max over reconstructed positions
    return out

MEM_UNITS = {"oracle": 64, "mean": 1, "quest": 2, "subblock4": 4, "subblock8": 8, "rif_b2": 3, "rif_b4": 7, "rif_b8": 15}

def run_trial(T, depth):
    n_fill = T - len(pre_ids) - len(post_ids) - len(needle_ids)
    start = (int(T * depth * 7919) % (len(wiki_ids) - n_fill - 1))
    fill = wiki_ids[start:start + n_fill]
    ins = int(n_fill * depth)
    ids = pre_ids + fill[:ins] + needle_ids + fill[ins:] + post_ids
    needle_lo = len(pre_ids) + ins
    needle_hi = needle_lo + len(needle_ids)
    input_ids = torch.tensor([ids])

    cache = None
    with torch.no_grad():
        for s in range(0, input_ids.shape[1], CHUNK):
            chunk = input_ids[:, s:s + CHUNK]
            out = model(input_ids=chunk, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
        q_final = {li: captured_q[li][0].clone() for li in range(L)}
        # greedy answer check (does the full model itself find the needle?)
        gen, nxt = [], out.logits[:, -1:].argmax(-1)
        for _ in range(8):
            gen.append(nxt.item())
            o = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            cache, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
    answer = tok.decode(gen)

    # Index only full blocks of the context before the question (the "document" part)
    ctx_len = (len(ids) - len(post_ids)) // BLOCK * BLOCK
    nblocks = ctx_len // BLOCK
    # Block 0 (system prompt / attention sink) is always kept resident in practice
    # (StreamingLLM, Quest, InfLLM all do this), so it is excluded from ranking.
    agg_sum, agg_max = None, None
    for li in range(L):
        k = get_keys(cache, li)[0, :, :ctx_len, :].float()     # [HKV, ctx_len, D]
        sc = block_scores(q_final[li], k, nblocks)
        zs, zm = {}, {}
        for name in sc:
            s = sc[name][:, 1:]
            z = (s - s.mean(-1, keepdim=True)) / (s.std(-1, keepdim=True) + 1e-6)
            zs[name] = z.sum(0)                                  # sum over heads
            zm[name] = z.max(0).values                           # strongest head
        agg_sum = zs if agg_sum is None else {n: agg_sum[n] + zs[n] for n in zs}
        agg_max = zm if agg_max is None else {n: torch.maximum(agg_max[n], zm[n]) for n in zm}

    needle_blocks = [b - 1 for b in range(needle_lo // BLOCK, (needle_hi - 1) // BLOCK + 1) if 1 <= b < nblocks]
    ranks = {}
    for mode, agg in (("sum", agg_sum), ("max", agg_max)):
        for name, s in agg.items():
            order = torch.argsort(s, descending=True).tolist()
            ranks[f"{name}@{mode}"] = min(order.index(b) for b in needle_blocks) + 1
    return dict(T=T, depth=depth, nblocks=nblocks - 1, answer=answer, model_correct=ANSWER in answer.replace(" ", ""), ranks=ranks)

results = []
log = open(os.path.join(OUT_DIR, "block_index_results.jsonl"), "a")
for T in LENGTHS:
    for d in DEPTHS:
        t0 = time.time()
        r = run_trial(T, d)
        r["sec"] = round(time.time() - t0, 1)
        results.append(r); log.write(json.dumps(r) + "\n"); log.flush()
        print(f"T={T:<6} depth={d:.1f} blocks={r['nblocks']:<4} model_ok={r['model_correct']!s:<5} "
              + " ".join(f"{n}={v}" for n, v in r["ranks"].items() if n.endswith("@max")) + f"  ({r['sec']}s)", flush=True)

print("\n=== SUMMARY: needle-block recall (fraction of trials where needle block is in top-k) ===")
names = list(MEM_UNITS)
for mode in ("sum", "max"):
    print(f"\n[head aggregation = {mode}]")
    print(f"{'signature':<11} {'mem/blk':>8} " + " ".join(f"{'T='+str(T)+' top1/top4':>20}" for T in LENGTHS))
    for n in names:
        row = f"{n:<11} {MEM_UNITS[n]:>7}d "
        for T in LENGTHS:
            rs = [r["ranks"][f"{n}@{mode}"] for r in results if r["T"] == T]
            row += f"{sum(x <= 1 for x in rs)/len(rs)*100:>9.0f}% / {sum(x <= 4 for x in rs)/len(rs)*100:>3.0f}%    "
        print(row)
print("model itself correct (full attention):", {T: f"{sum(r['model_correct'] for r in results if r['T']==T)}/{len(DEPTHS)}" for T in LENGTHS})

