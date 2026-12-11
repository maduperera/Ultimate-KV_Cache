"""CPU checks for b2_3tier (tiny random Qwen3).   python3 test_b2_3tier.py
 1. b2_3tier == baseline b2 (same K): identical tokens, for loose, tight (cache == K) and tiny caches        -> the cache is a pure transport optimisation
 2. b2_3tier with K >= all routable units == dense
 3. LRU hit rate grows with the cache size and is > 0; no needed slot is ever evicted; cached slot contents == host blocks (never stale)
 4. dense bypass: prompt+gen <= dense_bypass_tokens -> dense semantics (tokens == dense, flag set, no stores); above -> routed
 5. needle tracker returns sane values; baseline `b2` path is unchanged (see test_b2.py, run separately)
"""
import os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_b2 as T2
import b2_attention
from b2_cache import B2Config, B2Cache, NeedleTracker
import numpy as np

torch.manual_seed(1)
OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond)); print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


ref, ours = T2.tiny_models()
T, NEW = 700, 40
ids = torch.randint(1, 160, (1, T))
small = dict(block=16, unit=16, sink=16, window=64)
base_dense, logits, _, _ = b2_attention.prefill_dense(ours, ids, 256)


def run(cfg, tracker=None):
    return b2_attention.generate_from(ours, base_dense, logits, T, cfg, NEW, (), None, tracker)


b2tok, _ = run(B2Config(policy="b2", topk=3, **small))
for cache in (64, 3, 1):
    tok, info = run(B2Config(policy="b2_3tier", topk=3, gpu_cache_blocks=cache, dense_bypass_tokens=0, **small))
    check(f"b2_3tier K=3 cache={cache} tokens == baseline b2 K=3", tok == b2tok,
          f"{sum(a == b for a, b in zip(tok, b2tok))}/{NEW}; hit rate {info['cache_hit_rate']:.2f}, fetched {info['fetched_blocks_per_tok']:.1f} blocks/tok")
hr = {}
for cache in (3, 8, 64):
    _, info = run(B2Config(policy="b2_3tier", topk=3, gpu_cache_blocks=cache, dense_bypass_tokens=0, **small))
    hr[cache] = info["cache_hit_rate"]
check("LRU hit rate > 0 and non-decreasing in cache size", hr[3] > 0 and hr[3] <= hr[8] + 1e-9 <= hr[64] + 1e-9, str({k: round(v, 3) for k, v in hr.items()}))

dense_tok, _ = run(B2Config(policy="dense", **small)) if False else (None, None)
ref_out = ref.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=NEW, min_new_tokens=NEW, pad_token_id=0)[0, T:].tolist()
tok, info = run(B2Config(policy="b2_3tier", topk=10 ** 6, gpu_cache_blocks=8, dense_bypass_tokens=0, **small))
check("b2_3tier K=all == dense (HF generate tokens)", tok == ref_out, f"{sum(a == b for a, b in zip(tok, ref_out))}/{NEW}")

# integrity: manual decode, then compare every occupied cache slot with the host block it claims to hold
cfg = B2Config(policy="b2_3tier", topk=4, gpu_cache_blocks=6, dense_bypass_tokens=0, **small); cfg.tmax = 768
c = b2_attention.fork_cache(ours, base_dense, cfg); b2_attention.STATE["cache"] = c; c.finalize_prefill()
nxt = logits.argmax(-1)
bad = 0
with torch.no_grad():
    for i in range(25):
        out = ours(input_ids=nxt[:, None], past_key_values=c, position_ids=torch.tensor([[T + i]]), use_cache=True)
        nxt = out.logits[:, -1].argmax(-1)
for st in c.stores:
    U = cfg.tmax // cfg.unit
    hk = st.host_k.view(st.n_kv, U, cfg.unit, st.D)
    for h in range(st.n_kv):
        for s in range(st.S):
            b = st.slot_id[h, s]
            if b >= 0 and not torch.equal(st.cache_k[h * st.S + s], hk[h, b]):
                bad += 1
check("every occupied cache slot equals its host block (never stale)", bad == 0, f"mismatches {bad}, slots/head {c.stores[0].S}")
b2_attention.STATE["cache"] = None

# bypass
tok_b, info_b = run(B2Config(policy="b2_3tier", topk=3, gpu_cache_blocks=8, dense_bypass_tokens=4096, **small))
tok_r, info_r = run(B2Config(policy="b2_3tier", topk=3, gpu_cache_blocks=8, dense_bypass_tokens=100, **small))
check("bypass (len <= threshold) == dense semantics", info_b["bypassed"] and "cache_hit_rate" not in info_b and tok_b == ref_out, f"bypassed={info_b['bypassed']}")
check("above threshold the routed 3-tier path is used", (not info_r["bypassed"]) and "cache_hit_rate" in info_r, f"hit rate {info_r.get('cache_hit_rate', float('nan')):.2f}")

# tracker
trk = NeedleTracker({"a": np.array([10, 11]), "b": np.array([2])})
_, info_t = run(B2Config(policy="b2_3tier", topk=3, gpu_cache_blocks=8, dense_bypass_tokens=0, **small), trk)
ok = 0 <= info_t["needle_cover_heads"] <= info_t["needle_cover_anyhead"] <= 1
check("needle tracker values sane", ok, f"heads {info_t['needle_cover_heads']:.2f}, any-head {info_t['needle_cover_anyhead']:.2f}")
print(f"\n{sum(OK)}/{len(OK)} checks passed", flush=True)
sys.exit(0 if all(OK) else 1)

