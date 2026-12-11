"""Hugging Face integration: a registered attention function ("b2") plus chunked prefill and a closed-loop greedy generator.

* Prefill (q_len > 1): ordinary dense SDPA on the DynamicCache, chunked so long prompts fit in memory.
* `cache.finalize_prefill()` moves the exact K/V to the host tier and builds the policy index.
* Decode (q_len == 1): the attention function hands the post-RoPE query to the cache, which routes, fetches and attends.
The model's own layers, RoPE, q/k-norm, MLP and sampling loop are untouched, so this is real closed-loop generation.
"""
import time
import torch
from transformers import AttentionInterface
from transformers.masking_utils import AttentionMaskInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from dataclasses import replace
from b2_cache import B2Cache, B2Config
import b2_3tier  # noqa: F401  (registers the b2_3tier store)

STATE = {"cache": None}


def b2_attention_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    cache = STATE["cache"]
    if query.shape[2] > 1 or cache is None or cache.mode != "routed":
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kw)
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    out = cache.attend(module.layer_idx, query[0, :, 0, :], scaling)          # [Hq, D]
    return out.view(1, 1, *out.shape), None


AttentionInterface.register("b2", b2_attention_forward)
AttentionMaskInterface.register("b2", AttentionMaskInterface._global_mapping["sdpa"])


@torch.no_grad()
def prefill(model, ids, cache, chunk=2048):
    """chunked dense prefill; returns logits of the last prompt token [1, V]"""
    STATE["cache"] = cache
    T = ids.shape[1]
    last = None
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        pos = torch.arange(s, e, device=ids.device)[None]
        out = model(input_ids=ids[:, s:e], past_key_values=cache, position_ids=pos, use_cache=True, logits_to_keep=1)
        last = out.logits[:, -1]
    return last


def fork_cache(model, base, cfg, timer=None):
    """a new B2Cache that shares (does not copy) the dense prefill K/V of `base`, so one prefill can serve several policies"""
    c = B2Cache(model.config, cfg)
    for lay, b in zip(c.layers, base.layers):
        lay.lazy_initialization(b.keys)
        lay.keys, lay.values = b.keys, b.values
    if timer is not None:
        c.timer = timer
    return c


@torch.no_grad()
def prefill_dense(model, ids, chunk=2048):
    """one dense chunked prefill; returns (dense cache, last-token logits, seconds, peak bytes)"""
    dev = ids.device
    cache = B2Cache(model.config, B2Config(policy="dense"))
    if dev.type == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    logits = prefill(model, ids, cache, chunk)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return cache, logits, time.perf_counter() - t0, (torch.cuda.max_memory_allocated() if dev.type == "cuda" else 0)


@torch.no_grad()
def generate_from(model, base, logits, T, cfg, max_new=16, eos_ids=(), timer=None, tracker=None):
    """closed-loop greedy decode of `max_new` tokens under policy `cfg`, starting from a shared dense prefill (`base`)"""
    dev = base.layers[0].keys.device
    if cfg.policy != "dense" and not cfg.tmax:
        blk = cfg.block
        cfg.tmax = ((T + max_new + blk) // blk + 1) * blk
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    bypass = cfg.policy == "b2_3tier" and T <= cfg.dense_bypass_tokens                  # tier 1A: prompt length alone decides (generated tokens do not flip the tier)
    if cfg.policy == "dense":                       # dense decode grows the KV in place: it consumes `base`, so run it LAST
        cache = base
        if timer is not None:
            cache.timer = timer
    elif bypass:                                    # dense semantics on a forked cache (does not consume `base`)
        cache = fork_cache(model, base, replace(cfg, policy="dense"), timer)
    else:
        cache = fork_cache(model, base, cfg, timer)
    cache.tracker = tracker
    STATE["cache"] = cache
    sync(); t1 = time.perf_counter()
    cache.finalize_prefill()
    sync(); t_offload = time.perf_counter() - t1
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    toks, step_t = [], []
    nxt = logits.argmax(-1)
    for i in range(max_new):
        toks.append(int(nxt))
        if int(nxt) in eos_ids or i == max_new - 1:
            break
        sync(); ts = time.perf_counter()
        out = model(input_ids=nxt[:, None], past_key_values=cache, position_ids=torch.tensor([[T + i]], device=dev), use_cache=True)
        nxt = out.logits[:, -1].argmax(-1)
        sync(); step_t.append(time.perf_counter() - ts)
    info = dict(t_offload=t_offload, step_s=step_t, n_prompt=T, peak_decode=torch.cuda.max_memory_allocated() if dev.type == "cuda" else 0)
    if cache.stores:
        ib = [s.index_bytes() for s in cache.stores]
        info.update(index_int8_bytes=sum(b[0] for b in ib), index_working_bytes=sum(b[1] for b in ib),
                    gpu_store_bytes=sum(s.gpu_bytes() for s in cache.stores), host_bytes=sum(s.host_bytes() for s in cache.stores))
    if cache.stores and hasattr(cache.stores[0], "hits"):                                   # b2_3tier cache statistics
        hits = sum(s.hits for s in cache.stores); tot = sum(s.n_req for s in cache.stores); fet = sum(s.fetched for s in cache.stores)
        info.update(cache_hit_rate=hits / max(1, tot), fetched_blocks_per_tok=fet / max(1, len(step_t)),
                    fetched_MiB_per_tok=fet * cfg.unit * cache.D * 2 * 2 / max(1, len(step_t)) / 2 ** 20)
    info["bypassed"] = bool(bypass)
    if tracker is not None:
        info.update(tracker.summary())
    STATE["cache"] = None
    del cache
    return toks, info


@torch.no_grad()
def generate(model, ids, cfg, max_new=16, eos_ids=(), chunk=2048, timer=None, sync=None):
    """prefill + greedy closed-loop generation under policy `cfg`; returns (new_token_ids, info)"""
    base, logits, t_prefill, peak = prefill_dense(model, ids, chunk)
    toks, info = generate_from(model, base, logits, ids.shape[1], cfg, max_new, eos_ids, timer)
    info.update(t_prefill=t_prefill, peak_prefill=peak)
    return toks, info
