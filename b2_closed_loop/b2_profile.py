"""Systems-metric helpers: VRAM split, TTFT, per-token decode latency and its stage breakdown."""
import statistics
import torch
from b2_cache import StageTimer

MiB = 1024 ** 2


def weights_bytes(model):
    return sum(p.numel() * p.element_size() for p in model.parameters())


def make_timer(device, enabled):
    return StageTimer(enabled=enabled, cuda=(torch.device(device).type == "cuda"))


def latency(info, t_prefill):
    st = info["step_s"]
    out = dict(ttft_s=t_prefill + info["t_offload"], t_prefill_s=t_prefill, t_offload_s=info["t_offload"], decode_steps=len(st))
    if st:
        out.update(decode_ms_mean=1e3 * statistics.mean(st), decode_ms_p50=1e3 * statistics.median(st), tok_per_s=len(st) / sum(st))
    return out


def breakdown(timer, step_s):
    """per decoded token, in ms, summed over the 36 layers: scoring(+irfft) / top-k / host->GPU gather+copy / attention; 'other' = the rest
    of the forward pass (projections, MLP, norms, lm_head). Only meaningful when the timer was enabled (it adds synchronisation)."""
    n = max(1, len(step_s))
    d = {k: 1e3 * v / n for k, v in timer.t.items()}
    tot = 1e3 * sum(step_s) / n
    d["step_total_ms"] = tot
    d["other_ms"] = tot - sum(d.get(k, 0.0) for k in ("score", "topk", "transfer", "attn", "cache_gather"))
    return {(k if k.endswith("_ms") else k + "_ms"): v for k, v in d.items()}


def vram(model, info, peak_prefill):
    w = weights_bytes(model)
    store = info.get("gpu_store_bytes", 0)
    out = dict(weights_MiB=w / MiB, peak_prefill_MiB=peak_prefill / MiB, peak_decode_MiB=info["peak_decode"] / MiB,
               gpu_store_MiB=store / MiB,
               other_decode_MiB=(info["peak_decode"] - w - store) / MiB if info["peak_decode"] else 0.0)
    if "index_int8_bytes" in info:
        out.update(index_int8_MiB=info["index_int8_bytes"] / MiB, index_fp32_MiB=info["index_working_bytes"] / MiB, host_MiB=info["host_bytes"] / MiB)
    return out
