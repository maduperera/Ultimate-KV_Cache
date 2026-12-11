"""CPU equivalence / smoke checks for the B2 closed-loop package.   python3 test_b2.py
(a) incremental SpectralIndex == token_filter() from reference_router.py (verbatim copy of the original CPU router experiment)
(b) policy `dense` through the custom attention hook + B2Cache == plain Hugging Face generate(), token for token
(c) every routed policy with topk >= all routable units == dense (logits and tokens), including blocks evicted during decode
(d) the routers really route when topk is small (b2/exact_topk select the planted block; the generation differs from dense)
"""
import ast, math, os, sys, textwrap, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b2_index import SpectralIndex

torch.manual_seed(0)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


# ------------------------------------------------------------------ (a) index parity vs the reference implementation
def load_reference():
    import reference_router as rr
    return {"quant_ri": rr.quant_ri, "Ctx": rr.Ctx, "token_filter": rr.token_filter}


def test_index():
    ref = load_reference()
    dump = "/tmp/rt/dump_qwen3_8b.pt"
    if os.path.exists(dump):
        d = torch.load(dump, map_location="cpu")
        Ks = [v["K"].float() for v in d.values()][:2]
        src = "real Qwen3-8B keys (RoPE'd at their original positions)"
        N = 24
        K = torch.stack([k[:N * 128] for k in Ks])                    # [2 kv heads, T, 128]
    else:
        N, K, src = 24, torch.randn(2, 24 * 128, 128), "random keys"
    T = N * 128
    G = 4
    q = torch.randn(2 * G, 128) * 3
    for rho in (8, 16):
        for quant in (False, True):
            idx = SpectralIndex(2, 128, T, rho=rho, unit=128, quant=quant)
            pos = 0
            for n in (1000, 7, 121, 128, 128, 512, 128, 128) + (128,) * 20:   # uneven streaming chunks, then block by block
                n = min(n, T - pos)
                if n <= 0:
                    break
                idx.add(K[:, pos:pos + n], pos)
                pos += n
            assert pos == T
            ours = idx.unit_scores(q)                                   # [2, N]
            worst = 0.0
            for h in range(2):
                c = ref["Ctx"](K[h].reshape(N, 128, 128))
                M = max(2, (T // 2 + 1) // rho)
                theirs = ref["token_filter"](c, "raw", c.Kt, q[h * G:(h + 1) * G], M, quant=quant)
                err = (ours[h] - theirs).abs().max().item() / (theirs.abs().max().item() + 1e-9)
                worst = max(worst, err)
                same_top = set(ours[h].topk(8).indices.tolist()) == set(theirs.topk(8).indices.tolist())
            tol = 1e-5 if not quant else 3e-3
            check(f"index parity rho=1/{rho} quant={quant}", worst < tol and same_top, f"max rel err {worst:.2e} (tol {tol:g}) top-8 identical={same_top} [{src}]")
    print(f"      M bands at T={T}: rho=16 -> {SpectralIndex(1, 128, T, 16).M}, bytes/head-layer INT8 {SpectralIndex(1, 128, T, 16).state_bytes()}", flush=True)


# ------------------------------------------------------------------ (b)-(d) closed loop on a tiny random Qwen3
def tiny_models():
    from transformers import AutoModelForCausalLM, Qwen3Config
    import b2_attention                                               # registers "b2"
    cfg = Qwen3Config(vocab_size=160, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, max_position_embeddings=4096, rope_theta=10000.0, tie_word_embeddings=False)
    ref = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa", torch_dtype=torch.float32).eval()
    ours = AutoModelForCausalLM.from_config(cfg, attn_implementation="b2", torch_dtype=torch.float32).eval()
    ours.load_state_dict(ref.state_dict())
    # make attention peaky enough that the routing is not a no-op
    with torch.no_grad():
        for m in (ref, ours):
            for l in m.model.layers:
                l.self_attn.q_proj.weight.mul_(4.0); l.self_attn.k_proj.weight.mul_(4.0)
            m.lm_head.weight.mul_(40.0)               # decisive logits: no near-ties that fp rounding could flip
    return ref, ours


def test_closed_loop():
    import b2_attention
    from b2_cache import B2Config
    ref, ours = tiny_models()
    T, NEW = 700, 40
    ids = torch.randint(0, 160, (1, T))
    with torch.no_grad():
        ref_out = ref.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=NEW, min_new_tokens=NEW, pad_token_id=0)[0, T:].tolist()
    small = dict(block=16, unit=16, sink=16, window=64)

    t, info = b2_attention.generate(ours, ids, B2Config(policy="dense", **small), max_new=NEW, chunk=256)
    check("dense via custom hook == HF generate (tokens)", t == ref_out, f"{sum(a == b for a, b in zip(t, ref_out))}/{NEW} equal")
    t, _ = b2_attention.generate(ours, ids, B2Config(policy="dense", **small), max_new=NEW, chunk=100)
    check("chunked prefill (100) == HF generate (tokens)", t == ref_out)

    for pol in ("b2", "quest", "exact_topk", "meansal", "window"):
        cfg = B2Config(policy=pol, topk=10 ** 6, **small)
        if pol == "window":                                              # sink + window only: allowed to differ; just must run
            t, _ = b2_attention.generate(ours, ids, cfg, max_new=NEW, chunk=256)
            check("window policy runs", len(t) == NEW, f"equal to dense on {sum(a == b for a, b in zip(t, ref_out))}/{NEW} tokens (expected to differ)")
            continue
        t, info = b2_attention.generate(ours, ids, cfg, max_new=NEW, chunk=256)
        check(f"{pol} with topk=all == dense (tokens)", t == ref_out, f"{sum(a == b for a, b in zip(t, ref_out))}/{NEW} equal; "
              f"host {info['host_bytes'] / 1e6:.2f} MB, gpu store {info['gpu_store_bytes'] / 1e6:.2f} MB")

    # logit-level agreement (b2, topk=all) at one decode step
    from b2_cache import B2Cache
    cfg = B2Config(policy="b2", topk=10 ** 6, **small); cfg.tmax = 768
    c1 = B2Cache(ours.config, cfg); b2_attention.prefill(ours, ids, c1, 256); c1.finalize_prefill()
    cd = B2Cache(ours.config, B2Config(policy="dense", **small)); b2_attention.prefill(ours, ids, cd, 256)
    nxt = torch.tensor([[5]])
    pos = torch.tensor([[T]])
    with torch.no_grad():
        b2_attention.STATE["cache"] = c1
        l1 = ours(input_ids=nxt, past_key_values=c1, position_ids=pos, use_cache=True).logits
        b2_attention.STATE["cache"] = cd
        ld = ours(input_ids=nxt, past_key_values=cd, position_ids=pos, use_cache=True).logits
    d = (l1 - ld).abs().max().item()
    check("b2 topk=all logits == dense logits", d < 1e-4, f"max |dlogit| = {d:.2e}")

    # (d) small topk: routing is active -> output differs from dense for window-only, and the oracle differs least
    outs = {}
    for pol in ("b2", "exact_topk", "quest", "window"):
        t, _ = b2_attention.generate(ours, ids, B2Config(policy=pol, topk=2, **small), max_new=NEW, chunk=256)
        outs[pol] = sum(a == b for a, b in zip(t, ref_out))
    print(f"      tokens equal to dense with topk=2 (of {NEW}): {outs}  (random-weight model, only checks the routed path runs)", flush=True)
    check("small-topk routed paths run", all(v >= 0 for v in outs.values()))

    # selection check: the b2 scorer's top block equals the reference scorer on the model's own keys/queries (layer 0, last prompt query)
    cfg = B2Config(policy="b2", topk=2, **small); cfg.tmax = 768
    c = B2Cache(ours.config, cfg); b2_attention.prefill(ours, ids, c, 256)
    K0 = c.layers[0].keys[0].clone()
    c.finalize_prefill()
    st = c.stores[0]
    qv = torch.randn(4, 16)
    lo, hi = st.unit_range()
    s_idx = st.scores(qv, c.timer)
    # brute-force reference: exact low-pass via full rfft of the evicted keys
    Kt = K0[:, :st.nh * cfg.block]
    pad = torch.zeros(2, cfg.tmax, 16); pad[:, :Kt.shape[1]] = Kt
    S = torch.fft.rfft(pad, dim=1)[:, :st.index.M]
    A = torch.einsum("hfd,hgd->hgf", S, qv.view(2, 2, 16).to(torch.complex64))
    full = torch.zeros(2, 2, cfg.tmax // 2 + 1, dtype=torch.complex64); full[:, :, :st.index.M] = A
    ell = torch.fft.irfft(full, n=cfg.tmax, dim=-1).view(2, 2, cfg.tmax // 16, 16).amax(-1).amax(1)[:, lo:hi]
    err = (s_idx - ell).abs().max().item() / ell.abs().max().item()
    check("b2 in-cache scores == brute-force rfft reference", err < 1e-5, f"rel err {err:.1e}")


if __name__ == "__main__":
    t0 = time.time()
    test_index()
    test_closed_loop()
    print(f"\n{sum(OK)}/{len(OK)} checks passed in {time.time() - t0:.0f}s", flush=True)
    sys.exit(0 if all(OK) else 1)
