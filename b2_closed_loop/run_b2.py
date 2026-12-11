"""Closed-loop B2 verification harness.

  python3 run_b2.py --model Qwen/Qwen3-4B-Instruct-2507 --device cuda --tasks niah,qasper,qasper_padded \
      --lengths 8192 32768 65536 --variants span short decoy --seeds 0 1 2 \
      --policies b2:k=16 quest:k=16 quest:k=64:unit=32 exact_topk:k=16 meansal:k=16 window dense --out results_b2.jsonl

One JSON line per (task, variant, T, seed/idx, policy). Resumable (finished keys are skipped). One dense prefill serves all
policies of a prompt; `dense` is always run last because it consumes the shared prefill cache.
Policy spec: name[:k=16][:unit=128][:rho=16][:window=1024][:sink=128][:quant=1]
"""
import argparse, gc, json, os, subprocess, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--dtype", default=None, help="bfloat16 (cuda default) / float32 (cpu default)")
ap.add_argument("--tasks", default="niah")
ap.add_argument("--lengths", type=int, nargs="+", default=[8192])
ap.add_argument("--variants", nargs="+", default=["span", "short", "decoy"])
ap.add_argument("--depth-sets", default="0.2,0.5,0.8;0.1,0.35,0.65;0.3,0.6,0.9", help="needle depths per seed (';' separated)")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--qasper-n", type=int, default=50, help="questions per Qasper setting")
ap.add_argument("--policies", nargs="+", default=["b2:k=16", "quest:k=16", "window", "dense"])
ap.add_argument("--max-new", type=int, default=64)
ap.add_argument("--prefill-chunk", type=int, default=2048)
ap.add_argument("--profile-n", type=int, default=1, help="prompts per (task,variant,T) that get the stage-timer breakdown (adds sync overhead)")
ap.add_argument("--out", default="results_b2.jsonl")
ap.add_argument("--max-minutes", type=float, default=0, help="stop cleanly after this wall-clock budget (0 = unlimited)")
ap.add_argument("--no-chat", action="store_true")
args = ap.parse_args()

from transformers import AutoModelForCausalLM, AutoTokenizer
import b2_attention
from b2_cache import B2Config
import b2_profile as prof
import tasks

DEV = torch.device(args.device)
CUDA = DEV.type == "cuda"
DT = getattr(torch, args.dtype or ("bfloat16" if CUDA else "float32"))
GIT = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
T0 = time.time()


def parse_policy(spec):
    name, *kv = spec.split(":")
    c = B2Config(policy=name)
    for x in kv:
        k, v = x.split("=")
        {"k": lambda: setattr(c, "topk", int(v)), "unit": lambda: setattr(c, "unit", int(v)), "rho": lambda: setattr(c, "rho", int(v)),
         "window": lambda: setattr(c, "window", int(v)), "sink": lambda: setattr(c, "sink", int(v)),
         "quant": lambda: setattr(c, "quant", bool(int(v))),
         "cache": lambda: setattr(c, "gpu_cache_blocks", int(v)), "bypass": lambda: setattr(c, "dense_bypass_tokens", int(v))}[k]()
    return c


def spec_label(c):
    s = c.policy
    if c.policy not in ("dense", "window"):
        s += f"-k{c.topk}-u{c.unit}"
    if c.policy == "b2":
        s += f"-rho{c.rho}" + ("-int8" if c.quant else "")
    if c.policy == "b2_3tier":
        s += f"-rho{c.rho}-c{max(c.gpu_cache_blocks, c.topk)}-byp{c.dense_bypass_tokens // 1024}k"
    return s


done = set()
if os.path.exists(args.out):
    for l in open(args.out):
        try:
            r = json.loads(l); done.add((r["task"], r["variant"], r["T"], r["item"], r["policy"]))
        except Exception:
            pass

print(f"loading {args.model} ({DT}) on {DEV}", flush=True)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=DT, attn_implementation="b2").to(DEV).eval()
EOS = {i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")) if i is not None and i >= 0}
POL = sorted([parse_policy(p) for p in args.policies], key=lambda c: c.policy == "dense")      # dense last
meta = dict(model=args.model, dtype=str(DT), device=str(DEV), git=GIT, torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if CUDA else "cpu")
print(f"weights {prof.weights_bytes(model) / prof.MiB:.0f} MiB | policies {[spec_label(c) for c in POL]}", flush=True)


def oracle_fits(c, T):
    if c.policy != "exact_topk" or not CUDA:
        return True
    cfg = model.config
    need = cfg.num_hidden_layers * cfg.num_key_value_heads * (T + args.max_new + 256) * getattr(cfg, "head_dim", 128) * 2
    return torch.cuda.mem_get_info()[0] > need + 3 * 1024 ** 3


def over_budget():
    return args.max_minutes and (time.time() - T0) / 60 > args.max_minutes


def run_prompt(task, variant, T, item, ids, scorer, n_profiled, needle_idx=None):
    """one prefill, every policy; appends one JSON line per policy"""
    todo = [c for c in POL if (task, variant, T, item, spec_label(c)) not in done]
    if not todo:
        return
    ids_t = torch.tensor([ids], device=DEV)
    base = None
    try:
        base, logits, t_pref, peak_pref = b2_attention.prefill_dense(model, ids_t, args.prefill_chunk)
        for c in todo:
            c = B2Config(**vars(c))
            rec = dict(task=task, variant=variant, T=T, item=item, prompt_len=len(ids), policy=spec_label(c), topk=c.topk, unit=c.unit,
                       rho=c.rho, window=c.window, sink=c.sink, max_new=args.max_new, **meta, time=time.strftime("%Y-%m-%d %H:%M:%S"))
            if not oracle_fits(c, len(ids)):
                rec.update(skipped="exact_topk oracle needs all keys on GPU: does not fit"); print("  skip", rec["policy"], flush=True)
            else:
                profiled = n_profiled < args.profile_n
                timer = prof.make_timer(DEV, profiled)
                try:
                    trk = None
                    if needle_idx and c.policy not in ("dense", "window"):
                        import numpy as np
                        from b2_cache import NeedleTracker
                        trk = NeedleTracker({n: np.unique(np.asarray(v) // c.unit) for n, v in needle_idx.items()})
                    toks, info = b2_attention.generate_from(model, base, logits, len(ids), c, args.max_new, EOS, timer, trk)
                    text = tok.decode(toks, skip_special_tokens=True)
                    rec.update(output=text, **scorer(text), profiled=profiled, **prof.latency(info, t_pref), **prof.vram(model, info, peak_pref))
                    for k_ in ("cache_hit_rate", "fetched_blocks_per_tok", "fetched_MiB_per_tok", "bypassed", "needle_cover_heads", "needle_cover_anyhead"):
                        if k_ in info:
                            rec[k_] = info[k_]
                    rec.update(dense_bypass_tokens=c.dense_bypass_tokens, gpu_cache_blocks=c.gpu_cache_blocks)
                    if profiled:
                        rec["breakdown_ms"] = prof.breakdown(timer, info["step_s"])
                except torch.cuda.OutOfMemoryError:
                    rec.update(error="oom"); torch.cuda.empty_cache()
            done.add((task, variant, T, item, rec["policy"]))
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  {rec['policy']:<26} " + " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()
                                                       if k in ("acc", "f1", "error", "skipped", "ttft_s", "decode_ms_mean", "cache_hit_rate", "needle_cover_anyhead")), flush=True)
            gc.collect()
            if CUDA:
                torch.cuda.empty_cache()
            if c.policy == "dense":
                base = None                                              # consumed
    finally:
        del base
        gc.collect()
        if CUDA:
            torch.cuda.empty_cache()


for task in args.tasks.split(","):
    if task == "niah":
        sets = args.depth_sets.split(";")
        for T in args.lengths:
            for variant in args.variants:
                n_prof = 0
                for seed in args.seeds:
                    if over_budget():
                        sys.exit("time budget reached; results so far are in " + args.out)
                    depths = [float(x) for x in sets[seed % len(sets)].split(",")]
                    p = tasks.build_niah(tok, T, variant, seed, depths, use_chat=not args.no_chat)
                    print(f"[niah] {variant} T={T} seed={seed} len={p['prompt_len']} needle tokens={p['n_needle_tokens']} depths={depths}", flush=True)

                    def sc(text, p=p):
                        r = tasks.score_niah(text, p["answers"])
                        return dict(acc=sum(r.values()) / len(r), per_needle=r, answers=p["answers"], depths=p["depths"])
                    run_prompt("niah", variant, T, seed, p["ids"], sc, n_prof, p["needle_idx"]); n_prof += 1
    elif task in ("qasper", "qasper_padded"):
        padded = task == "qasper_padded"
        for T in (args.lengths if padded else [0]):
            n_prof = 0
            for i in range(args.qasper_n):
                if over_budget():
                    sys.exit("time budget reached; results so far are in " + args.out)
                p = tasks.build_qasper(tok, i, padded_T=T if padded else None, use_chat=not args.no_chat)
                Tn = T if padded else 0
                print(f"[{task}] item {i} len={p['prompt_len']}" + (f" article {p['article_pos']}/{p['n_articles']}" if padded else ""), flush=True)
                sc = lambda text, p=p: dict(f1=tasks.score_qasper(text, p["answers"]), answers=p["answers"])
                run_prompt(task, "qasper", Tn, i, p["ids"], sc, n_prof); n_prof += 1
print("finished", args.out, flush=True)
