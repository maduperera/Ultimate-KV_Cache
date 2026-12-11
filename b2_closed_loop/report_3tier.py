"""Summarise a b2_3tier run:   python3 report_3tier.py results_b2.jsonl [results_b2_3tier.md] [results_b2_3tier.csv]"""
import csv, json, statistics, sys
from collections import defaultdict

src = sys.argv[1] if len(sys.argv) > 1 else "results_b2.jsonl"
dst = sys.argv[2] if len(sys.argv) > 2 else "results_b2_3tier.md"
dst_csv = sys.argv[3] if len(sys.argv) > 3 else "results_b2_3tier.csv"
rows = [json.loads(l) for l in open(src) if l.strip()]
ok = [r for r in rows if "error" not in r and "skipped" not in r]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def se(xs):
    return statistics.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else float("nan")


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else float("nan")


def bd(r, k):
    return (r.get("breakdown_ms") or {}).get(k)


def f(x, p=1, pct=False):
    if x != x:
        return "-"
    return f"{100 * x:.{p}f}%" if pct else f"{x:.{p}f}"


def order(p):
    base = p.split("-")[0]
    return ({"dense": 0, "b2": 1, "b2_3tier": 2}.get(base, 9), p)


out = []
w = out.append
m = rows[0] if rows else {}
w("# b2_3tier results\n")
w(f"`{src}`: {len(rows)} records ({len(ok)} scored, {sum('error' in r for r in rows)} errors). Model `{m.get('model')}` on `{m.get('gpu')}`, git `{m.get('git')}`, greedy decoding, closed loop.\n")
w("Policies: `dense` full GPU KV | `b2-k16` baseline B2 (every selected block crosses PCIe each step) | `b2_3tier-kK-cC-bypN`: same B2 selection, plus a GPU LRU "
  "cache of C exact blocks per (layer, KV head) so only cache misses cross PCIe, plus dense pass-through when prompt+generation <= N tokens.\n")
w("Column notes: *needle cover* = fraction of (layer, step) selections in which the needle's block was selected, averaged over the 3 needles: "
  "**any-head** = at least one KV head of the layer selected it; **all-heads** = averaged over all KV heads (most heads are not retrieval heads, so it is low by construction). "
  "*PCIe+gather ms/tok* = host-RAM gather + host->GPU copy (+ the selection read-back), summed over layers; *score ms/tok* = spectral scoring + irfft. "
  "Every run in this file was timed with the per-stage synchronised timer (dense and baseline b2 too), so latencies are directly comparable inside this file "
  "but run ~0-10% slower than the unprofiled numbers in RESULTS_B2.md.\n")

cells = defaultdict(list)
for r in ok:
    cells[(r["task"], r["variant"], r["T"], r["policy"])].append(r)


def line(rs, accfield="acc"):
    a = [r[accfield] for r in rs if accfield in r]
    return dict(
        acc=f"{100 * mean(a):.1f}% +- {100 * se(a):.1f}" if accfield == "acc" else f"{100 * mean(a):.1f} +- {100 * se(a):.1f}", n=len(rs),
        any=f(mean([r.get("needle_cover_anyhead") for r in rs if "needle_cover_anyhead" in r]), 0, True) if any("needle_cover_anyhead" in r for r in rs) else "-",
        allh=f(mean([r.get("needle_cover_heads") for r in rs if "needle_cover_heads" in r]), 1, True) if any("needle_cover_heads" in r for r in rs) else "-",
        hit=f(mean([r.get("cache_hit_rate") for r in rs if "cache_hit_rate" in r]), 0, True) if any("cache_hit_rate" in r for r in rs) else "-",
        fetch=f(mean([r.get("fetched_MiB_per_tok") for r in rs if "fetched_MiB_per_tok" in r])) if any("fetched_MiB_per_tok" in r for r in rs) else "-",
        pcie=f(med([bd(r, "transfer_ms") for r in rs])), score=f(med([bd(r, "score_ms") for r in rs])),
        gather=f(med([bd(r, "cache_gather_ms") for r in rs])), ms=f(med([r.get("decode_ms_mean") for r in rs])),
        store=f(med([r.get("gpu_store_MiB") for r in rs]), 0), byp=("yes" if any(r.get("bypassed") for r in rs) else "no"))


# ---- 1: 64k decoy ablation
dec = {k: v for k, v in cells.items() if k[0] == "niah" and k[1] == "decoy" and k[2] > 60000}
if dec:
    w("## 1. 64k `decoy` NIAH ablation\n")
    w("| policy | exact match (mean +- s.e.) | n prompts | needle cover any-head | needle cover all-heads | cache hit rate | MiB fetched/tok | PCIe+gather ms/tok | cache gather ms/tok | score ms/tok | **decode ms/tok** | GPU store MiB |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in sorted(dec, key=lambda k: order(k[3])):
        L = line(dec[k])
        w(f"| {k[3]} | {L['acc']} | {L['n']} | {L['any']} | {L['allh']} | {L['hit']} | {L['fetch']} | {L['pcie']} | {L['gather']} | {L['score']} | **{L['ms']}** | {L['store']} |")
    w("")

# ---- 2: latency / cache sweep
sw = {k: v for k, v in cells.items() if k[0] == "niah" and k[1] in ("span", "decoy")}
if sw:
    w("## 2. Latency and cache-hit sweep across context length (NIAH `span` and `decoy`)\n")
    w("| task | T | policy | bypassed to dense | exact match | cache hit rate | PCIe+gather ms/tok | cache gather ms/tok | score ms/tok | **decode ms/tok (median)** | n |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in sorted(sw, key=lambda k: (k[1], k[2], order(k[3]))):
        L = line(sw[k])
        w(f"| {k[1]} | {round(k[2], -3)} | {k[3]} | {L['byp']} | {L['acc']} | {L['hit']} | {L['pcie']} | {L['gather']} | {L['score']} | **{L['ms']}** | {L['n']} |")
    w("")
    # cache effect at 64k: b2 vs b2_3tier at the same K
    pair = []
    for var in ("span", "decoy"):
        for K in (16, 32, 64):
            b = [r for (t, v, T, p), rs in cells.items() if t == "niah" and v == var and T > 60000 and p.startswith(f"b2-k{K}-") for r in rs]
            c = [r for (t, v, T, p), rs in cells.items() if t == "niah" and v == var and T > 60000 and p.startswith(f"b2_3tier-k{K}-") for r in rs]
            if b and c:
                pair.append((var, K, med([bd(r, 'transfer_ms') for r in b]), med([bd(r, 'transfer_ms') for r in c]) + med([bd(r, 'cache_gather_ms') for r in c]),
                             med([r["decode_ms_mean"] for r in b]), med([r["decode_ms_mean"] for r in c]), mean([r.get("cache_hit_rate") for r in c])))
    if pair:
        w("### Effect of the GPU cache at 64k (same K, same selection): PCIe cost and total decode\n")
        w("| variant | K | baseline b2 PCIe+gather ms/tok | b2_3tier PCIe+miss+cache-gather ms/tok | baseline decode ms/tok | b2_3tier decode ms/tok | hit rate |")
        w("|---|---|---|---|---|---|---|")
        for v, K, a, b2_, c1, c2, h in pair:
            w(f"| {v} | {K} | {f(a)} | {f(b2_)} | {f(c1)} | {f(c2)} | {f(h, 0, True)} |")
        w("")

# ---- 3: Qasper
qp = {k: v for k, v in cells.items() if k[0] == "qasper_padded"}
if qp:
    w("## 3. 64k padded Qasper (token F1)\n")
    w("| policy | F1 (mean +- s.e.) | n | cache hit rate | PCIe+gather ms/tok | **decode ms/tok** |")
    w("|---|---|---|---|---|---|")
    for k in sorted(qp, key=lambda k: order(k[3])):
        rs = qp[k]; L = line(rs, "f1")
        w(f"| {k[3]} | {L['acc']} | {L['n']} | {L['hit']} | {L['pcie']} | **{L['ms']}** |")
    w("\nEarlier baseline pass (RESULTS_B2.md, n=8, same slice): dense 34.3 +- 11.5, b2-k16 33.8 +- 11.5.\n")

w("## Caveats\n")
w("- Small prompt counts (3 per NIAH cell, 8 for Qasper): gaps under ~10-20 points are not resolvable.\n"
  "- Needle-cover numbers diagnose routing; they do not prove the model used the block.\n"
  "- The harness keeps the dense prefill cache resident, so `peak decode MiB` is inflated for routed policies; `GPU store MiB` (incl. the LRU cache and the fp32 index copy) is the working set.\n"
  "- Decode is a Python loop over layers; the cache removes PCIe traffic but adds bookkeeping (CPU hit/miss logic, GPU gather).\n")
open(dst, "w").write("\n".join(out))
flat = []
for r in rows:
    flat.append({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items() if k != "output"})
keys = sorted({k for r in flat for k in r})
with open(dst_csv, "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(flat)
print("wrote", dst, dst_csv)

