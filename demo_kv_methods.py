"""demo_kv_methods.py - 10-second demo (no model download, CPU): exact GPU/host byte counts and host->GPU transfer per decoded token
of every KV method at a chosen context length, built from random K/V of one KV head and scaled to the whole model.
(Byte counts are exact for the stored tensors and do not depend on the values; accuracy needs real activations - see eval_kv_methods.py.)
Usage: python3 demo_kv_methods.py [T=262144] [layers=36] [kv_heads=8]"""
import sys
import torch
import kv_methods as KM
from kv_methods import (ExactKV, Int4Full, QuestInt4, HierQuest, NestedRIF, GEOM_DEFAULT, total_gpu_bytes, MiB, D)

T = int(sys.argv[1]) if len(sys.argv) > 1 else 262144
LAYERS = int(sys.argv[2]) if len(sys.argv) > 2 else 36
HEADS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
KM.configure(HEADS, LAYERS)
torch.manual_seed(0)
K, V = torch.randn(T, D), torch.randn(T, D)
q4, ak, av = torch.randn(4, D), torch.randn(1, D), torch.randn(1, D)
methods = [("exact (BF16-equivalent KV)", ExactKV(K, V)), ("packed 4-bit KV (whole prefix on GPU)", Int4Full(K, V)),
           ("Quest + 4-bit host pages (page 16, top-16)", QuestInt4(K, V, 64, 960, 16, 16)),
           ("Hierarchical Quest (3 tiers, top-16)", HierQuest(K, V, topk=16, **GEOM_DEFAULT)),
           ("Plain 4-bit 3-tier pyramid (top-16)", NestedRIF(K, V, topk=16, store="plain", **GEOM_DEFAULT)),
           ("Nested RIF, spectral INT8 state (top-16)", NestedRIF(K, V, topk=16, **GEOM_DEFAULT)),
           ("Nested RIF, FP32 shadow state (top-16)", NestedRIF(K, V, topk=16, store="shadow", **GEOM_DEFAULT))]
print(f"T = {T:,} tokens | {LAYERS} layers x {HEADS} KV heads x head_dim {D} | exact bf16 KV per token = {2 * LAYERS * HEADS * D * 2 / 1024:.0f} KiB")
print(f"{'method':<46} {'GPU MiB':>9} {'host MiB':>9} {'xfer MiB/token':>15} {'vs exact GPU':>13}")
exact = total_gpu_bytes(methods[0][1])
for name, m in methods:
    _, xb = m.attend(q4, ak, av)
    print(f"{name:<46} {total_gpu_bytes(m) / MiB:>9.1f} {m.host_bytes() * HEADS * LAYERS / MiB:>9.1f} {xb * HEADS * LAYERS / MiB:>15.2f} {exact / total_gpu_bytes(m):>12.1f}x")
print("GPU MiB = persistent state of every (layer, KV head) + one reusable fetch buffer; host MiB = 4-bit blocks kept in host RAM.")

