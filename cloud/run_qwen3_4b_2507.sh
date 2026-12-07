#!/usr/bin/env bash
# Qwen3-4B-Instruct-2507 (36 full-attention layers, 8 KV heads x 128, 144 KiB/token BF16 KV, 262,144 native context)
# Multi-window WikiText perplexity + multi-depth needle (NIAH) at 8k / 32k / 64k / 128k / ~256k tokens, comparing
#   exact (BF16 KV)  |  packed 4-bit KV  |  Quest + 4-bit KV (matched GPU budget + matched transfer)  |
#   3-tier nested RIF (spectral INT8 state, 4-bit host blocks)  |  plain-4-bit pyramid  |  hierarchical Quest
# Run from the repo root:  bash cloud/run_qwen3_4b_2507.sh
# GPU: 80 GB (A100/H100) for the 256k rows; 40 GB is enough up to 128k.  HF_TOKEN is only read from the environment
# (never written to disk).  Set NO_256K=1 to skip the 262k rows.
set -euo pipefail

MODEL=qwen3-4b-2507
OUT=${OUT:-cloud_results}
METHODS=${METHODS:-exact,int4,quest_d,nested_d,plain_d,hier_d}
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

run() {  # task, lengths, windows, tag
  python3 -u eval_kv_methods.py --model "$MODEL" --device cuda --task "$1" --lengths $2 --windows "$3" \
      --methods "$METHODS" --M 192 --depth-sets "0.1,0.3,0.5;0.2,0.5,0.8;0.35,0.65,0.9" \
      --out "$OUT/$4.json" 2>&1 | tee "$OUT/$4.log"
}

# perplexity: more windows at short lengths (cheap), fewer at long lengths
run wikitext "8192 32768"  8 ppl_8k_32k
run wikitext "65536"       4 ppl_64k
run wikitext "131072"      3 ppl_128k
# needle: 3 prompts x 3 depths = 9 depths per length (0.1 ... 0.9)
run needle   "8192 32768"  3 niah_8k_32k
run needle   "65536"       3 niah_64k
run needle   "131072"      3 niah_128k
if [ "${NO_256K:-0}" != "1" ]; then
  run wikitext "262000"    2 ppl_256k
  run needle   "262000"    3 niah_256k
fi
echo "done -> $OUT/*.json (rows: GPU/host MiB from tensor byte counts, host->GPU bytes per decoded token, PPL/dNLL/KL, needle accuracy by depth)"

