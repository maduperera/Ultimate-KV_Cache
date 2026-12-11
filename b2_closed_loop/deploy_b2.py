"""Deploy the B2 first pass to a PRIVATE Hugging Face Space.  DRY RUN by default (prints what it would do); nothing is created or billed without --go.

  HF_TOKEN=<write token> python3 deploy_b2.py --plan smoke            # dry run
  HF_TOKEN=<write token> python3 deploy_b2.py --plan first --go       # creates the Space, uploads code, sets secret/vars, requests the GPU
The Space starts running (and billing) as soon as the GPU is attached; it pauses itself when the plan ends or the cost cap is reached.
The token is passed to the Space as a secret (needed to push results and pause itself) and is never written to a file.
"""
import argparse, os, sys, tempfile, shutil
from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("--plan", choices=["smoke", "first", "tier3", "bypass_fix"], required=True)
ap.add_argument("--space", default="MaduRox/UltimateKVCache-b2")
ap.add_argument("--hardware", default="l4x1", help="l4x1 (24 GB, ~$0.80/h) | a10g-small (24 GB) | a100-large (80 GB)")
ap.add_argument("--max-hours", default="1.6")
ap.add_argument("--price", default="0.8", help="$/h of the chosen hardware, used by the in-Space credit guard")
ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
ap.add_argument("--results-repo", default=None, help="private dataset for results (default: <your namespace>/UltimateKVCache-b2-results)")
ap.add_argument("--go", action="store_true")
a = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ["b2_index.py", "b2_cache.py", "b2_attention.py", "b2_profile.py", "tasks.py", "run_b2.py", "report.py", "b2_3tier.py", "report_3tier.py"]
CARD = """---
title: UltimateKVCache B2 (private)
emoji: 🧪
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.9.1
python_version: "3.10"
app_file: app.py
pinned: false
---
Private closed-loop B2 verification runner. Starts a plan on boot and pauses itself when done.
"""
REQ = "torch>=2.4\ntransformers==4.57.6\nhuggingface_hub>=0.34,<1.0\ntokenizers\npandas\npyarrow\nnumpy\nrequests\nsafetensors\naccelerate\n"

print(f"results repo {a.results_repo or a.space.split(chr(47))[0] + chr(47) + 'UltimateKVCache-b2-results'}")
print(f"space {a.space} (private) | plan {a.plan} | hardware {a.hardware} @ ${a.price}/h | cap {a.max_hours} h = ${float(a.max_hours) * float(a.price):.2f} | model {a.model}")
print("files:", FILES + ["space_b2.py -> app.py", "README.md (card)", "requirements.txt"])
if not a.go:
    print("DRY RUN: nothing created. Re-run with --go to deploy (this starts GPU billing).")
    sys.exit(0)
tok = os.environ.get("HF_TOKEN")
assert tok, "set HF_TOKEN"
api = HfApi(token=tok)
api.create_repo(a.space, repo_type="space", space_sdk="gradio", private=True, exist_ok=True)
with tempfile.TemporaryDirectory() as d:
    for f in FILES:
        shutil.copy(os.path.join(HERE, f), os.path.join(d, f))
    shutil.copy(os.path.join(HERE, "space_b2.py"), os.path.join(d, "app.py"))
    open(os.path.join(d, "README.md"), "w").write(CARD)
    open(os.path.join(d, "requirements.txt"), "w").write(REQ)
    api.upload_folder(folder_path=d, repo_id=a.space, repo_type="space", commit_message=f"B2 {a.plan}")
ns = a.space.split("/")[0]
for k, v in dict(RUN_PLAN=a.plan, MAX_HOURS=a.max_hours, PRICE_PER_HOUR=a.price, B2_MODEL=a.model,
                 RESULTS_REPO=a.results_repo or f"{ns}/UltimateKVCache-b2-results", SPACE_ID_OVERRIDE=a.space).items():
    api.add_space_variable(a.space, k, v)
api.add_space_secret(a.space, "HF_TOKEN", tok)
api.request_space_hardware(a.space, a.hardware)
try:                                   # a previously paused Space does not restart by itself
    api.restart_space(a.space)
except Exception as e:
    print("restart:", str(e)[:100])
print("deployed; watch https://huggingface.co/spaces/" + a.space + " (private). It pauses itself at the end.")

