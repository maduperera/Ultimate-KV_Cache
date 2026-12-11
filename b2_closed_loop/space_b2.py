"""Space entry point (uploaded as app.py) for the closed-loop B2 first pass.  PRIVATE Space, GPU 24 GB (L4).

Runs the staged plan below with run_b2.py, mirrors the log, pushes results to a PRIVATE dataset after every step and every 10 min, and PAUSES THE SPACE
when finished, when the wall-clock cap is reached, or when the prepaid credit would run out.  Needs the Space secret HF_TOKEN (never printed or written)
and the variable RUN_PLAN = smoke | first | tier3.  Without a GPU or without RUN_PLAN it only serves a status page.
Hard cost guard: MAX_HOURS (default 1.6 h = ~$1.28 at $0.80/h) and PRICE_PER_HOUR (default 0.8) -> never more than the prepaid balance minus a margin.
"""
import os, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import torch
from huggingface_hub import HfApi

PLAN = os.environ.get("RUN_PLAN", "")
MAX_HOURS = float(os.environ.get("MAX_HOURS", "1.6"))
PRICE = float(os.environ.get("PRICE_PER_HOUR", "0.8"))
RESULTS_REPO = os.environ.get("RESULTS_REPO", "MaduRox/UltimateKVCache-b2-results")
SPACE_ID = os.environ.get("SPACE_ID_OVERRIDE", "MaduRox/UltimateKVCache-b2")        # SPACE_ID itself is a reserved variable
MODEL = os.environ.get("B2_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
OUT = f"/tmp/out/{PLAN or 'idle'}"
LOG = "/tmp/run.log"
os.makedirs(OUT, exist_ok=True)
api = HfApi(token=os.environ.get("HF_TOKEN"))
PY = sys.executable
RB = [PY, "-u", "run_b2.py", "--model", MODEL, "--device", "cuda"]
J = f"{OUT}/results_b2.jsonl"                                  # one resumable file; run_b2.py skips finished keys
POL = ["b2:k=16", "quest:k=16", "meansal:k=16", "window", "exact_topk:k=16", "dense"]    # exact_topk self-skips when its keys do not fit
POL_NO_ORACLE = ["b2:k=16", "quest:k=16", "meansal:k=16", "window", "dense"]


def step(tag, *a, pol=POL):
    return (tag, RB + ["--out", J, "--policies", *pol, *a])


PLANS = {
    # ~5 min: CUDA path sanity (all policies, 8k) + the 64k memory probe (dense prefill + b2 + dense decode on one prompt)
    "smoke": [
        step("smoke_niah_8k", "--tasks", "niah", "--lengths", "8192", "--variants", "span", "--seeds", "0", "--max-new", "56", "--profile-n", "1"),
        step("smoke_probe_64k", "--tasks", "niah", "--lengths", "65536", "--variants", "span", "--seeds", "0", "--max-new", "56", "--profile-n", "1", pol=POL_NO_ORACLE),
    ],
    # ~60 min nominal (estimate, see B2_FIRST_PASS_PLAN.md); ordered by priority so the cap cuts the least valuable steps
    "first": [
        step("smoke_niah_8k", "--tasks", "niah", "--lengths", "8192", "--variants", "span", "--seeds", "0", "--max-new", "56", "--profile-n", "1"),
        step("niah_8k_32k", "--tasks", "niah", "--lengths", "8192", "32768", "--variants", "span", "short", "decoy", "--seeds", "0", "1", "2",
             "--max-new", "56", "--profile-n", "1"),
        step("niah_64k", "--tasks", "niah", "--lengths", "65536", "--variants", "span", "short", "decoy", "--seeds", "0", "1", "2",
             "--max-new", "56", "--profile-n", "1", pol=POL_NO_ORACLE),
        step("qasper_std", "--tasks", "qasper", "--qasper-n", "20", "--max-new", "32", "--profile-n", "1"),
        step("qasper_pad_32k", "--tasks", "qasper_padded", "--lengths", "32768", "--qasper-n", "10", "--max-new", "32", "--profile-n", "1"),
        step("qasper_pad_64k", "--tasks", "qasper_padded", "--lengths", "65536", "--qasper-n", "8", "--max-new", "32", "--profile-n", "1", pol=POL_NO_ORACLE),
    ],
}
T3 = ["b2_3tier:k=16:cache=64", "b2_3tier:k=32:cache=64", "b2_3tier:k=64:cache=128", "b2:k=16", "b2:k=32", "dense"]
PLANS["tier3"] = [      # ~35 min nominal; every run is stage-timed (--profile-n 99) so all arms are comparable
    step("smoke_3tier", "--tasks", "niah", "--lengths", "8192", "--variants", "span", "--seeds", "0", "--max-new", "56", "--profile-n", "99",
         pol=["b2_3tier:k=16:cache=64:bypass=0", "b2_3tier:k=32:cache=64", "dense"]),
    step("ab_64k_decoy", "--tasks", "niah", "--lengths", "65536", "--variants", "decoy", "--seeds", "0", "1", "2", "--max-new", "56", "--profile-n", "99", pol=T3),
    step("lat_64k_span", "--tasks", "niah", "--lengths", "65536", "--variants", "span", "--seeds", "0", "1", "2", "--max-new", "56", "--profile-n", "99",
         pol=["b2_3tier:k=32:cache=64", "b2:k=32", "dense"]),
    step("lat_8k_32k", "--tasks", "niah", "--lengths", "8192", "32768", "--variants", "span", "decoy", "--seeds", "0", "1", "--max-new", "56", "--profile-n", "99",
         pol=["b2_3tier:k=32:cache=64", "dense"]),
    step("qasper_pad_64k", "--tasks", "qasper_padded", "--lengths", "65536", "--qasper-n", "8", "--max-new", "32", "--profile-n", "99",
         pol=["b2_3tier:k=32:cache=64", "dense"]),
]
PLANS["bypass_fix"] = [     # rerun of the 32k decoy cell after the bypass rule changed to prompt_tokens <= dense_bypass_tokens
    step("decoy_32k", "--tasks", "niah", "--lengths", "32768", "--variants", "decoy", "--seeds", "0", "1", "--max-new", "56", "--profile-n", "99",
         pol=["b2_3tier:k=32:cache=64", "dense"]),
]
state = dict(status="idle", t0=time.time())


def log(msg):
    with open(LOG, "a") as f:
        f.write(msg + "\n")


def follow():
    pos = 0
    while True:
        time.sleep(15)
        if os.path.exists(LOG):
            with open(LOG) as f:
                f.seek(pos); chunk = f.read(); pos = f.tell()
            for line in chunk.replace("\r", "\n").split("\n"):
                if line.strip():
                    print(line[:300], flush=True)


threading.Thread(target=follow, daemon=True).start()


def push(note):
    try:
        api.create_repo(RESULTS_REPO, repo_type="dataset", private=True, exist_ok=True)
        subprocess.run([PY, "report.py", J, f"{OUT}/RESULTS_B2.md"], stdout=open(LOG, "a"), stderr=subprocess.STDOUT)
        if PLAN in ("tier3", "bypass_fix"):
            subprocess.run([PY, "report_3tier.py", J, f"{OUT}/results_b2_3tier.md", f"{OUT}/results_b2_3tier.csv"], stdout=open(LOG, "a"), stderr=subprocess.STDOUT)
        api.upload_folder(folder_path=OUT, path_in_repo=PLAN, repo_id=RESULTS_REPO, repo_type="dataset", commit_message=note)
        api.upload_file(path_or_fileobj=LOG, path_in_repo=f"{PLAN}/run.log", repo_id=RESULTS_REPO, repo_type="dataset", commit_message=note)
    except Exception as e:
        log(f"[upload failed] {type(e).__name__}: {str(e)[:200]}")


def pause():
    try:
        api.pause_space(SPACE_ID)
    except Exception as e:
        log(f"[pause failed] {type(e).__name__}: {str(e)[:200]}")


def credit_hours():
    try:
        import requests
        r = requests.get("https://huggingface.co/api/settings/billing/credits", headers={"Authorization": f"Bearer {os.environ.get('HF_TOKEN', '')}"}, timeout=20)
        return r.json().get("balanceUsd", 0.0) / PRICE
    except Exception:
        return None


def periodic_push():
    while True:
        time.sleep(600)
        if state["status"].startswith("running"):
            push(f"{PLAN}: periodic")


def runner():
    global MAX_HOURS
    hrs = credit_hours()
    if hrs is not None:
        log(f"prepaid credit covers about {hrs:.2f} GPU hours at ${PRICE}/h")
        if hrs < 0.3:
            log("not enough credit -> pausing without running"); state["status"] = "no credit"; pause(); return
        MAX_HOURS = min(MAX_HOURS, hrs - 0.15)
    threading.Thread(target=periodic_push, daemon=True).start()
    log(f"=== plan {PLAN} | model {MODEL} | {torch.cuda.get_device_name(0)} | cap {MAX_HOURS:.2f} h (${MAX_HOURS * PRICE:.2f}) ===")
    failed = False
    for tag, cmd in PLANS[PLAN]:
        left_min = (MAX_HOURS * 3600 - (time.time() - state["t0"])) / 60
        if left_min < 1:
            log("cost cap reached -> stopping"); break
        cmd = cmd + ["--max-minutes", f"{left_min - 0.5:.1f}"]          # run_b2.py exits cleanly when its slice of the cap is used
        state["status"] = f"running {tag}"
        log(f"\n--- {tag}: {' '.join(cmd[2:])}")
        with open(LOG, "a") as lf:
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            while p.poll() is None:
                time.sleep(20)
                if time.time() - state["t0"] > MAX_HOURS * 3600:
                    p.terminate(); log("cost cap exceeded -> terminated"); break
        log(f"--- {tag} exit code {p.returncode}")
        push(f"{PLAN}: {tag}")
        if p.returncode not in (0, None) and tag.startswith("smoke"):
            log("smoke step failed -> stopping the plan to save GPU time"); failed = True; break
    open(f"{OUT}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S") + (" (stopped early)" if failed else ""))
    push(f"{PLAN}: finished")
    state["status"] = "finished -> pausing Space"
    pause()


if PLAN in PLANS and torch.cuda.is_available():
    threading.Thread(target=runner, daemon=True).start()


def view():
    tail = open(LOG).read()[-9000:] if os.path.exists(LOG) else ""
    hw = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (nothing is run on CPU)"
    return f"plan={PLAN or '-'} | hardware={hw} | status={state['status']} | elapsed={(time.time() - state['t0']) / 60:.0f} min\n\n{tail}"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = view().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


ThreadingHTTPServer(("0.0.0.0", 7860), Handler).serve_forever()

