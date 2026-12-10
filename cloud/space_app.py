"""Space entry point (uploaded as app.py): runs the GPU evaluation plan in the background, serves the log tail on port 7860 (stdlib http.server, no Gradio),
pushes logs/results to a private dataset repo after every step, and PAUSES THIS SPACE when finished (or when MAX_HOURS is
exceeded) so GPU billing stops.  Needs the Space secret HF_TOKEN (never printed or written to files) and the variable
RUN_PLAN = smoke | trimmed | full.  On CPU hardware it only shows a status page (nothing is run)."""
import os, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import torch
from huggingface_hub import HfApi

PLAN = os.environ.get("RUN_PLAN", "")
MAX_HOURS = float(os.environ.get("MAX_HOURS", "8"))
RESULTS_REPO = os.environ.get("RESULTS_REPO", "MaduRox/UltimateKVCache-results")
SPACE_ID = os.environ.get("SPACE_ID", "MaduRox/UltimateKVCache")
OUT = f"/tmp/out/{PLAN}"
LOG = "/tmp/run.log"
os.makedirs(OUT, exist_ok=True)
api = HfApi(token=os.environ.get("HF_TOKEN"))
PY = sys.executable
EV = [PY, "-u", "eval_kv_methods.py", "--model", "qwen3-4b-2507", "--device", "cuda"]
METHODS = "exact,int4,quest_d,nested_d,nested_sh_d,plain_d,hier_d"
DEPTHS = "0.1,0.3,0.5;0.2,0.5,0.8;0.35,0.65,0.9"
DIAGM = "exact,quest_d,nested_d,nested_nores_d,hyb_d,hyb_unit_d"


def ev(task, lengths, windows, tag, m=192):
    return (tag, EV + ["--task", task, "--lengths", *map(str, lengths), "--windows", str(windows), "--M", str(m), "--methods", METHODS,
                       "--depth-sets", DEPTHS, "--out", f"{OUT}/{tag}.json"])


def lat(lengths, steps, tag):
    return (tag, [PY, "-u", "benchmark_write_path.py", "--device", "cuda", "--lengths", *map(str, lengths), "--steps", str(steps),
                  "--layers", "36", "--out", f"{OUT}/{tag}.json"])


PLANS = {
    "diag": [("diag_32k_64k", EV + ["--task", "needle", "--lengths", "32768", "65536", "--windows", "3", "--methods", DIAGM, "--diag",
                                    "--depth-sets", DEPTHS, "--out", f"{OUT}/diag.json"])],
    "smoke": [ev("wikitext", [8192], 2, "smoke_ppl_8k", 96), ev("needle", [8192], 1, "smoke_niah_8k", 96), lat([8192], 4096, "smoke_latency")],
    "trimmed": [ev("wikitext", [8192, 32768], 4, "ppl_8k_32k", 96), ev("wikitext", [65536], 2, "ppl_64k", 96), ev("wikitext", [131072], 1, "ppl_128k", 96),
                ev("needle", [8192, 32768], 3, "niah_8k_32k", 96), ev("needle", [65536, 131072], 2, "niah_64k_128k", 96),
                ev("wikitext", [262000], 1, "ppl_256k", 96), ev("needle", [262000], 1, "niah_256k", 96), lat([8192, 65536, 262144], 8192, "latency")],
    "full": [ev("wikitext", [8192], 8, "ppl_8k"), ev("wikitext", [32768], 8, "ppl_32k"), ev("needle", [8192, 32768], 3, "niah_8k_32k"),
             ev("wikitext", [65536], 4, "ppl_64k"), ev("needle", [65536], 3, "niah_64k"), ev("wikitext", [131072], 3, "ppl_128k"),
             ev("needle", [131072], 3, "niah_128k"), ev("wikitext", [262000], 2, "ppl_256k"), ev("needle", [262000], 3, "niah_256k"),
             lat([8192, 65536, 262144], 20480, "latency")],
}
state = dict(status="idle", t0=time.time())


def follow():                                  # mirror the run log to the container log so it can be watched live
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


def log(msg):
    with open(LOG, "a") as f:
        f.write(msg + "\n")


def push(note):
    try:
        api.create_repo(RESULTS_REPO, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(folder_path=OUT, path_in_repo=PLAN, repo_id=RESULTS_REPO, repo_type="dataset", commit_message=note)
        api.upload_file(path_or_fileobj=LOG, path_in_repo=f"{PLAN}/run.log", repo_id=RESULTS_REPO, repo_type="dataset", commit_message=note)
    except Exception as e:                                    # never let an upload problem kill the run
        log(f"[upload failed] {type(e).__name__}: {str(e)[:200]}")


def pause():
    try:
        api.pause_space(SPACE_ID)
    except Exception as e:
        log(f"[pause failed] {type(e).__name__}: {str(e)[:200]}")


def credit_hours():
    """prepaid balance / A100 price; None if it cannot be read"""
    try:
        import requests
        r = requests.get("https://huggingface.co/api/settings/billing/credits", headers={"Authorization": f"Bearer {os.environ.get('HF_TOKEN', '')}"}, timeout=20)
        return r.json().get("balanceUsd", 0.0) / float(os.environ.get("PRICE_PER_HOUR", "2.5"))
    except Exception:
        return None


def periodic_push():                            # partial results survive an interruption (e.g. credits running out)
    while True:
        time.sleep(600)
        if state["status"].startswith("running"):
            push(f"{PLAN}: periodic")


def runner():
    global MAX_HOURS
    hrs = credit_hours()
    if hrs is not None:
        log(f"prepaid credit covers about {hrs:.2f} GPU hours")
        if hrs < 0.3:
            log("not enough credit -> pausing without running"); state["status"] = "no credit"; pause(); return
        MAX_HOURS = min(MAX_HOURS, hrs - 0.15)          # stop before the balance reaches zero
    threading.Thread(target=periodic_push, daemon=True).start()
    try:
        if api.file_exists(RESULTS_REPO, f"{PLAN}/DONE", repo_type="dataset"):
            log(f"plan {PLAN} already finished earlier -> pausing"); state["status"] = "already done"; pause(); return
    except Exception:
        pass
    log(f"=== plan {PLAN} on {torch.cuda.get_device_name(0)} | max {MAX_HOURS} h ===")
    for tag, cmd in PLANS[PLAN]:
        if time.time() - state["t0"] > MAX_HOURS * 3600:
            log("MAX_HOURS exceeded -> stopping"); break
        state["status"] = f"running {tag}"
        log(f"\n--- {tag}: {' '.join(c for c in cmd if not c.startswith('hf_'))}")
        with open(LOG, "a") as lf:
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            while p.poll() is None:
                time.sleep(20)
                if time.time() - state["t0"] > MAX_HOURS * 3600:
                    p.terminate(); log("MAX_HOURS exceeded -> terminated"); break
        log(f"--- {tag} exit code {p.returncode}")
        push(f"{PLAN}: {tag}")
        if p.returncode not in (0, None) and PLAN == "smoke":
            log("smoke step failed -> stopping the plan early to save GPU time"); break
    subprocess.run([PY, "make_results_md.py", OUT, f"{OUT}/RESULTS_GPU.md"], stdout=open(LOG, "a"), stderr=subprocess.STDOUT)
    open(f"{OUT}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    push(f"{PLAN}: finished")
    state["status"] = "finished -> pausing Space"
    pause()


if PLAN in PLANS and torch.cuda.is_available():
    threading.Thread(target=runner, daemon=True).start()


def view():
    if not PLAN and os.path.exists("RESULTS.md"):          # idle public page: show the verified results
        return open("RESULTS.md").read()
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
