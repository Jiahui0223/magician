"""EXP8-R2 run-level claim (added 17:00 when a 4th GPU became available): before a replay starts, the run directory is claimed
atomically (mkdir on NFS). A run is skipped when (a) its summary.json exists (done), (b) its steps.jsonl was written within the last
15 min without a summary (in progress, e.g. started before claims existed), or (c) another job holds the claim. Lets several
exclusive-GPU jobs share the remaining work without ever running the same replay twice."""
import hashlib
import os
import socket
import sys
import time

W = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/efficiency/exp8_r2"


def claim_or_exit(run_dir):
    if os.path.exists(os.path.join(W, "PAUSE")):                    # user paused the remaining (indoor) replays, 2026-11-11 19:17
        print(f"SKIP paused {run_dir}", flush=True)
        sys.exit(0)
    if os.path.exists(os.path.join(run_dir, "summary.json")):
        print(f"SKIP done {run_dir}", flush=True)
        sys.exit(0)
    st = os.path.join(run_dir, "steps.jsonl")
    if os.path.exists(st) and time.time() - os.path.getmtime(st) < 900:
        print(f"SKIP in-progress {run_dir}", flush=True)
        sys.exit(0)
    d = os.path.join(W, "claims_run", hashlib.md5(os.path.abspath(run_dir).encode()).hexdigest()[:16])
    os.makedirs(os.path.dirname(d), exist_ok=True)
    try:
        os.mkdir(d)
    except FileExistsError:
        print(f"SKIP claimed {run_dir} by {open(os.path.join(d, 'owner')).read().strip() if os.path.exists(os.path.join(d, 'owner')) else '?'}", flush=True)
        sys.exit(0)
    with open(os.path.join(d, "owner"), "w") as f:
        f.write(f"{os.environ.get('SLURM_JOB_ID')} {socket.gethostname()} gpu{os.environ.get('CUDA_VISIBLE_DEVICES')} {time.strftime('%F %T')} {run_dir}\n")
