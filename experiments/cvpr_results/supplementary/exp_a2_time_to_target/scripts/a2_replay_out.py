"""A2 -- exclusive-GPU timing replay of one Macarons++ episode (magician env). Identical to EXP8-R2
fig/experiments/efficiency/exp8_r2/scripts/r2_replay_out.py (frozen EXP8 driver eff_replay.py, source trajectory resolved from the
canonical Table 1 record, same planner children / JSON-lines protocol / per-step fields), except that the run claim lives in
work_dirs/cvpr_results/supplementary/a2_time/claims_run: the R2 claim helper also honours the 2026-11-11 R2 PAUSE marker
(work_dirs/cvpr_results/efficiency/exp8_r2/PAUSE, unrelated to A2), which stays in place.
Usage: python a2_replay_out.py --method OURS-K4D2|MAG-B --src V3-T0-D1|MAG-B --scene S --start K --tmax 100 --out DIR"""
import hashlib
import os
import socket
import sys
import time

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
sys.path.insert(0, os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "efficiency", "exp8_r2", "scripts"))
import r2_replay_out as R2O  # noqa: E402  (module import only: its __main__ block does not run)

W = os.path.join(R, "work_dirs", "cvpr_results", "supplementary", "a2_time")


def claim_or_exit(run_dir):          # r2_claim.claim_or_exit without the R2 PAUSE check
    if os.path.exists(os.path.join(run_dir, "summary.json")):
        print(f"SKIP done {run_dir}", flush=True)
        sys.exit(0)
    d = os.path.join(W, "claims_run", hashlib.md5(os.path.abspath(run_dir).encode()).hexdigest()[:16])
    try:
        os.mkdir(d)
    except FileExistsError:
        print(f"SKIP claimed {run_dir}", flush=True)
        sys.exit(0)
    with open(os.path.join(d, "owner"), "w") as f:
        f.write(f"{os.environ.get('SLURM_JOB_ID')} {socket.gethostname()} gpu{os.environ.get('CUDA_VISIBLE_DEVICES')} {time.strftime('%F %T')} {run_dir}\n")


if __name__ == "__main__":
    a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    claim_or_exit(os.path.join(a["--out"], a["--method"], f"{a['--src']}_{a['--scene']}_s{a['--start']}"))
    R2O.ER.SRC[a["--src"]] = R2O.resolve(a["--src"], a["--scene"], int(a["--start"]))
    print('{"src_root": "%s"}' % R2O.ER.SRC[a["--src"]][0], flush=True)
    R2O.ER.main()
