"""EXP8-R2 progress (CPU): completed replays per set, determinism checks, micro states, current runs. python r2_status.py"""
import glob
import json
import os

W = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/efficiency/exp8_r2"
SETS = {"P-out RAYSCOUT own": ("runs/OURS-K4D2/V3-T0-D1_*", 14), "Q-out MAGICIAN on RAYSCOUT": ("runs/MAG-B/V3-T0-D1_*", 14),
        "M-out MAGICIAN own": ("runs/MAG-B/MAG-B_*", 14), "P-in RAYSCOUT own": ("runs_in/OURS-PROF/*", 22),
        "Q-in MAGICIAN on RAYSCOUT": ("runs_in/MAG-B/*", 22), "M-in MAGICIAN own": ("runs_in_magown/MAG-B/*", 22)}


def main():
    for name, (pat, n) in SETS.items():
        ds = sorted(glob.glob(os.path.join(W, pat)))
        done = [d for d in ds if os.path.exists(os.path.join(d, "summary.json"))]
        bad = []
        for d in done:
            s = json.load(open(os.path.join(d, "summary.json")))
            pe = s["picks_equal_recorded"]
            if ("own" in name) and pe.split("/")[0] != pe.split("/")[1]:
                bad.append(f"{os.path.basename(d)} {pe}")
        run = [d for d in ds if d not in done]
        prog = []
        for d in run:
            f = os.path.join(d, "steps.jsonl")
            prog.append(f"{os.path.basename(d)} t={sum(1 for _ in open(f)) if os.path.exists(f) else 0}")
        print(f"{name:28s} {len(done):2d}/{n}  running: {', '.join(prog) or '-'}  determinism-fail: {bad or 'none'}")
    mic = sorted(glob.glob(os.path.join(W, "micro", "*.jsonl")))
    print("micro states:", sum(sum(1 for _ in open(f)) for f in mic), "in", len(mic), "files")
    print("pool claims:", len(os.listdir(os.path.join(W, "claims"))) if os.path.isdir(os.path.join(W, "claims")) else 0, "/ 32")


if __name__ == "__main__":
    main()
