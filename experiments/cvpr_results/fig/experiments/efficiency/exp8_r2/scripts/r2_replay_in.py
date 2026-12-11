"""EXP8-R2 -- indoor replay driver (magician env). Thin wrapper around the frozen EXP8-MP3D driver ../../scripts/eff_in_replay.py
(unchanged). Addition: --src OURS|MAG-B chooses WHOSE recorded EXP7 MP3D-150 trajectory is replayed; the source folder is taken
from the frozen EXP7 manifest (output_path; 10 MAG-B episodes were reused from the EXP5 Task 2 run root). The EXP8 driver only
replayed OURS trajectories. Output goes to <out>/<METHOD>/<tag>/ exactly as in EXP8 (use separate --out roots per source).
Usage: python r2_replay_in.py --src OURS|MAG-B --method OURS|OURS-PROF|MAG-B --scan S --level L --start K --tmax 150 --out DIR"""
import csv
import json
import os
import sys

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
sys.path.insert(0, os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "efficiency", "scripts"))
import eff_in_replay as EIR  # noqa: E402

MAN = os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "mp3d_uav", "manifests", "mp3d150_manifest.csv")


def resolve(src, scene_id, start):
    for r in csv.DictReader(open(MAN)):
        if r["method"] == src and r["scene_id"] == scene_id and int(r["start_id"]) == start:
            d = os.path.dirname(os.path.join(R, r["output_path"]))                               # .../<tag>/episode.json -> .../<tag>
            assert os.path.isdir(os.path.join(d, "svc")) and os.path.exists(os.path.join(d, "planner.jsonl")), d
            return os.path.dirname(d)                                                           # EIR uses os.path.join(SRC, tag)
    raise KeyError((src, scene_id, start))


if __name__ == "__main__":
    args = sys.argv[1:]
    i = args.index("--src")
    src = args[i + 1]
    del args[i:i + 2]
    a = dict(zip(args[0::2], args[1::2]))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import r2_claim
    r2_claim.claim_or_exit(os.path.join(a["--out"], a["--method"], f"{a['--scan']}_L{a['--level']}_S{a['--start']}"))
    EIR.SRC = resolve(src, f"{a['--scan']}_L{a['--level']}", int(a["--start"]))
    print(json.dumps({"src": src, "src_root": EIR.SRC}), flush=True)
    sys.argv = [sys.argv[0]] + args
    EIR.main()
