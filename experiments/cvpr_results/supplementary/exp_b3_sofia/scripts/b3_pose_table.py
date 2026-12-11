"""B3 / protocol v1.1 item 5 (found 2026-11-19 19:52 when the D1 planner child of every St. Sofia run stopped at start-up:
FileNotFoundError work_dirs/exp6_v3/H/pose_tables/sofia_church.npz). The H / D planners read a per-scene table of the official
settings pose grid (R, T, centre per pose index), built by experiments/exp6_v3/H/scripts/build_pose_tables.py from settings.json and
MAGICIAN's camera code only (no mesh / GT). This script runs that builder's main() UNCHANGED, only with its output directory
redirected (the frozen work_dirs/exp6_v3/H/pose_tables is never written):
  --regression : rebuild barts / pantheon / sestino_museum into protocol_v1_1/pose_tables_regression and require every array to
                 equal the frozen table bitwise;
  default      : build sofia_church into protocol_v1_1/pose_tables, then check its rows against up to 400 service records of
                 the St. Sofia MAG-B runs (same frozen simulator) (legal_idx -> legal_R / legal_T / legal_center bitwise).
Run through b3_launch.py (the simulator must load the 4-texture St. Sofia mesh). magician env, 1 GPU."""
import glob
import json
import os
import sys

import numpy as np

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
sys.path.insert(0, os.path.join(REPO, "experiments", "exp6_v3", "H", "scripts"))
import build_pose_tables as BP  # noqa: E402

V11 = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "b3_sofia", "protocol_v1_1")
FROZEN = os.path.join(REPO, "work_dirs", "exp6_v3", "H", "pose_tables")


def main():
    if "--regression" in sys.argv:
        BP.OUT = os.path.join(V11, "pose_tables_regression")
        scenes = ["barts", "pantheon", "sestino_museum"]
        sys.argv = [sys.argv[0], "--scenes"] + scenes
        BP.main()
        bad = []
        for s in scenes:
            a, b = np.load(os.path.join(BP.OUT, f"{s}.npz")), np.load(os.path.join(FROZEN, f"{s}.npz"))
            for k in ("idx", "R", "T", "C", "grid"):
                if not np.array_equal(a[k], b[k]):
                    bad.append((s, k))
        print("POSE_TABLE_REGRESSION", "BITWISE_OK" if not bad else f"MISMATCH {bad}", scenes, flush=True)
        return
    BP.OUT = os.path.join(V11, "pose_tables")
    sys.argv = [sys.argv[0], "--scenes", "sofia_church"]
    BP.main()
    z = np.load(os.path.join(BP.OUT, "sofia_church.npz"))
    lut = {tuple(int(x) for x in r): j for j, r in enumerate(z["idx"])}
    import m_common as MC
    recs = sorted(glob.glob(os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "cl", "closed_loop", "MAG-B", "MAG-B", "svc", "*sofia_church_s*", "svc_*.npz")))[:400]
    n_rows = n_bad = 0
    for p in recs:
        rec = MC.load_service_record(p)
        for r in range(len(rec["legal_idx"])):
            j = lut[tuple(int(x) for x in rec["legal_idx"][r])]
            n_rows += 1
            n_bad += not (np.array_equal(z["R"][j], rec["legal_R"][r]) and np.array_equal(z["T"][j], rec["legal_T"][r]) and np.array_equal(z["C"][j], rec["legal_center"][r]))
    out = {"scene": "sofia_church", "n_poses": int(len(z["idx"])), "grid": json.loads(str(z["grid"])), "checked_service_records": len(recs),
           "checked_rows": n_rows, "mismatch_rows": n_bad}
    json.dump(out, open(os.path.join(V11, "pose_table_sofia_check.json"), "w"), indent=1)
    print("POSE_TABLE_SOFIA", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
