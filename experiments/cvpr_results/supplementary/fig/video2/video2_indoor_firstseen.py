"""Video 2 indoor, step 1 (seen2scene env, CPU, read-only): first-seen step of every GT point for the Seen2Map MP3D episode
(EXP7 OURS record, 150 steps) + executed camera centres and rotations.
First-seen rule and HARD CHECK = fig3/indoor_failure_analysis.run (mp3d_sim.Coverage C_obs; recomputed curve == stored record for every
t, svc pose_idx == executed key). Rotations: svc R (PyTorch3D world -> view, forward = R[:, 2]), with |svc centre - (-R T)| checked.
Output: work_dirs/cvpr_results/supplementary/video2/indoor_<case>_firstseen.npz
Usage: python video2_indoor_firstseen.py oLBMNvg9in8_L1_S36 [...]"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fig3"))
import indoor_failure_analysis as IFA  # noqa: E402

OUT = os.path.join(IFA.REPO, "work_dirs", "cvpr_results", "supplementary", "video2")


def main():
    os.makedirs(OUT, exist_ok=True)
    for case in sys.argv[1:]:
        level, start = case.rsplit("_S", 1)
        start = int(start)
        z = np.load(IFA.COV + f"{level}.npz")
        pts, visible, eps = z["pts"].astype(np.float64), z["visible"].astype(bool), float(z["eps_rt"])
        R = IFA.run("OURS", level, start, pts, visible, eps)
        rec = json.load(open(IFA.EPI + f"OURS/{level}_S{start}.json"))
        svc = os.path.join(os.path.dirname(IFA.REPO + rec["source"]), "svc")
        rots, dmax = [], 0.0
        for t in range(IFA.T + 1):
            s = np.load(f"{svc}/svc_t{t}.npz")
            Rt, Tt = s["R"].astype(np.float64), s["T"].astype(np.float64)
            dmax = max(dmax, float(np.abs(-Rt @ Tt - R["cams"][t]).max()))
            rots.append(Rt)
        assert dmax < 1e-4, f"svc centre != -R T ({dmax})"
        np.savez_compressed(os.path.join(OUT, f"indoor_{case}_firstseen.npz"), pts=pts.astype(np.float32), visible=visible, eps_rt=eps,
                            first=R["first"], cams=R["cams"], rots=np.asarray(rots), cov=R["curve"])
        print(case, "C", {t: round(float(R["curve"][t]), 4) for t in (0, 20, 50, 150)}, "max |curve - record|", R["maxdiff"],
              "max centre dev", dmax, flush=True)


if __name__ == "__main__":
    main()
