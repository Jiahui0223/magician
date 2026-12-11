"""Failure-case diagnostics for supplementary Fig. 3 v6 / failure figure (seen2scene env, CPU; read-only).
For an episode (scene, start) of Seen2Map (V3-T0-D1) and MAGICIAN (MAG-B), from the canonical records, the pose table and the
Seen2Map planner logs:
  start      C[0] (coverage after the first observation), distance of the start camera to the evaluation box, inside / outside the box;
  motion     per method, steps 0-20: path length (sum of camera-centre moves), max distance from the start, unique positions,
             number of 'stall' steps (official coverage gain < 0.002), coverage at 5 / 10 / 20;
  prediction (Seen2Map only) for the executed view at every step t < 20: predicted one-step value d_one_step[pick] (mean over the K
             samples of the novel-cell weight) and the per-sample spread, next to the realised gain C[t+1] - C[t]; summary = Spearman
             between predicted and realised over steps 0-19, and the share of 'phantom' steps: predicted value above the episode's own
             median but realised gain < 0.002.
Usage: python failure_diagnose.py scene:start [scene:start ...]"""
import json
import os
import sys

import numpy as np

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
EPI = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "episodes")
PT = os.path.join(REPO, "work_dirs", "exp6_v3", "H", "pose_tables")
sys.path.insert(0, os.path.join(REPO, "experiments", "exp3b_macaronspp_transfer"))


def box(scene):
    import exp3b_paths as P
    sj = json.load(open(os.path.join(P.scene_dir(scene), "settings.json")))
    return 10.0 * np.asarray(sj["scene"]["x_min"]), 10.0 * np.asarray(sj["scene"]["x_max"])


def centres(rec, scene):
    z = np.load(os.path.join(PT, f"{scene}.npz"))
    lut = {tuple(int(x) for x in r): j for j, r in enumerate(z["idx"])}
    keys = [json.loads(k) if isinstance(k, str) else k for k in rec["executed_keys"]]
    return np.array([z["C"][lut[tuple(int(x) for x in k)]] for k in keys])


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float("nan")


def motion(C, cov):
    d = np.linalg.norm(np.diff(C[:21], axis=0), axis=1)
    g = np.diff(np.asarray(cov[:21]))
    return {"path_len_0_20": round(float(d.sum()), 1), "max_dist_from_start": round(float(np.linalg.norm(C[:21] - C[0], axis=1).max()), 1),
            "unique_pos_0_20": int(len({tuple(np.round(c, 2)) for c in C[:21]})), "stall_steps_0_20": int((g < 0.002).sum()),
            "cov5/10/20": [round(float(cov[i]), 3) for i in (5, 10, 20)]}


def main():
    for arg in sys.argv[1:]:
        scene, k = arg.split(":")[0], int(arg.split(":")[1])
        lo, hi = box(scene)
        out = {"episode": f"{scene} s{k}"}
        for mid in ("V3-T0-D1", "MAG-B"):
            rec = json.load(open(os.path.join(EPI, mid, f"{scene}_s{k}.json")))
            cov = np.asarray(rec["coverage_official"])
            C = centres(rec, scene)
            if mid == "V3-T0-D1":
                c0 = C[0]
                dbox = float(np.linalg.norm(np.maximum(np.maximum(lo - c0, 0), c0 - hi)))
                out["start"] = {"C0": round(float(cov[0]), 3), "inside_box": bool(((c0 >= lo) & (c0 <= hi)).all()), "dist_to_box": round(dbox, 1),
                                "box_diag": round(float(np.linalg.norm(hi - lo)), 1)}
                ep = os.path.join(REPO, rec["episode_file"])
                tag = os.path.basename(ep)[3:-5]
                rows = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.dirname(ep)), "planner_logs", f"pl_{tag}.steps.jsonl")) if l.strip()]
                rows = {int(r["t"]): r for r in rows}
                pred, real, spread, nunk = [], [], [], []
                for t in range(20):
                    r = rows[t]
                    p = int(r["choice"]["pick"])
                    a = r["all_scores"]
                    pred.append(float(a["d_one_step"][p])); spread.append(float(a["h_std"][p])); nunk.append(int(a["n_unknown_rays"][p]))
                    real.append(float(cov[t + 1] - cov[t]))
                pred, real = np.array(pred), np.array(real)
                out["prediction_0_19"] = {"spearman_pred_vs_real": round(spearman(pred, real), 2),
                                          "phantom_steps": int(((pred > np.median(pred)) & (real < 0.002)).sum()),
                                          "pred_first5": [round(x, 1) for x in pred[:5]], "real_first5": [round(x, 3) for x in real[:5]],
                                          "median_unknown_rays_of_pick": int(np.median(nunk))}
            out[mid] = motion(C, cov)
        print(json.dumps(out))


if __name__ == "__main__":
    main()
