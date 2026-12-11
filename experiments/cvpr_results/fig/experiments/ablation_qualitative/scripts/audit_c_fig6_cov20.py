"""EXP9 audit part C (seen2scene env, CPU only, read-only on inputs; usage: $PY -I audit_c_fig6_cov20.py): Cov@20 table of the canonical Table 1 (outdoor) and EXP7 MP3D-150 (indoor)
records for MAG-B vs RAYSCOUT (V3-T0-D1 / OURS), plus a CPU check that the per-GT-point observed mask at step 20 can be
recomputed exactly from the stored service records (sample_points of svc t0..t20).  Writes one CSV."""
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
OUT = R + "experiments/cvpr_results/fig/experiments/ablation_qualitative/manifests/fig6_cov20_candidates.csv"
T1 = R + "work_dirs/cvpr_results/table1/episodes/"
A1 = R + "work_dirs/cvpr_results/geometry_roi_audit/a1/"
G5 = R + "work_dirs/exp5_future_view/ablation_study/gt_points/"
A1J = json.load(open(R + "experiments/cvpr_results/fig/experiments/protocol/audit/geometry_roi/results/a1_gt_target.json"))
BF = R + "experiments/cvpr_results/fig/experiments/protocol/manifest/start_pose_backface.csv"
BFS = json.load(open(R + "experiments/cvpr_results/fig/experiments/protocol/manifest/start_pose_backface_summary.json"))
EX7 = R + "work_dirs/cvpr_results/exp7/episodes/mp3d150/"
COVI = R + "work_dirs/exp5_future_view/task0/preprocessing/coverage/"
T = 20
ALL14 = ["bannerman", "dunnottar", "fushimi", "liberty", "pisa", "redeemer", "barts", "colosseum", "eiffel", "pantheon",
         "sestino_museum", "alhambra", "bridge", "neuschwanstein"]
rel = lambda p: p.replace(R, "")  # noqa: E731

inside = set(BFS["start_pose_inside_mesh"])
bf_steps = {}
for r in csv.DictReader(open(BF)):
    if float(r["back_face_share"]) >= 0.05:
        bf_steps.setdefault((r["scene_id"], int(r["start_id"])), []).append(int(r["step_of_V3-T0-D1_episode"]))


def gt_outdoor(s, k):
    if k == 0:
        z = np.load(A1 + f"{s}.npz")
        return z["gt_points"].astype(np.float64), float(A1J[s]["roi_box"]["visibility_ratio"]), rel(A1 + f"{s}.npz") + ":gt_points"
    p = G5 + f"{s}_s{k}.npz"
    if os.path.exists(p):
        z = np.load(p)
        return z["G"].astype(np.float64), float(z["vis"]), rel(p) + ":G"
    return None, None, "MISSING (start-k GT seed; needs magician-env GPU dump, a1_gtpoints_out.py pattern)"


def mono_outdoor(e, G, vis):
    root = os.path.dirname(os.path.dirname(R + e["episode_file"]))
    tag = json.load(open(R + e["episode_file"]))["tag"]
    tr = cKDTree(G)
    cov = np.zeros(len(G), bool)
    for t in range(T + 1):
        sp = np.load(f"{root}/svc/{tag}/svc_{e['scene']}_s{e['start']}_t{t}.npz")["sample_points"].astype(np.float64)
        if len(sp):
            for idx in tr.query_ball_point(sp, r=1.0 * (1 - 1e-12)):
                cov[idx] = True
    return float(cov.sum() / len(G) / vis), f"{rel(root)}/svc/{tag}"


HDR = ["domain", "scene", "start", "row_type", "split", "metric", "magb_cov20", "rayscout_cov20", "delta_rayscout_minus_magb",
       "magb_cov20_mono", "rayscout_cov20_mono", "delta_mono", "magb_record", "rayscout_record", "magb_svc_dir", "rayscout_svc_dir",
       "gt_points_source", "per_point_cpu_recompute_equal_stored", "start_inside_mesh", "rayscout_traj_backface_ge5pct_steps", "notes"]
rows = []
# ------------------------------------------------------------------ outdoor
for s in ALL14:
    per = []
    for k in range(5):
        em = json.load(open(T1 + f"MAG-B/{s}_s{k}.json"))
        eo = json.load(open(T1 + f"V3-T0-D1/{s}_s{k}.json"))
        G, vis, gsrc = gt_outdoor(s, k)
        eq, sm, so = "GT_MISSING", "", ""
        if G is not None:
            cm, sm = mono_outdoor(em, G, vis)
            co, so = mono_outdoor(eo, G, vis)
            eq = str(cm == em["coverage_mono"][T] and co == eo["coverage_mono"][T])
        else:
            sm = rel(os.path.dirname(os.path.dirname(R + em["episode_file"]))) + "/svc/" + json.load(open(R + em["episode_file"]))["tag"]
            so = rel(os.path.dirname(os.path.dirname(R + eo["episode_file"]))) + "/svc/" + json.load(open(R + eo["episode_file"]))["tag"]
        mo, oo = em["coverage_official"][T], eo["coverage_official"][T]
        mm, om = em["coverage_mono"][T], eo["coverage_mono"][T]
        key = f"{s}:{k}"
        notes = []
        if "exp5_future_view" in em["episode_file"]:
            notes.append("MAG-B record imported from EXP5 Task 2 (historical, same M-protocol)")
        if key in BFS["flagged_any_step"]:
            notes.append("back-face audit flagged (manifest/start_pose_backface_summary.json)")
        rows.append(["outdoor", s, k, "episode", em["split"], "coverage_official (Table 1); mono = t25 cov_mono", mo, oo, oo - mo, mm, om, om - mm,
                     rel(T1 + f"MAG-B/{s}_s{k}.json"), rel(T1 + f"V3-T0-D1/{s}_s{k}.json"), sm, so, gsrc, eq,
                     key in inside, ";".join(map(str, bf_steps.get((s, k), []))), " | ".join(notes)])
        per.append((mo, oo, mm, om))
    a = np.asarray(per)
    rows.append(["outdoor", s, "mean5", "scene_mean", em["split"], "start-mean over 5 official starts", *a[:, 0:2].mean(0), a[:, 1].mean() - a[:, 0].mean(),
                 *a[:, 2:4].mean(0), a[:, 3].mean() - a[:, 2].mean(), "", "", "", "", "", "", "", "", "includes starts flagged inside mesh" if any(f"{s}:{k}" in inside for k in range(5)) else ""])
# ------------------------------------------------------------------ indoor
lv = {}
cache = {}
for f in sorted(glob.glob(EX7 + "OURS/*.json")):
    eo = json.load(open(f))
    em = json.load(open(EX7 + "MAG-B/" + os.path.basename(f)))
    assert em["scene_id"] == eo["scene_id"] and em["start_id"] == eo["start_id"] and em["start_pose"] == eo["start_pose"]
    key = eo["scene_id"]
    if key not in cache:
        z = np.load(COVI + key + ".npz")
        cache[key] = (z["pts"], z["visible"], float(z["eps_rt"]))
    pts, vis, eps = cache[key]
    eqs, dirs = [], []
    for e in (em, eo):
        d = os.path.dirname(R + e["source"])
        cov = np.zeros(len(pts), bool)
        for t in range(T + 1):
            sp = np.load(f"{d}/svc/svc_t{t}.npz")["sample_points"].astype(np.float64)
            if len(sp):
                dd, _ = cKDTree(sp).query(pts, k=1, distance_upper_bound=eps, workers=-1)
                cov |= np.isfinite(dd)
        eqs.append(float((cov & vis).sum() / max(1, vis.sum())) == e["coverage"][T])
        dirs.append(rel(d) + "/svc")
    mo, oo = em["coverage"][T], eo["coverage"][T]
    notes = "MAG-B record REUSED from EXP5 Task 2 indoor" if em["source_status"] == "REUSED" else ""
    rows.append(["indoor", key, eo["start_id"], "episode", f"{eo['split']} (task2_subset={eo['task2_subset']})", "C_obs (monotone, 300k GT points)", mo, oo, oo - mo,
                 "", "", "", rel(EX7 + "MAG-B/" + os.path.basename(f)), rel(f), dirs[0], dirs[1], rel(COVI + key + ".npz") + ":pts,visible",
                 str(all(eqs)), "n/a", "n/a", notes])
    lv.setdefault((key, eo["split"]), []).append((mo, oo))
for (key, sp), v in sorted(lv.items()):
    a = np.asarray(v)
    rows.append(["indoor", key, f"mean{len(v)}", "level_mean", sp, f"start-mean over {len(v)} EXP7 starts", *a.mean(0), a[:, 1].mean() - a[:, 0].mean(),
                 "", "", "", "", "", "", "", "", "", "", "", ""])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as fo:
    w = csv.writer(fo)
    w.writerow(HDR)
    for r in rows:
        w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r])
print("wrote", OUT, len(rows), "rows")
