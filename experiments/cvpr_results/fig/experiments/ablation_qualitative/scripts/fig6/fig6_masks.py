"""EXP9 Fig. 6 (Step-20 observed surface coverage) -- per-GT-point observed masks after step 20 (CPU only, seen2scene env;
read-only on all inputs).  Usage:  $PY -I fig6_masks.py

Cases are read from the FROZEN selection manifests/fig6_case_selection.csv (5 cases; never re-selected here).  For every case
and both methods (MAGICIAN = MAG-B record, Ours = V3-T0-D1 / EXP7 OURS record, exactly the record paths of the CSV) the
per-point observed mask after the observations t = 0..20 (i.e. the value C[20]) is recomputed from the stored service records:

  outdoor (Macarons++, Table 1)  uncapped 'mono' rule of t25_out_cov.py: a GT target point (frozen simulator GT sample of
                                 start 0, geometry_roi_audit/a1/<scene>.npz:gt_points) is observed once any 10 % sample point
                                 (svc sample_points) of t <= 20 lies within eps * (1 - 1e-12), eps = 1.0 runtime unit;
                                 Cov = |observed| / n_gt / visibility_ratio  (== stored coverage_mono[t])
  indoor  (MP3D, EXP7 MP3D-150)  mp3d_sim.Coverage rule: GT point (300k cached points) observed once a sample point of t <= 20
                                 lies within eps_rt (cKDTree distance_upper_bound); C_obs = |observed & visible| / |visible|
                                 (== stored coverage[t], metrics Cov@20)

Hard checks (any failure -> SystemExit, nothing written for that run): recomputed curve C[0..20] equals the stored curve to
1e-9 (bitwise equality is reported separately); svc pose_idx[t] == recorded executed key[t]; both methods start from the same
pose with the same C[0]; the CSV Cov@20 values equal the records; Ours checkpoint sha256 is the frozen V3-T0 final.pt.
Output: work_dirs/cvpr_results/exp9_ablation_qualitative/fig6/<case>.npz + fig6_masks_manifest.csv
"""
import csv
import hashlib
import json
import os

import numpy as np
from scipy.spatial import cKDTree

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
EXP9 = REPO + "experiments/cvpr_results/fig/experiments/ablation_qualitative/"
SEL = EXP9 + "manifests/fig6_case_selection.csv"
OUT = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig6/"
A1J = REPO + "experiments/cvpr_results/fig/experiments/protocol/audit/geometry_roi/results/a1_gt_target.json"
CARDS = REPO + "work_dirs/exp5_future_view/task0/preprocessing/scenes/"
T = 20                                   # Cov@20 = coverage after observations t = 0..20
TOL = 1e-9
WORKERS = 4                              # kept small: gpu114 timing runs own cores 0-47 (run under taskset -c 56-63)
OURS_SHA = "7ed0ddd72bb91d1e8c6563f3192201c24a49fe862b49d2387ea8770915145ab6"
rel = lambda p: p.replace(REPO, "")  # noqa: E731


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def case_name(r):
    return f"outdoor_{r['scene']}_s{r['start']}" if r["domain"] == "outdoor" else f"indoor_{r['scene']}_S{r['start']}"


# ------------------------------------------------------------------------------------------------ outdoor (Table 1 records)
def outdoor_run(rec_path, scene, start, G, vis, eps):
    rec = json.load(open(REPO + rec_path))
    assert rec["scene"] == scene and int(rec["start"]) == start, (rec_path, rec["scene"], rec["start"])
    ep = json.load(open(REPO + rec["episode_file"]))
    svc = os.path.join(os.path.dirname(os.path.dirname(REPO + rec["episode_file"])), "svc", ep["tag"])
    tree = cKDTree(G)
    covered = np.zeros(len(G), bool)
    first = np.full(len(G), -1, np.int16)
    curve, cams, poses = [], [], []
    for t in range(T + 1):
        z = np.load(f"{svc}/svc_{scene}_s{start}_t{t}.npz")
        assert int(z["t"]) == t and str(z["scene_key"]) == f"{scene}/{start}", (svc, t)
        if list(map(int, z["pose_idx"])) != json.loads(rec["executed_keys"][t]):
            raise SystemExit(f"STOP: svc pose_idx != executed_keys at t={t} ({rec_path})")
        sp = z["sample_points"].astype(np.float64)
        new = np.zeros(len(G), bool)
        if len(sp):
            for idx in tree.query_ball_point(sp, r=eps * (1 - 1e-12)):   # exactly the t25_out_cov cov_mono test
                new[idx] = True
        first[new & ~covered] = t
        covered |= new
        curve.append(float(covered.sum()) / len(G) / vis)
        cams.append(z["cam_center"].astype(np.float64))
        poses.append(z["pose_idx"].astype(np.int64))
    stored = np.asarray(rec["coverage_mono"][:T + 1], np.float64)
    diff = float(np.abs(np.asarray(curve) - stored).max())
    if diff > TOL:
        raise SystemExit(f"STOP: mono curve recompute differs from stored coverage_mono ({rec_path}): max |d| = {diff}")
    return {"mask": covered, "first": first, "traj": np.asarray(cams), "pose_idx": np.asarray(poses), "rec": rec,
            "recomputed": curve[T], "stored_check": float(stored[T]), "check_metric": "coverage_mono[20]",
            "bitwise": bool(np.all(np.asarray(curve) == stored)), "maxdiff": diff, "official": float(rec["coverage_official"][T]),
            "official_metric": "coverage_official[20] (Table 1)", "c0": float(rec["coverage_official"][0]),
            "start_key": rec["executed_keys"][0], "sha": rec["ckpt_sha256"], "svc": rel(svc),
            "episode_file": rec["episode_file"]}


# ------------------------------------------------------------------------------------------------ indoor (EXP7 MP3D-150 records)
def indoor_run(rec_path, level, start, pts, visible, eps):
    rec = json.load(open(REPO + rec_path))
    assert rec["scene_id"] == level and int(rec["start_id"]) == start, (rec_path, rec["scene_id"], rec["start_id"])
    svc = os.path.join(os.path.dirname(REPO + rec["source"]), "svc")
    covered = np.zeros(len(pts), bool)
    first = np.full(len(pts), -1, np.int16)
    curve, cams, poses = [], [], []
    for t in range(T + 1):
        z = np.load(f"{svc}/svc_t{t}.npz")
        assert int(z["t"]) == t and str(z["scene_key"]) == f"{level}/{start}", (svc, t)
        if list(map(int, z["pose_idx"])) != list(map(int, rec["executed"][t])):
            raise SystemExit(f"STOP: svc pose_idx != executed at t={t} ({rec_path})")
        sp = z["sample_points"].astype(np.float64)
        if len(sp):                                                  # exactly mp3d_sim.Coverage._near / update
            d, _ = cKDTree(sp).query(pts, k=1, distance_upper_bound=eps, workers=WORKERS)
            new = np.isfinite(d)
            first[new & ~covered] = t
            covered |= new
        curve.append(float((covered & visible).sum() / max(1, visible.sum())))   # mp3d_sim.Coverage.value
        cams.append(z["cam_center"].astype(np.float64))
        poses.append(z["pose_idx"].astype(np.int64))
    stored = np.asarray(rec["coverage"][:T + 1], np.float64)
    diff = float(np.abs(np.asarray(curve) - stored).max())
    if diff > TOL:
        raise SystemExit(f"STOP: C_obs curve recompute differs from stored coverage ({rec_path}): max |d| = {diff}")
    if abs(float(rec["metrics"]["Cov@20"]) - stored[T]) > TOL:
        raise SystemExit(f"STOP: metrics Cov@20 != coverage[20] ({rec_path})")
    return {"mask": covered & visible, "first": np.where(visible, first, -1).astype(np.int16), "traj": np.asarray(cams),
            "pose_idx": np.asarray(poses), "rec": rec, "recomputed": curve[T], "stored_check": float(stored[T]),
            "check_metric": "C_obs coverage[20] (= metrics Cov@20)", "bitwise": bool(np.all(np.asarray(curve) == stored)),
            "maxdiff": diff, "official": float(rec["metrics"]["Cov@20"]), "official_metric": "C_obs Cov@20 (EXP7 MP3D-150)",
            "c0": float(rec["coverage"][0]), "start_key": json.dumps(rec["executed"][0]), "sha": rec["checkpoint_sha"],
            "svc": rel(svc), "episode_file": rec["source"]}


def main():
    os.makedirs(OUT, exist_ok=True)
    sel = list(csv.DictReader(open(SEL)))
    assert len(sel) == 5, len(sel)
    a1 = json.load(open(A1J))
    rows = []
    for r in sel:
        name, start = case_name(r), int(r["start"])
        src, keys = r["gt_points_source"].split(":")
        extra = {}
        if r["domain"] == "outdoor":
            z = np.load(REPO + src)
            G32 = z[keys]
            G = G32.astype(np.float64)
            roi = a1[r["scene"]]["roi_box"]
            vis, eps = float(roi["visibility_ratio"]), float(roi["eps_rt"])
            assert eps == 1.0, eps
            runs = [outdoor_run(r[c], r["scene"], start, G, vis, eps) for c in ("magb_record", "rayscout_record")]
            extra = {"box_lo": z["box_lo"], "box_hi": z["box_hi"], "visibility_ratio": vis, "eps": eps}
            visible = np.ones(len(G), bool)              # outdoor: visibility is a scalar normaliser, not a per-point mask
            up = "runtime y-up (Macarons++ OBJ x 10)"
        else:
            z = np.load(REPO + src)
            G32, visible, eps = z["pts"], z["visible"].astype(bool), float(z["eps_rt"])
            G = G32.astype(np.float64)
            runs = [indoor_run(r[c], r["scene"], start, G, visible, eps) for c in ("magb_record", "rayscout_record")]
            card = json.load(open(CARDS + r["scene"] + ".json"))
            extra = {"floor_m": card["floor_m"], "ceiling_m": card["ceiling_m"], "height_m": card["height_m"], "k_I": card["k_I"],
                     "s_rt": card["s_rt"], "eps": eps, "box_m": np.asarray(card["box_m"])}
            up = "runtime y-up (MP3D z-up metres x 7, mp3d_sim.zup_m_to_rt)"
        mag, ours = runs
        # same start pose and the same C[0] for both methods (pairing guard)
        if mag["start_key"] != ours["start_key"] or mag["c0"] != ours["c0"]:
            raise SystemExit(f"STOP: {name}: methods do not share the start ({mag['start_key']} / {ours['start_key']}, C0 {mag['c0']} / {ours['c0']})")
        if ours["sha"] != OURS_SHA:
            raise SystemExit(f"STOP: {name}: Ours checkpoint sha {ours['sha']} != frozen V3-T0 final.pt")
        for run, col in ((mag, "magb_cov20"), (ours, "rayscout_cov20")):
            if abs(run["official"] - float(r[col])) > 5e-7:              # CSV holds 6 decimals
                raise SystemExit(f"STOP: {name}: selection CSV {col} {r[col]} != record {run['official']}")
        np.savez_compressed(OUT + name + ".npz", gt_points=G32, visible=visible, mask_mag=mag["mask"], mask_ours=ours["mask"],
                            first_mag=mag["first"], first_ours=ours["first"], traj_mag=mag["traj"], traj_ours=ours["traj"],
                            pose_idx_mag=mag["pose_idx"], pose_idx_ours=ours["pose_idx"],
                            cov20_official_mag=mag["official"], cov20_official_ours=ours["official"],
                            cov20_recomputed_mag=mag["recomputed"], cov20_recomputed_ours=ours["recomputed"],
                            domain=r["domain"], scene=r["scene"], start=start, step=T, **extra)
        for meth, run in (("MAGICIAN (MAG-B)", mag), ("Ours (V3-T0 + D1)", ours)):
            rows.append({"case": name, "domain": r["domain"], "scene": r["scene"], "start": start, "split": r["split"], "rule": r["rule"],
                         "method": meth, "step": T, "n_gt": len(G), "n_observed": int(run["mask"].sum()),
                         "official_cov20": f"{run['official']:.12f}", "official_metric": run["official_metric"],
                         "recomputed_cov20": f"{run['recomputed']:.12f}", "stored_check_cov20": f"{run['stored_check']:.12f}",
                         "check_metric": run["check_metric"], "curve_0_20_max_abs_diff": f"{run['maxdiff']:.3e}",
                         "curve_0_20_bitwise_equal": run["bitwise"], "check_pass_1e-9": run["maxdiff"] <= TOL,
                         "start_key": run["start_key"], "c0": f"{run['c0']:.12f}", "ckpt_sha256": run["sha"],
                         "record": r["magb_record"] if run is mag else r["rayscout_record"], "episode_file": run["episode_file"],
                         "svc_dir": run["svc"], "gt_source": r["gt_points_source"], "frame": up, "npz": rel(OUT + name + ".npz")})
        print(f"{name:32s} MAG off {mag['official']:.4f} chk {mag['recomputed']:.10f} (bitwise {mag['bitwise']}) | "
              f"Ours off {ours['official']:.4f} chk {ours['recomputed']:.10f} (bitwise {ours['bitwise']}) | n_gt {len(G)}", flush=True)
    with open(OUT + "fig6_masks_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump({"selection_csv": rel(SEL), "selection_csv_sha256": sha256(SEL), "step": T, "tolerance": TOL, "n_cases": len(sel),
               "all_checks_pass": all(x["check_pass_1e-9"] for x in rows), "all_bitwise": all(x["curve_0_20_bitwise_equal"] for x in rows)},
              open(OUT + "fig6_masks_summary.json", "w"), indent=1)
    print("wrote", OUT, "| all bitwise:", all(x["curve_0_20_bitwise_equal"] for x in rows))


if __name__ == "__main__":
    main()
