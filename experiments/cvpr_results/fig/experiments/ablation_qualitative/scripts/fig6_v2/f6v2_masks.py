"""EXP9 Fig. 6 v2 (coloured) -- per-GT-point observed masks after step 20 for the FROZEN v2 selection (CPU only, seen2scene env,
read-only on all inputs).  Usage:  $PY -I f6v2_masks.py

The mask code is NOT re-implemented: outdoor_run / indoor_run are imported unchanged from the validated v1 script
scripts/fig6/fig6_masks.py (outdoor = t25_out_cov 'mono' rule, indoor = mp3d_sim.Coverage C_obs rule; every curve C[0..20]
asserted equal to the stored curve to 1e-9, svc pose_idx == executed keys, shared start, CSV Cov@20 == record, Ours sha).
This wrapper only (a) reads manifests/fig6_v2_selection.csv (5 cases, never re-selected here), (b) derives the record and
GT-point paths with exactly the v1 path patterns (manifests/fig6_case_selection.csv), (c) applies the same hard checks as
v1 main(), and (d) for the 3 cases kept from v1 additionally asserts that the new npz arrays are bitwise identical to the v1
npz.  Output (new directory, v1 files untouched): work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v2/<case>.npz,
f6v2_masks_manifest.csv, f6v2_masks_summary.json
"""
import csv
import hashlib
import json
import os
import sys

import numpy as np

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
EXP9 = REPO + "experiments/cvpr_results/fig/experiments/ablation_qualitative/"
sys.path.insert(0, EXP9 + "scripts/fig6")
import fig6_masks as V1  # noqa: E402  (validated v1 mask code, imported unchanged)

SEL = EXP9 + "manifests/fig6_v2_selection.csv"
V1_DIR = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig6/"
OUT = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v2/"
rel = V1.rel


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def paths(r):
    """Record / GT paths with exactly the v1 patterns of manifests/fig6_case_selection.csv."""
    s, k = r["scene"], int(r["start"])
    if r["domain"] == "outdoor":
        return {"magb_record": f"work_dirs/cvpr_results/table1/episodes/MAG-B/{s}_s{k}.json",
                "rayscout_record": f"work_dirs/cvpr_results/table1/episodes/V3-T0-D1/{s}_s{k}.json",
                "gt_points_source": f"work_dirs/cvpr_results/geometry_roi_audit/a1/{s}.npz:gt_points"}
    return {"magb_record": f"work_dirs/cvpr_results/exp7/episodes/mp3d150/MAG-B/{s}_S{k}.json",
            "rayscout_record": f"work_dirs/cvpr_results/exp7/episodes/mp3d150/OURS/{s}_S{k}.json",
            "gt_points_source": f"work_dirs/exp5_future_view/task0/preprocessing/coverage/{s}.npz:pts,visible"}


def main():
    os.makedirs(OUT, exist_ok=True)
    sel = list(csv.DictReader(open(SEL)))
    assert len(sel) == 5 and [x["domain"] for x in sel] == ["outdoor"] * 3 + ["indoor"] * 2, sel
    v1sel = {(x["scene"], x["start"]): x for x in csv.DictReader(open(V1.SEL))}
    a1 = json.load(open(V1.A1J))
    rows, v1cmp = [], {}
    for r in sel:
        r = {**r, **paths(r)}
        if (r["scene"], r["start"]) in v1sel:                       # kept case: the derived paths must equal the v1 CSV
            o = v1sel[(r["scene"], r["start"])]
            for c in ("magb_record", "rayscout_record", "gt_points_source"):
                assert o[c] == r[c], (r["scene"], c, o[c], r[c])
        name, start = V1.case_name(r), int(r["start"])
        src, keys = r["gt_points_source"].split(":")
        for c in ("magb_record", "rayscout_record"):
            assert os.path.exists(REPO + r[c]), r[c]
        if r["domain"] == "outdoor":
            z = np.load(REPO + src)
            G32 = z[keys]
            G = G32.astype(np.float64)
            roi = a1[r["scene"]]["roi_box"]
            vis, eps = float(roi["visibility_ratio"]), float(roi["eps_rt"])
            assert eps == 1.0, eps
            runs = [V1.outdoor_run(r[c], r["scene"], start, G, vis, eps) for c in ("magb_record", "rayscout_record")]
            extra = {"box_lo": z["box_lo"], "box_hi": z["box_hi"], "visibility_ratio": vis, "eps": eps}
            visible = np.ones(len(G), bool)
            up = "runtime y-up (Macarons++ OBJ x 10)"
        else:
            z = np.load(REPO + src)
            G32, visible, eps = z["pts"], z["visible"].astype(bool), float(z["eps_rt"])
            G = G32.astype(np.float64)
            runs = [V1.indoor_run(r[c], r["scene"], start, G, visible, eps) for c in ("magb_record", "rayscout_record")]
            card = json.load(open(V1.CARDS + r["scene"] + ".json"))
            extra = {"floor_m": card["floor_m"], "ceiling_m": card["ceiling_m"], "height_m": card["height_m"], "k_I": card["k_I"],
                     "s_rt": card["s_rt"], "eps": eps, "box_m": np.asarray(card["box_m"])}
            up = "runtime y-up (MP3D z-up metres x 7, mp3d_sim.zup_m_to_rt)"
        mag, ours = runs
        # identical hard checks as v1 main()
        if mag["start_key"] != ours["start_key"] or mag["c0"] != ours["c0"]:
            raise SystemExit(f"STOP: {name}: methods do not share the start ({mag['start_key']} / {ours['start_key']}, C0 {mag['c0']} / {ours['c0']})")
        if ours["sha"] != V1.OURS_SHA:
            raise SystemExit(f"STOP: {name}: Ours checkpoint sha {ours['sha']} != frozen V3-T0 final.pt")
        for run, col in ((mag, "magb_cov20"), (ours, "rayscout_cov20")):
            if abs(run["official"] - float(r[col])) > 5e-4:          # v2 CSV holds 3 decimals
                raise SystemExit(f"STOP: {name}: selection CSV {col} {r[col]} != record {run['official']}")
        arrs = dict(gt_points=G32, visible=visible, mask_mag=mag["mask"], mask_ours=ours["mask"],
                    first_mag=mag["first"], first_ours=ours["first"], traj_mag=mag["traj"], traj_ours=ours["traj"],
                    pose_idx_mag=mag["pose_idx"], pose_idx_ours=ours["pose_idx"],
                    cov20_official_mag=mag["official"], cov20_official_ours=ours["official"],
                    cov20_recomputed_mag=mag["recomputed"], cov20_recomputed_ours=ours["recomputed"],
                    domain=r["domain"], scene=r["scene"], start=start, step=V1.T, **extra)
        if os.path.exists(V1_DIR + name + ".npz"):                   # kept case: bitwise identical to the v1 npz
            o = np.load(V1_DIR + name + ".npz")
            same = sorted(o.files) == sorted(arrs) and all(np.array_equal(o[k], np.asarray(arrs[k])) for k in o.files)
            if not same:
                raise SystemExit(f"STOP: {name}: recomputed arrays differ from the v1 npz")
            v1cmp[name] = True
        np.savez_compressed(OUT + name + ".npz", **arrs)
        for meth, run in (("MAGICIAN (MAG-B)", mag), ("Ours (V3-T0 + D1)", ours)):
            rows.append({"case": name, "domain": r["domain"], "scene": r["scene"], "start": start, "split": r["split"],
                         "selection": r["reason"], "method": meth, "step": V1.T, "n_gt": len(G), "n_observed": int(run["mask"].sum()),
                         "official_cov20": f"{run['official']:.12f}", "official_metric": run["official_metric"],
                         "recomputed_cov20": f"{run['recomputed']:.12f}", "stored_check_cov20": f"{run['stored_check']:.12f}",
                         "check_metric": run["check_metric"], "curve_0_20_max_abs_diff": f"{run['maxdiff']:.3e}",
                         "curve_0_20_bitwise_equal": run["bitwise"], "check_pass_1e-9": run["maxdiff"] <= V1.TOL,
                         "v1_npz_bitwise_identical": v1cmp.get(name, "n/a (new case)"),
                         "start_key": run["start_key"], "c0": f"{run['c0']:.12f}", "ckpt_sha256": run["sha"],
                         "record": r["magb_record"] if run is mag else r["rayscout_record"], "episode_file": run["episode_file"],
                         "svc_dir": run["svc"], "gt_source": r["gt_points_source"], "frame": up, "npz": rel(OUT + name + ".npz")})
        print(f"{name:32s} MAG off {mag['official']:.4f} chk {mag['recomputed']:.10f} (bitwise {mag['bitwise']}) | "
              f"Ours off {ours['official']:.4f} chk {ours['recomputed']:.10f} (bitwise {ours['bitwise']}) | n_gt {len(G)} | "
              f"v1 npz identical: {v1cmp.get(name, 'new')}", flush=True)
    with open(OUT + "f6v2_masks_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump({"selection_csv": rel(SEL), "selection_csv_sha256": sha256(SEL), "mask_code": rel(EXP9 + "scripts/fig6/fig6_masks.py"),
               "mask_code_sha256": sha256(EXP9 + "scripts/fig6/fig6_masks.py"), "step": V1.T, "tolerance": V1.TOL, "n_cases": len(sel),
               "all_checks_pass": all(x["check_pass_1e-9"] for x in rows), "all_bitwise": all(x["curve_0_20_bitwise_equal"] for x in rows),
               "kept_cases_v1_npz_bitwise_identical": v1cmp}, open(OUT + "f6v2_masks_summary.json", "w"), indent=1)
    print("wrote", OUT, "| all bitwise:", all(x["curve_0_20_bitwise_equal"] for x in rows), "| v1 identical:", v1cmp)


if __name__ == "__main__":
    main()
