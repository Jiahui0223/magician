"""EXP9 Fig. 6 v3 -- per-GT-point observed masks after step 20 for the v3 cases (CPU only, seen2scene env, read-only on inputs).
Usage:  $PY -I -B f6v3_masks.py

Cases (user request 2026-11-11 22:40, reports/01_GAP_ANALYSIS.md "Fig. 6 v3"): the 5 frozen v2 columns
(manifests/fig6_v2_selection.csv) + 2 outdoor candidates for column 1: bridge s0 (Manhattan Bridge) and neuschwanstein s0.
Mask code = the validated v1 functions scripts/fig6/fig6_masks.py (outdoor_run / indoor_run, imported unchanged) with the same
hard checks as v1 / v2 (curve C[0..20] == stored to 1e-9, svc pose_idx == executed keys, shared start and C[0], Cov@20 == the
selection table, Ours sha256 == frozen V3-T0).  The Cov@20 reference is manifests/fig6_v2_selection.csv for the v2 columns and
manifests/fig6_cov20_candidates.csv (6 decimals) for the candidates.  The 5 v2 cases are additionally asserted bitwise identical
to work_dirs/.../fig6_v2/<case>.npz.
Output: work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v3/<case>.npz, v3_cases.csv, f6v3_masks_manifest.csv,
f6v3_masks_summary.json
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
sys.path.insert(0, EXP9 + "scripts/fig6_v2")
import fig6_masks as V1  # noqa: E402  (validated v1 mask code, unchanged)
import f6v2_masks as V2  # noqa: E402  (v2 path patterns)

SEL_V2 = EXP9 + "manifests/fig6_v2_selection.csv"
CAND = EXP9 + "manifests/fig6_cov20_candidates.csv"
V2_DIR = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v2/"
OUT = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v3/"
EXTRA = (("bridge", "0", "candidate (ii) for column 1: Manhattan Bridge s0 (user 2026-11-11 22:40)"),
         ("neuschwanstein", "0", "candidate (iii) for column 1: Neuschwanstein s0 (user 2026-11-11 22:40)"))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = []
    for r in csv.DictReader(open(SEL_V2)):
        cases.append({"domain": r["domain"], "scene": r["scene"], "start": r["start"], "split": r["split"],
                      "role": "main (v2 column %s)" % r["column"], "magb_cov20": r["magb_cov20"], "rayscout_cov20": r["rayscout_cov20"],
                      "cov_ref": "manifests/fig6_v2_selection.csv", "cov_tol": 5e-4})
    cand = {(x["scene"], x["start"]): x for x in csv.DictReader(open(CAND)) if x["row_type"] == "episode"}
    for scene, start, role in EXTRA:
        c = cand[(scene, start)]
        assert c["domain"] == "outdoor" and c["per_point_cpu_recompute_equal_stored"] == "True" and c["start_inside_mesh"] == "False", c
        cases.append({"domain": "outdoor", "scene": scene, "start": start, "split": c["split"], "role": role,
                      "magb_cov20": c["magb_cov20"], "rayscout_cov20": c["rayscout_cov20"], "cov_ref": "manifests/fig6_cov20_candidates.csv",
                      "cov_tol": 5e-7})
    a1 = json.load(open(V1.A1J))
    rows, same_v2 = [], {}
    for r in cases:
        r.update(V2.paths(r))
        name, start = V1.case_name(r), int(r["start"])
        src, keys = r["gt_points_source"].split(":")
        z = np.load(REPO + src)
        if r["domain"] == "outdoor":
            G32 = z[keys]
            G = G32.astype(np.float64)
            roi = a1[r["scene"]]["roi_box"]
            vis, eps = float(roi["visibility_ratio"]), float(roi["eps_rt"])
            assert eps == 1.0, eps
            runs = [V1.outdoor_run(r[c], r["scene"], start, G, vis, eps) for c in ("magb_record", "rayscout_record")]
            extra = {"box_lo": z["box_lo"], "box_hi": z["box_hi"], "visibility_ratio": vis, "eps": eps}
            visible = np.ones(len(G), bool)
        else:
            G32, visible, eps = z["pts"], z["visible"].astype(bool), float(z["eps_rt"])
            G = G32.astype(np.float64)
            runs = [V1.indoor_run(r[c], r["scene"], start, G, visible, eps) for c in ("magb_record", "rayscout_record")]
            card = json.load(open(V1.CARDS + r["scene"] + ".json"))
            extra = {"floor_m": card["floor_m"], "ceiling_m": card["ceiling_m"], "height_m": card["height_m"], "k_I": card["k_I"],
                     "s_rt": card["s_rt"], "eps": eps, "box_m": np.asarray(card["box_m"])}
        mag, ours = runs
        if mag["start_key"] != ours["start_key"] or mag["c0"] != ours["c0"]:
            raise SystemExit(f"STOP: {name}: methods do not share the start")
        if ours["sha"] != V1.OURS_SHA:
            raise SystemExit(f"STOP: {name}: Ours checkpoint sha {ours['sha']} != frozen V3-T0 final.pt")
        for run, col in ((mag, "magb_cov20"), (ours, "rayscout_cov20")):
            if abs(run["official"] - float(r[col])) > r["cov_tol"]:
                raise SystemExit(f"STOP: {name}: {r['cov_ref']} {col} {r[col]} != record {run['official']}")
        arrs = dict(gt_points=G32, visible=visible, mask_mag=mag["mask"], mask_ours=ours["mask"],
                    first_mag=mag["first"], first_ours=ours["first"], traj_mag=mag["traj"], traj_ours=ours["traj"],
                    pose_idx_mag=mag["pose_idx"], pose_idx_ours=ours["pose_idx"],
                    cov20_official_mag=mag["official"], cov20_official_ours=ours["official"],
                    cov20_recomputed_mag=mag["recomputed"], cov20_recomputed_ours=ours["recomputed"],
                    domain=r["domain"], scene=r["scene"], start=start, step=V1.T, **extra)
        if os.path.exists(V2_DIR + name + ".npz"):
            o = np.load(V2_DIR + name + ".npz")
            if not (sorted(o.files) == sorted(arrs) and all(np.array_equal(o[k], np.asarray(arrs[k])) for k in o.files)):
                raise SystemExit(f"STOP: {name}: recomputed arrays differ from the v2 npz")
            same_v2[name] = True
        np.savez_compressed(OUT + name + ".npz", **arrs)
        for meth, run in (("MAGICIAN (MAG-B)", mag), ("Ours (V3-T0 + D1)", ours)):
            rows.append({"case": name, "domain": r["domain"], "scene": r["scene"], "start": start, "split": r["split"], "role": r["role"],
                         "method": meth, "step": V1.T, "n_gt": len(G), "n_observed": int(run["mask"].sum()),
                         "official_cov20": f"{run['official']:.12f}", "official_metric": run["official_metric"],
                         "recomputed_cov20": f"{run['recomputed']:.12f}", "stored_check_cov20": f"{run['stored_check']:.12f}",
                         "check_metric": run["check_metric"], "curve_0_20_max_abs_diff": f"{run['maxdiff']:.3e}",
                         "curve_0_20_bitwise_equal": run["bitwise"], "check_pass_1e-9": run["maxdiff"] <= V1.TOL,
                         "v1_npz_bitwise_identical": same_v2.get(name, "n/a (new case)"), "cov_reference": r["cov_ref"],
                         "start_key": run["start_key"], "c0": f"{run['c0']:.12f}", "ckpt_sha256": run["sha"],
                         "record": r["magb_record"] if run is mag else r["rayscout_record"], "episode_file": run["episode_file"],
                         "svc_dir": run["svc"], "gt_source": r["gt_points_source"], "npz": V1.rel(OUT + name + ".npz")})
        print(f"{name:32s} MAG off {mag['official']:.4f} chk {mag['recomputed']:.10f} (bitwise {mag['bitwise']}) | Ours off "
              f"{ours['official']:.4f} chk {ours['recomputed']:.10f} (bitwise {ours['bitwise']}) | v2 identical {same_v2.get(name, 'new')}",
              flush=True)
    with open(OUT + "v3_cases.csv", "w", newline="") as f:
        keys = ["domain", "scene", "start", "split", "role", "magb_cov20", "rayscout_cov20", "cov_ref"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(cases)
    with open(OUT + "f6v3_masks_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump({"mask_code": V1.rel(EXP9 + "scripts/fig6/fig6_masks.py"), "mask_code_sha256": sha256(EXP9 + "scripts/fig6/fig6_masks.py"),
               "selection_v2_sha256": sha256(SEL_V2), "candidates_csv_sha256": sha256(CAND), "n_cases": len(cases),
               "all_checks_pass": all(x["check_pass_1e-9"] for x in rows), "all_bitwise": all(x["curve_0_20_bitwise_equal"] for x in rows),
               "v2_cases_bitwise_identical": same_v2}, open(OUT + "f6v3_masks_summary.json", "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
