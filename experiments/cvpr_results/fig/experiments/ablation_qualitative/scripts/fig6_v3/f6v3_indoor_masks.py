"""EXP9 Fig. 6 v3 -- indoor candidate pool expansion (user 2026-11-11 23:00, 01_GAP_ANALYSIS "Fig. 6 室内候选扩充").
CPU only, seen2scene env, read-only on inputs.  Usage:  $PY -I -B f6v3_indoor_masks.py

Pool = all 44 EXP7 MP3D-150 indoor episodes (22 levels x 2 starts, HO + VALSEL) of manifests/fig6_cov20_candidates.csv
(row_type == episode).  Ranked by delta = C_obs@20(Ours) - C_obs@20(MAGICIAN) (descending; ties -> level, start).
Candidates (frozen rule): the 4 episodes with the largest delta + the 2 episodes nearest the pool median delta that are not
already in the main figure (oLBMNvg9in8_L2 S50, TbHJrupSAjP_L2 S2); ties -> lower rank.
Masks = validated v1 indoor_run (scripts/fig6/fig6_masks.py, unchanged) with the v1 / v2 hard checks (curve C[0..20] == stored to
1e-9, svc pose_idx == executed, shared start and C[0], Ours sha256, C_obs@20 == the candidates csv (6 decimals)).
Output: work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v3_indoor/<case>.npz, pool_ranking.csv, v3_indoor_cases.csv,
masks_manifest.csv, masks_summary.json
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
import fig6_masks as V1  # noqa: E402
import f6v2_masks as V2  # noqa: E402

CAND = EXP9 + "manifests/fig6_cov20_candidates.csv"
OUT = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v3_indoor/"
IN_MAIN = {("oLBMNvg9in8_L2", "50"), ("TbHJrupSAjP_L2", "2")}
N_TOP, N_MED = 4, 2


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    pool = [r for r in csv.DictReader(open(CAND)) if r["domain"] == "indoor" and r["row_type"] == "episode"]
    assert len(pool) == 44 and len({r["scene"] for r in pool}) == 22, (len(pool), len({r["scene"] for r in pool}))
    for r in pool:
        r["delta"] = float(r["rayscout_cov20"]) - float(r["magb_cov20"])
        r["split_tag"] = r["split"].split()[0]
    pool.sort(key=lambda r: (-r["delta"], r["scene"], int(r["start"])))
    for i, r in enumerate(pool):
        r["rank"] = i + 1                                                          # 1 = largest delta
    med = float(np.median([r["delta"] for r in pool]))
    top = pool[:N_TOP]
    rest = [r for r in pool if r not in top and (r["scene"], r["start"]) not in IN_MAIN]
    near = sorted(rest, key=lambda r: (abs(r["delta"] - med), r["rank"]))[:N_MED]
    for r in top:
        r["role"] = f"largest delta (rank {r['rank']}/44)"
    for r in near:
        r["role"] = f"nearest the median delta {med:+.4f} (rank {r['rank']}/44, |d - med| {abs(r['delta'] - med):.4f})"
    cands = top + sorted(near, key=lambda r: r["rank"])
    with open(OUT + "pool_ranking.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "level", "start", "split", "magb_cobs20", "ours_cobs20", "delta", "selected", "in_main_figure"])
        for r in pool:
            w.writerow([r["rank"], r["scene"], r["start"], r["split_tag"], r["magb_cov20"], r["rayscout_cov20"], f"{r['delta']:+.6f}",
                        r.get("role", ""), (r["scene"], r["start"]) in IN_MAIN])
    rows, cases = [], []
    for r in cands:
        c = {"domain": "indoor", "scene": r["scene"], "start": r["start"], "split": r["split"]}
        c.update(V2.paths(c))
        name, start = V1.case_name(c), int(r["start"])
        src, _ = c["gt_points_source"].split(":")
        z = np.load(REPO + src)
        G32, visible, eps = z["pts"], z["visible"].astype(bool), float(z["eps_rt"])
        G = G32.astype(np.float64)
        mag, ours = [V1.indoor_run(c[k], r["scene"], start, G, visible, eps) for k in ("magb_record", "rayscout_record")]
        if mag["start_key"] != ours["start_key"] or mag["c0"] != ours["c0"]:
            raise SystemExit(f"STOP: {name}: methods do not share the start")
        if ours["sha"] != V1.OURS_SHA:
            raise SystemExit(f"STOP: {name}: Ours checkpoint sha {ours['sha']} != frozen V3-T0 final.pt")
        for run, col in ((mag, "magb_cov20"), (ours, "rayscout_cov20")):
            if abs(run["official"] - float(r[col])) > 5e-7:
                raise SystemExit(f"STOP: {name}: candidates csv {col} {r[col]} != record {run['official']}")
        card = json.load(open(V1.CARDS + r["scene"] + ".json"))
        np.savez_compressed(OUT + name + ".npz", gt_points=G32, visible=visible, mask_mag=mag["mask"], mask_ours=ours["mask"],
                            first_mag=mag["first"], first_ours=ours["first"], traj_mag=mag["traj"], traj_ours=ours["traj"],
                            pose_idx_mag=mag["pose_idx"], pose_idx_ours=ours["pose_idx"],
                            cov20_official_mag=mag["official"], cov20_official_ours=ours["official"],
                            cov20_recomputed_mag=mag["recomputed"], cov20_recomputed_ours=ours["recomputed"],
                            domain="indoor", scene=r["scene"], start=start, step=V1.T, floor_m=card["floor_m"], ceiling_m=card["ceiling_m"],
                            height_m=card["height_m"], k_I=card["k_I"], s_rt=card["s_rt"], eps=eps, box_m=np.asarray(card["box_m"]))
        cases.append({"domain": "indoor", "scene": r["scene"], "start": r["start"], "split": r["split"], "split_tag": r["split_tag"],
                      "rank": r["rank"], "delta": f"{r['delta']:+.6f}", "role": r["role"], "magb_cov20": r["magb_cov20"],
                      "rayscout_cov20": r["rayscout_cov20"]})
        for meth, run in (("MAGICIAN (MAG-B)", mag), ("Ours (V3-T0 + D1)", ours)):
            rows.append({"case": name, "level": r["scene"], "start": start, "split": r["split_tag"], "rank": r["rank"], "role": r["role"],
                         "method": meth, "n_gt": len(G), "n_observed": int(run["mask"].sum()),
                         "official_cov20": f"{run['official']:.12f}", "official_metric": run["official_metric"],
                         "recomputed_cov20": f"{run['recomputed']:.12f}", "stored_check_cov20": f"{run['stored_check']:.12f}",
                         "check_metric": run["check_metric"], "curve_0_20_max_abs_diff": f"{run['maxdiff']:.3e}",
                         "curve_0_20_bitwise_equal": run["bitwise"], "check_pass_1e-9": run["maxdiff"] <= V1.TOL,
                         "v1_npz_bitwise_identical": "n/a (new case)", "start_key": run["start_key"], "c0": f"{run['c0']:.12f}",
                         "ckpt_sha256": run["sha"], "record": c["magb_record"] if run is mag else c["rayscout_record"],
                         "episode_file": run["episode_file"], "svc_dir": run["svc"], "gt_source": c["gt_points_source"],
                         "npz": V1.rel(OUT + name + ".npz")})
        print(f"{name:30s} rank {r['rank']:2d} {r['split_tag']:6s} d {r['delta']:+.4f} | MAG {mag['official']:.6f} chk {mag['recomputed']:.10f} "
              f"(bitwise {mag['bitwise']}) | Ours {ours['official']:.6f} chk {ours['recomputed']:.10f} (bitwise {ours['bitwise']})", flush=True)
    with open(OUT + "v3_indoor_cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cases[0].keys()))
        w.writeheader()
        w.writerows(cases)
    with open(OUT + "masks_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump({"pool": "44 EXP7 MP3D-150 indoor episodes (manifests/fig6_cov20_candidates.csv)", "candidates_csv_sha256": sha256(CAND),
               "median_delta": med, "rule": f"top {N_TOP} delta + {N_MED} nearest the median not in the main figure",
               "selected": [V1.case_name({"domain": "indoor", **c}) for c in cases], "mask_code_sha256": sha256(EXP9 + "scripts/fig6/fig6_masks.py"),
               "all_checks_pass": all(x["check_pass_1e-9"] for x in rows), "all_bitwise": all(x["curve_0_20_bitwise_equal"] for x in rows)},
              open(OUT + "masks_summary.json", "w"), indent=1)
    print("median delta", med, "| wrote", OUT)


if __name__ == "__main__":
    main()
