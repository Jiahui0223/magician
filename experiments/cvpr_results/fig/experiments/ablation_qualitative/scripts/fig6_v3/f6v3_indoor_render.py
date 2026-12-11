"""EXP9 Fig. 6 v3 -- indoor candidate sheet (magician env, PyTorch3D; ONE GPU: gpu114 physical GPU 0).
Usage:  CUDA_VISIBLE_DEVICES=0 $PY -I -B f6v3_indoor_render.py

Exactly the v3 indoor style (f6v3_render.py on top of f6v2_render.py): real textured matterport_mesh restricted to the
evaluator's GT domain D below the 2 m ceiling cut, back-face culling, elevation 60 deg, azimuth = unchanged v2 indoor rule
(argmax GT-render pixels observed by MAGICIAN or Ours), orthographic camera shared by the three rows, 128 px tiles, K = 48,
3x supersampling, 400 dpi, raw texture colours, renormalised barycentrics; 'Cov@20 = 0.xx' (C_obs@20) under rows 2-3.
Panel height = the v3 main figure's (raw/fig6_v3_draft/render_params.json), so a candidate column can replace an indoor
column of the main figure without rescaling.
Cases: work_dirs/.../fig6_v3_indoor/v3_indoor_cases.csv (f6v3_indoor_masks.py).
Output: experiments/cvpr_results/fig/fig6/fig6_v3_sources/indoor_candidates/ (sheet pdf/png, panels/, checks/,
indoor_candidates.csv, indoor_pool_ranking.csv, render_params.json)
"""
import csv
import json
import os
import shutil
import sys
import time

import torch

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
EXP9 = REPO + "experiments/cvpr_results/fig/experiments/ablation_qualitative/"
sys.path.insert(0, EXP9 + "scripts/fig6_v3")
import f6v3_render as R3  # noqa: E402  (imports + patches f6v2_render)

R2 = R3.R2
D = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v3_indoor/"
OUT = REPO + "experiments/cvpr_results/fig/fig6/fig6_v3_sources/indoor_candidates/"
R2.WD, R2.OUT = D, OUT                                                            # v2 functions read / write these directories
R2.T_IN = 0.30                                                                    # two-line column titles
MAIN_PARAMS = EXP9 + "raw/fig6_v3_draft/render_params.json"


def title(r):
    scan, lv = r["scene"].rsplit("_L", 1)
    return f"{scan} (L{lv}), start {r['start']}\n{r['split_tag']}"


def main():
    t0 = time.time()
    os.makedirs(OUT + "panels", exist_ok=True)
    dev = torch.device("cuda")
    cases = [dict(r) for r in csv.DictReader(open(D + "v3_indoor_cases.csv"))]
    for r in cases:
        r["name"] = R2.case_name(r)
    R2.title_of = lambda r: title(r)
    mm = {(x["case"], x["method"]): x for x in csv.DictReader(open(D + "masks_manifest.csv"))}
    covs = {r["name"]: {"mag": float(mm[(r["name"], "MAGICIAN (MAG-B)")]["official_cov20"]),
                        "ours": float(mm[(r["name"], "Ours (V3-T0 + D1)")]["official_cov20"])} for r in cases}
    ph = float(json.load(open(MAIN_PARAMS))["panel_height_in"])
    views, imgs, res = {}, {}, {}
    for r in cases:
        n = r["name"]
        views[n] = R2.plan_column(r, dev)                                          # unchanged v2 indoor rule
        pw = ph / views[n]["aspect"]
        torch.cuda.reset_peak_memory_stats()
        prep, im, camp, stats = R2.render_column(r, dev, int(round(pw * R2.DPI)), int(round(ph * R2.DPI)), views[n])
        camp["azimuth_rule"] = "v2 indoor rule (unchanged): argmax #GT-render pixels observed by MAGICIAN or Ours; ties -> smallest"
        imgs[n], res[n] = im, (prep, camp, stats, pw)
        for row, img in im.items():
            R2.save_panel(img, OUT + f"panels/{n}__{row}.png")
        print(f"{n:28s} az {camp['azimuth_deg']:.0f} | px share of GT: MAG {stats['mag']['pixel_share_of_gt_pixels']:.3f} Ours "
              f"{stats['ours']['pixel_share_of_gt_pixels']:.3f} | tiles {camp['tiling_check']['share_px_other_face_tile_vs_half_tile']:.5f} | "
              f"K-sat {camp['share_gt_pixels_all_k_layers_filled']:.4f} | overlay {camp['overlay_check']['depth_match_share_of_inside']:.3f} | "
              f"GPU {camp['gpu_peak_gb']:.2f} GB | {camp['wall_s']:.0f}s", flush=True)
    del dev
    torch.cuda.empty_cache()
    names = [r["name"] for r in cases]
    rows_by_case = {r["name"]: r for r in cases}
    pws = {n: res[n][3] for n in names}
    size = R3.draw(names, rows_by_case, imgs, views, pws, ph, covs, OUT + "indoor_candidates_sheet")
    out = []
    for r in cases:
        n = r["name"]
        prep, camp, stats, pw = res[n]
        chk = [mm[(n, m)] for m in ("MAGICIAN (MAG-B)", "Ours (V3-T0 + D1)")]
        out.append({
            "level": r["scene"], "start": r["start"], "split": r["split_tag"], "magb_cobs20": f"{float(r['magb_cov20']):.6f}",
            "ours_cobs20": f"{float(r['rayscout_cov20']):.6f}", "delta": r["delta"], "rank_of_44": r["rank"], "role": r["role"],
            "cov20_labels": f"MAGICIAN {covs[n]['mag']:.2f} / Ours {covs[n]['ours']:.2f}",
            "mask_check": "; ".join(f"{c['method']}: C_obs C[0..20] recomputed == stored, max|d| {c['curve_0_20_max_abs_diff']}, bitwise "
                                    f"{c['curve_0_20_bitwise_equal']}, Cov@20 {c['recomputed_cov20']}" for c in chk),
            "gt_alignment": f"GT re-sampled from D bitwise equal: {prep['alignment']['bitwise_equal']}; OBJ corner max "
                            f"{prep['obj_match']['corner_maxabs_m']:.1e} m",
            "render_checks": f"tile 128 vs 64 other-face {camp['tiling_check']['share_px_other_face_tile_vs_half_tile']:.5f}; K-saturated "
                             f"{camp['share_gt_pixels_all_k_layers_filled']:.4f}; layer0 vs plain {camp['layer0_vs_plain_render']['share_px_other_face']:.6f}",
            "kept_area_share_mag_ours": f"{prep['kept_mag']['area_share_of_display']:.3f} / {prep['kept_ours']['area_share_of_display']:.3f}",
            "azimuth_deg": camp["azimuth_deg"], "elevation_deg": camp["elevation_deg"], "panel_in": f"{pw:.3f} x {ph:.3f}",
            "panels": f"panels/{n}__{{gt,mag,ours}}.png", "mask_npz": chk[0]["npz"], "mesh_obj": prep["mesh_obj"]})
    with open(OUT + "indoor_candidates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    shutil.copyfile(D + "pool_ranking.csv", OUT + "indoor_pool_ranking.csv")
    json.dump({"style": "v3 indoor (f6v3_render.py / f6v2_render.py)", "panel_height_in": ph, "panel_width_in": pws, "sheet_in": size,
               "dpi_embedded": R2.DPI, "supersampling": R2.SS, "k_layers": R2.K_LAYERS, "tile_px": R2.TILE,
               "selection": json.load(open(D + "masks_summary.json")),
               "columns": {n: {"camera": res[n][1], "rows": res[n][2]} for n in names}, "wall_s": time.time() - t0},
              open(OUT + "render_params.json", "w"), indent=1, default=float)
    print("sheet", size, "| wrote", OUT, f"| {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
