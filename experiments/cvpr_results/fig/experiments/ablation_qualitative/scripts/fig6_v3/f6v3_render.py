"""EXP9 Fig. 6 v3 -- textured renders, main figure + column-1 candidate sheet (magician env, PyTorch3D; ONE GPU: gpu115 GPU 1).
Usage:  CUDA_VISIBLE_DEVICES=1 $PY -I -B f6v3_render.py

Rendering = the v2 pipeline (scripts/fig6_v2/f6v2_render.py, imported; see its docstring): real textured mesh restricted to the
evaluator's GT domain D, unmodified; rows 2-3 show per pixel the nearest surface point x of D (over K = 48 depth layers) whose
nearest GT point is observed by the method (|x - g(x)| <= 2 eps); raw texture colours; one orthographic camera per column;
128 x 128 render-pixel tiles; 3x supersampling; 400 dpi.  Changes for v3 (user 2026-11-11 22:40, 01_GAP_ANALYSIS "Fig. 6 v3"):
  1. Outdoor azimuth rule: among {0, 45, ..., 315} deg (elevation 35 deg, orthographic, as before) the azimuth with the most
     probe pixels whose visible (GT layer 0) surface point is observed by EXACTLY ONE of the two methods (symmetric difference;
     the difference is easiest to see whichever direction it goes); probe = the tiled K-layer renderer at the candidate's natural
     aspect with the same pixel budget; ties -> smallest azimuth.  Also recorded per azimuth: the symmetric difference of the two
     rendered silhouettes, MAGICIAN-only and Ours-only counts.  Same camera for the three rows of a column.
     Indoor columns: unchanged v2 rule (union of both methods) and v2 settings.
  2. 'Cov@20 = 0.xx' under every panel of rows 2-3 (outdoor: official Table 1 coverage_official[20] of the canonical record;
     indoor: C_obs Cov@20 of the EXP7 record), from the validated mask manifest.  No other numbers, no legend.
  3. Barycentric coordinates of the selected layer are renormalised to sum 1 before texture sampling (PyTorch3D divides by
     area + 1e-8 in NDC, which shrinks them for faces that are small in NDC; tiles already make this negligible).
  4. Column-1 candidates: pisa s0 (new view), bridge s0, neuschwanstein s0 -> candidates/ (panels + comparison sheet).
Outputs: raw/fig6_v3_draft/fig6_step20_surface_coverage.{pdf,png} (main, column 1 = pisa), panels/, checks/,
candidates/{fig6_v3_candidates_sheet.{pdf,png}, panels/}, case_manifest.csv, render_params.json
"""
import csv
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
EXP9 = REPO + "experiments/cvpr_results/fig/experiments/ablation_qualitative/"
sys.path.insert(0, EXP9 + "scripts/fig6_v2")
import f6v2_render as R2  # noqa: E402

plt = R2.plt
V3 = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v3/"
OUT = EXP9 + "raw/fig6_v3_draft/"
R2.WD, R2.OUT = V3, OUT                                                           # v2 functions read / write the v3 directories
R2.NAMES.update({"bridge": "Manhattan Bridge", "neuschwanstein": "Neuschwanstein Castle"})
MAIN = ["outdoor_pisa_s0", "outdoor_colosseum_s0", "outdoor_redeemer_s0", "indoor_oLBMNvg9in8_L2_S50", "indoor_TbHJrupSAjP_L2_S2"]
CANDS = ["outdoor_pisa_s0", "outdoor_bridge_s0", "outdoor_neuschwanstein_s0"]
TXT_H, TXT_FS = 0.115, 6.5                                                        # Cov@20 text band under rows 2-3 (in, pt)
AZ_RULE = "l0_exactly_one"
_select_v2 = R2.select_layer


def select_layer_renorm(frag, keep):
    """v2 select_layer + barycentric renormalisation of the selected layer (texture sampling only)."""
    f1, hit, first = _select_v2(frag, keep)
    b = f1.bary_coords.clamp(min=0)
    b = b / b.sum(-1, keepdim=True).clamp(min=1e-12)
    return R2.Fragments(pix_to_face=f1.pix_to_face, zbuf=f1.zbuf, bary_coords=b, dists=f1.dists), hit, first


R2.select_layer = select_layer_renorm


def probe_counts(case, cam, W, H):
    """Tiled K-layer probe: per-pixel layer-0 observation and rendered silhouettes of both methods."""
    c = {"gt_px": 0, "l0_exactly_one": 0, "l0_mag_only": 0, "l0_ours_only": 0, "silhouette_exactly_one": 0}
    for x0, y0, tw, th in R2.tiles(W, H, R2.TILE):
        frag = R2.rasterize(case.mesh, R2.tile_camera(cam, W, H, x0, y0, tw, th, case.dev), th, tw, R2.CULL[case.domain], R2.K_LAYERS)
        keep, valid, _ = R2.layer_keep(case, frag)
        m0, o0 = keep["mag"][..., 0], keep["ours"][..., 0]
        hm, ho = keep["mag"].any(-1), keep["ours"].any(-1)
        c["gt_px"] += int(valid[..., 0].sum())
        c["l0_exactly_one"] += int((m0 ^ o0).sum())
        c["l0_mag_only"] += int((m0 & ~o0).sum())
        c["l0_ours_only"] += int((o0 & ~m0).sum())
        c["silhouette_exactly_one"] += int((hm ^ ho).sum())
    return c


def plan_outdoor(r, dev):
    case = R2.Case(r, dev)
    P = case.fv.reshape(-1, 3)
    center = (0.5 * (P.min(0).values + P.max(0).values)).double().cpu().numpy()
    el = R2.ELEV_OUT
    scores = {}
    for az in R2.AZ_CANDS:
        asp, _ = R2.natural_aspect(P, center, az, el, dev)
        wp = int(round(np.sqrt(R2.PROBE_AREA / asp)))
        hp = int(round(wp * asp))
        cam, _ = R2.fit_camera(P, center, az, el, wp, hp, dev)
        scores[az] = {**probe_counts(case, cam, wp, hp), "probe_px": [wp, hp]}
    best = max(R2.AZ_CANDS, key=lambda a: (scores[a][AZ_RULE], -a))
    asp, asp_raw = R2.natural_aspect(P, center, best, el, dev)
    del case
    torch.cuda.empty_cache()
    return {"center": center, "az": best, "el": el, "scores": scores, "aspect": asp, "aspect_unclamped": asp_raw,
            "azimuth_rule": "v3: argmax #probe pixels whose visible surface point is observed by exactly one method; ties -> smallest"}


def layout_widths(names, views, ph):
    return {n: ph / views[n]["aspect"] for n in names}


def draw(names, rows_by_case, imgs, views, pws, ph, covs, path_base):
    """Figure: columns `names`, common panel height ph, Cov@20 text under rows 2-3."""
    L_IN, R_IN, T_IN, B_IN, WGAP, HGAP, GG = R2.L_IN, R2.R_IN, R2.T_IN, R2.B_IN, R2.WGAP, R2.HGAP, R2.GROUP_GAP
    doms = [rows_by_case[n]["domain"] for n in names]
    gaps = [WGAP + (GG if doms[i] == "indoor" and doms[i - 1] == "outdoor" else 0.0) for i in range(1, len(names))]
    fig_w = L_IN + sum(pws[n] for n in names) + sum(gaps) + R_IN
    fig_h = T_IN + 3 * ph + 2 * TXT_H + 2 * HGAP + B_IN
    fig = plt.figure(figsize=(fig_w, fig_h))
    x0 = L_IN
    for c, n in enumerate(names):
        if c > 0:
            x0 += gaps[c - 1]
        pw = pws[n]
        y_top = fig_h - T_IN
        for j, (row, rlab) in enumerate(R2.ROWS):
            y0 = y_top - ph
            ax = fig.add_axes([x0 / fig_w, y0 / fig_h, pw / fig_w, ph / fig_h])
            ax.imshow(imgs[n][row], interpolation="none", aspect="auto")
            ax.set_axis_off()
            if j == 0:
                ax.set_title(R2.title_of(rows_by_case[n]), fontsize=R2.FS, pad=2.0)
            if c == 0:
                fig.text((L_IN - 0.055) / fig_w, (y0 + 0.5 * ph) / fig_h, rlab, rotation=90, ha="center", va="center", fontsize=R2.FS)
            y_top = y0
            if row != "gt":
                fig.text((x0 + 0.5 * pw) / fig_w, (y0 - 0.5 * TXT_H) / fig_h, f"Cov@20 = {covs[n][row]:.2f}", ha="center", va="center",
                         fontsize=TXT_FS)
                y_top -= TXT_H
            y_top -= HGAP
        x0 += pw
    for ext in ("pdf", "png"):
        fig.savefig(path_base + "." + ext, dpi=R2.DPI, metadata=R2.META[ext])
    plt.close(fig)
    return [fig_w, fig_h]


def main():
    t0 = time.time()
    os.makedirs(OUT + "panels", exist_ok=True)
    os.makedirs(OUT + "candidates/panels", exist_ok=True)
    dev = torch.device("cuda")
    cases = {R2.case_name(r): r for r in csv.DictReader(open(V3 + "v3_cases.csv"))}
    mm = {(x["case"], x["method"]): x for x in csv.DictReader(open(V3 + "f6v3_masks_manifest.csv"))}
    covs = {n: {"mag": float(mm[(n, "MAGICIAN (MAG-B)")]["official_cov20"]), "ours": float(mm[(n, "Ours (V3-T0 + D1)")]["official_cov20"])}
            for n in cases}
    names = list(dict.fromkeys(MAIN + CANDS))
    views = {}
    for n in names:                                                                # pass 1: views
        r = cases[n]
        if r["domain"] == "outdoor":
            views[n] = plan_outdoor(r, dev)
        else:
            views[n] = R2.plan_column(r, dev)                                      # indoor: unchanged v2 rule
            views[n]["azimuth_rule"] = "v2 (unchanged): argmax #GT-render pixels observed by MAGICIAN or Ours"
        sc = views[n]["scores"][views[n]["az"]]
        print(f"plan {n:28s} az {views[n]['az']:3d} aspect {views[n]['aspect']:.3f} | score at chosen az {sc}", flush=True)
    avail = R2.FIG_W - R2.L_IN - R2.R_IN - 4 * R2.WGAP - R2.GROUP_GAP
    ph = avail / sum(1.0 / views[n]["aspect"] for n in MAIN)                       # main: common height, widths fill 7.0 in
    pws = layout_widths(names, views, ph)
    h_px = int(round(ph * R2.DPI))
    imgs, res = {}, {}
    for n in names:                                                                # pass 2: renders (one camera per column)
        torch.cuda.reset_peak_memory_stats()
        prep, im, camp, stats = R2.render_column(cases[n], dev, int(round(pws[n] * R2.DPI)), h_px, views[n])
        camp["azimuth_rule"] = views[n]["azimuth_rule"]
        imgs[n], res[n] = im, (prep, camp, stats)
        for row, img in im.items():
            R2.save_panel(img, OUT + f"panels/{n}__{row}.png")
            if n in CANDS:
                shutil.copyfile(OUT + f"panels/{n}__{row}.png", OUT + f"candidates/panels/{n}__{row}.png")
        print(f"render {n:28s} az {camp['azimuth_deg']:.0f} | px share of GT: MAG {stats['mag']['pixel_share_of_gt_pixels']:.3f} Ours "
              f"{stats['ours']['pixel_share_of_gt_pixels']:.3f} | tiles {camp['tiling_check']['share_px_other_face_tile_vs_half_tile']:.5f} | "
              f"K-sat {camp['share_gt_pixels_all_k_layers_filled']:.4f} | GPU {camp['gpu_peak_gb']:.2f} GB | {camp['wall_s']:.0f}s", flush=True)
    del dev
    torch.cuda.empty_cache()
    size_main = draw(MAIN, cases, imgs, views, pws, ph, covs, OUT + "fig6_step20_surface_coverage")
    size_cand = draw(CANDS, cases, imgs, views, pws, ph, covs, OUT + "candidates/fig6_v3_candidates_sheet")
    # manifest + params
    man = []
    for n in names:
        r, (prep, camp, stats) = cases[n], res[n]
        role = ("main column %d" % (MAIN.index(n) + 1) if n in MAIN else "") + (" + " if n in MAIN and n in CANDS else "") + \
               ("column-1 candidate" if n in CANDS else "")
        cam_s = json.dumps({k: camp[k] for k in ("azimuth_deg", "elevation_deg", "look_at", "world_units_per_output_px", "ortho_min_x",
                                                  "ortho_max_x", "ortho_min_y", "ortho_max_y", "panel_px", "render_px", "cull_backfaces",
                                                  "projection", "k_layers")})
        for row, rlab in R2.ROWS:
            mr = None if row == "gt" else mm[(n, {"mag": "MAGICIAN (MAG-B)", "ours": "Ours (V3-T0 + D1)"}[row])]
            kept = prep.get(f"kept_{row}", {})
            man.append({
                "case": n, "role": role.strip(), "scene": r["scene"], "start": r["start"], "domain": r["domain"], "split": r["split"], "row": rlab,
                "method": {"gt": "GT (all drawn faces of D)", "mag": "MAGICIAN (MAG-B)", "ours": "Ours (V3-T0 + D1)"}[row],
                "cov20_label": "-" if mr is None else f"Cov@20 = {float(mr['official_cov20']):.2f}",
                "cov20_label_source": "-" if mr is None else f"{mr['official_metric']} = {mr['official_cov20']} ({mr['record']})",
                "mask_source": "-" if mr is None else mr["npz"],
                "mask_equality_check": "-" if mr is None else (
                    f"{mr['check_metric']}: recomputed {mr['recomputed_cov20']} == stored {mr['stored_check_cov20']}; curve C[0..20] max|d| "
                    f"{mr['curve_0_20_max_abs_diff']}, bitwise={mr['curve_0_20_bitwise_equal']}; == v2 npz: {mr['v1_npz_bitwise_identical']}"),
                "transfer_rule": "-" if mr is None else prep["transfer_rule"] + f"; tau = {prep['tau']:.4g} runtime units (2 x eps)",
                "kept_area_share_of_drawn_D": "1" if row == "gt" else f"{kept['area_share_of_display']:.4f}",
                "kept_face_share_centroid_rule": "1" if row == "gt" else f"{kept['face_share_of_display_centroid_rule']:.4f}",
                "pixel_share_of_gt_pixels": f"{stats[row]['pixel_share_of_gt_pixels']:.4f}",
                "azimuth_rule": camp["azimuth_rule"], "camera": cam_s, "mesh_obj": prep["mesh_obj"], "mesh_sha256": prep["mesh_sha256"],
                "texture": prep.get("texture", "matterport_mesh material images -> per-face atlas"),
                "panel_png": R2.rel(OUT + f"panels/{n}__{row}.png")})
    with open(OUT + "case_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0].keys()))
        w.writeheader()
        w.writerows(man)
    params = {"version": "v3", "pipeline": "f6v2_render.py functions (tiles 128, K 48, SS 3, 400 dpi, raw texture colour) + v3 changes "
                                           "(see f6v3_render.py docstring)", "dpi_embedded": R2.DPI, "supersampling": R2.SS,
              "k_layers": R2.K_LAYERS, "tile_px": R2.TILE, "panel_height_in": ph, "panel_width_in": pws, "figure_in_main": size_main,
              "figure_in_candidate_sheet": size_cand, "cov_text": {"band_in": TXT_H, "font_pt": TXT_FS,
                                                                   "source": "outdoor coverage_official[20]; indoor C_obs Cov@20"},
              "main_columns": MAIN, "candidate_columns": CANDS, "outdoor_azimuth_rule": views[MAIN[0]]["azimuth_rule"],
              "outdoor_azimuth_score": AZ_RULE, "indoor_azimuth_rule": views[MAIN[3]]["azimuth_rule"],
              "barycentric_renormalisation": True, "columns": {n: {"camera": res[n][1], "rows": res[n][2]} for n in names},
              "wall_s": time.time() - t0}
    json.dump(params, open(OUT + "render_params.json", "w"), indent=1, default=float)
    print("main figure", size_main, "candidate sheet", size_cand, "| wrote", OUT, f"| {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
