"""Indoor panel of the supplementary failure figure (user 2026-11-23): MP3D episode rendered like the outdoor Fig. 3 panels, so that
fig3_compose_v10_failure.py can draw it with the same skin / path code (magician env, PyTorch3D, ONE GPU, read-only).

Mesh = the Fig. 6 v4 indoor display mesh of the case (work_dirs/.../fig6_v4/mesh/indoor_<level>_S<start>.npz: real textured
matterport_mesh restricted to the evaluator's GT domain, faces above min(2 m, 0.8 h) removed, so the floor plan is visible from
above), back-face culling, orthographic camera (f6v2_render.fit_camera), 1 layer, 128 px tiles, supersampling SS.
Per pixel: surface point -> nearest GT point g (the 300k evaluator points); ROI = |x - g| <= tau (Fig. 6 rule, tau = 2 eps) and g in the
evaluator's visible set; first-seen step of g per method from indoor_failure_analysis.py (recomputed C_obs curves == records).
View: contrast search as fig3_render_v6.py (failure mode, horizon 50 = the step where the deficit is largest): azimuth 0..315 step 45
x elevation {60, 75}; score = share of ROI pixels first seen by MAGICIAN by step 50 - same for Seen2Map, among views whose fill (ROI
pixels / crop box of ROI + both paths) is >= 0.6 x the best fill.
Paths: camera centres of the 151 executed poses (svc cam_center), smoothed with f1_render_left.sweep_path (as outdoor), time scaled
to 0..100 (= fraction of the 150-step episode, so the outdoor path colour bar reads start -> end), occlusion test against the plain
render's z-buffer.
Output: work_dirs/cvpr_results/supplementary/renders/fig3/f3v10_indoor_<level>_S<start>.npz (fields of fig3_render.py: ss, rgb_ss,
hit_ss, roi_ss, tf_i, n_methods, smooth_xy_i, smooth_t_i, smooth_vis_i, traj_xy_i, cov_i, meta) + search csv.
Usage: CUDA_VISIBLE_DEVICES=g python indoor_failure_render.py QUCTc6BB5sX_L0 31"""
import csv
import json
import os
import sys

import numpy as np
import torch
from scipy.spatial import cKDTree

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
EXP9 = REPO + "experiments/cvpr_results/fig/experiments/ablation_qualitative/"
sys.path.insert(0, EXP9 + "scripts/fig6_v2")
sys.path.insert(0, EXP9 + "scripts/fig6_v3")
sys.path.insert(0, REPO + "experiments/cvpr_results/fig/fig1/scripts")
import f6v3_render as V3R  # noqa: E402  (imports + patches f6v2_render)
import f1_render_left as FL  # noqa: E402  (sweep_path)

R2 = V3R.R2
R2.WD = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v4/"
REN = REPO + "work_dirs/cvpr_results/supplementary/renders/fig3/"
T_END, HORIZON, SS, DISP_W = 150, 50, 3, 900
AZS, ELS = tuple(range(0, 360, 45)), (60.0, 75.0)


def surface(case, cam, H, W, dev, tree, vis_pts, firsts):
    """1-layer tiled render: texture rgb, hit, roi, first-seen per method, zbuf (render px)."""
    rgb = torch.ones((H, W, 3)); hit = torch.zeros((H, W), dtype=torch.bool); zb = torch.full((H, W), -1.0)
    roi = np.zeros((H, W), bool)
    tf = [np.full((H, W), -1, np.int16) for _ in firsts]
    for x0, y0, tw, th in R2.tiles(W, H, R2.TILE):
        frag = R2.rasterize(case.mesh, R2.tile_camera(cam, W, H, x0, y0, tw, th, dev), th, tw, True, 1)
        p2f = frag.pix_to_face[0, ..., 0]
        h = p2f >= 0
        hit[y0:y0 + th, x0:x0 + tw] = h.cpu()
        zb[y0:y0 + th, x0:x0 + tw] = frag.zbuf[0, ..., 0].cpu()
        rgb[y0:y0 + th, x0:x0 + tw] = R2.colour(case.mesh, frag, h).cpu()
        if not bool(h.any()):
            continue
        b = frag.bary_coords[0, ..., 0, :][h].clamp(min=0)
        b = b / b.sum(-1, keepdim=True).clamp(min=1e-12)
        x = (b[..., None] * case.fv[p2f[h]]).sum(-2).double().cpu().numpy()
        d, g = tree.query(x, k=1, workers=2)
        ok = (d <= case.tau) & vis_pts[g]
        hh = h.cpu().numpy()
        sub = np.zeros(hh.sum(), bool); sub[:] = ok
        blk = np.zeros((th, tw), bool); blk[hh] = ok
        roi[y0:y0 + th, x0:x0 + tw] = blk
        for i, f in enumerate(firsts):
            v = np.full((th, tw), -1, np.int16)
            v[hh] = np.where(ok, f[g], -1)
            tf[i][y0:y0 + th, x0:x0 + tw] = v
    return rgb.numpy(), hit.numpy(), roi, tf, zb.numpy()


def project(cam, P, H, W, dev):
    p = torch.as_tensor(np.asarray(P, np.float32), device=dev)
    s = cam.transform_points_screen(p, image_size=((H, W),))
    v = cam.get_world_to_view_transform().transform_points(p)
    return s[:, :2].double().cpu().numpy(), v[:, 2].double().cpu().numpy()


def path_vis(xy, z, zb):
    H, W = zb.shape
    xi, yi = np.clip(np.round(xy[:, 0]).astype(int), 0, W - 1), np.clip(np.round(xy[:, 1]).astype(int), 0, H - 1)
    s = zb[yi, xi]
    return (s < 0) | (z <= s + 0.5)


def main():
    level, start = sys.argv[1], int(sys.argv[2])
    dev = torch.device("cuda")
    fs = np.load(REN + f"indoor_{level}_S{start}_firstseen.npz")
    case = R2.Case({"domain": "indoor", "scene": level, "start": str(start)}, dev)
    assert np.array_equal(case.G.astype(np.float32), fs["pts"]), "GT points of the Fig. 6 case != coverage points"
    tree = cKDTree(case.G)
    vis_pts, firsts = fs["visible"].astype(bool), [fs["first_ours"], fs["first_mag"]]
    cams = [fs["cams_ours"], fs["cams_mag"]]
    curves = [FL.sweep_path(C, 0.5, 2.0) for C in cams]
    P = case.fv.reshape(-1, 3)
    center = (0.5 * (P.min(0).values + P.max(0).values)).double().cpu().numpy()
    rows = []
    for el in ELS:
        for az in AZS:
            cam, _ = R2.fit_camera(P, center, az, el, 240, 240, dev)
            rgb, hit, roi, tf, zb = surface(case, cam, 240, 240, dev, tree, vis_pts, firsts)
            if not roi.any():
                continue
            sh = [float(((t[roi] >= 0) & (t[roi] <= HORIZON)).mean()) for t in tf]
            pts = [np.stack(np.nonzero(roi)[::-1], 1).astype(np.float64)] + [project(cam, c[0], 240, 240, dev)[0] for c in curves]
            q = np.concatenate(pts)
            box = (q[:, 0].max() - q[:, 0].min() + 1) * (q[:, 1].max() - q[:, 1].min() + 1)
            rows.append({"az": az, "el": el, "fill": round(float(roi.sum() / box), 4), f"seen{HORIZON}_ours": round(sh[0], 4),
                         f"seen{HORIZON}_mag": round(sh[1], 4), "score": round(sh[1] - sh[0], 4)})
    fmax = max(r["fill"] for r in rows)
    best = max([r for r in rows if r["fill"] >= 0.6 * fmax], key=lambda r: (r["score"], r["fill"]))
    os.makedirs(REN + "search", exist_ok=True)
    with open(REN + f"search/indoor_{level}_S{start}_contrast_t{HORIZON}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(sorted(rows, key=lambda r: -r["score"]))
    print("contrast best", json.dumps(best), flush=True)
    # final render: natural aspect of the chosen view, DISP_W display px wide
    cam0, _ = R2.fit_camera(P, center, best["az"], best["el"], 1000, 1000, dev)
    xy0, _ = project(cam0, P[::max(1, len(P) // 20000)].cpu().numpy(), 1000, 1000, dev)
    asp = float(np.ptp(xy0[:, 1]) / max(1e-6, np.ptp(xy0[:, 0])))
    Wd, Hd = DISP_W, int(round(DISP_W * asp))
    W, H = Wd * SS, Hd * SS
    cam, camp = R2.fit_camera(P, center, best["az"], best["el"], W, H, dev)
    rgb, hit, roi, tf, zb = surface(case, cam, H, W, dev, tree, vis_pts, firsts)
    out = {"ss": SS, "rgb_ss": np.round(rgb * 255).astype(np.uint8), "hit_ss": hit, "roi_ss": roi, "n_methods": 2}
    for i, (C, cv) in enumerate(zip(cams, curves)):
        cp, ct = cv[0], np.asarray(cv[1], np.float64)
        sxy, sz = project(cam, cp, H, W, dev)
        txy, _ = project(cam, C, H, W, dev)
        out[f"tf_{i}"] = tf[i]
        out[f"smooth_xy_{i}"] = sxy / SS
        out[f"smooth_t_{i}"] = ct * (100.0 / T_END)
        out[f"smooth_vis_{i}"] = path_vis(sxy, sz, zb)
        out[f"traj_xy_{i}"] = txy / SS
        out[f"cov_{i}"] = fs["cov_ours"] if i == 0 else fs["cov_mag"]
    meta = {"level": level, "start": start, "methods": ["Seen2Map=OURS (EXP7)", "MAGICIAN=MAG-B (EXP7)"], "view": best, "camera": camp,
            "display_px": [Wd, Hd], "t_end": T_END, "path_time_scale": f"smooth_t = step x 100 / {T_END}", "tau": case.tau,
            "roi_rule": "|x - g| <= tau and g visible", "roi_px_share": float(roi.mean()),
            "path_visible_share": [float(out[f"smooth_vis_{i}"].mean()) for i in range(2)]}
    out["meta"] = json.dumps(meta, default=float)
    np.savez_compressed(REN + f"f3v10_indoor_{level}_S{start}.npz", **out)
    print("wrote", REN + f"f3v10_indoor_{level}_S{start}.npz", json.dumps({k: meta[k] for k in ("view", "display_px", "roi_px_share", "path_visible_share")}))


if __name__ == "__main__":
    main()
