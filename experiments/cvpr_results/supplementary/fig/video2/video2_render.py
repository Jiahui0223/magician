"""Video 2 step 2 (magician env, ONE GPU, read-only): fixed overview of one Seen2Map episode + the agent's camera-frustum glyph at every
quarter step, in overview pixels. Output has the fields of fig3_render.py (ss, rgb_ss, hit_ss, roi_ss, zbuf_ss, tf_0, smooth_xy_0,
smooth_t_0 [raw steps], smooth_vis_0, traj_xy_0, cov_0, meta) plus fr_s [S], fr_xy [S, 8, n, 2] (display px), fr_vis, fr_z.

outdoor <scene> <start>: overview = fig3_render.py, unchanged, with the Fig. 3 v5 / video1 '3/4 rule' view search
  (az {30,60,120,150,210,240,300,330} x el {35,45,55}, argmax fill x vis) at the video panel aspect -> renders/fig3/v2vid_<scene>_s<k>.npz;
  agent poses = pose table of the executed keys (Seen2Map record), path = fig3_render.smooth (as drawn), forward = pose-table R[:, 2].
  Check: pose-table centres projected with the rebuilt camera == stored traj_xy_0.
indoor <level>_S<start>: overview = indoor_failure_render.surface (Fig. 6 v4 display mesh: real texture, faces above the ceiling cut
  removed, back-face culling, orthographic, 128 px tiles); ROI / first-seen per pixel from video2_indoor_firstseen.py (Seen2Map only).
  View rule (Seen2Map only): az 0..315 step 45 x el {60, 75}; score = ROI pixels / area of the ROI + path box grown to the panel
  aspect, x visible share of the path. Path = f1_render_left.sweep_path of the svc camera centres; forward = svc R[:, 2].
Frustum glyph = video1_render.frustum_edges (sensor 256 x 456, fov 60 on the short side), length FR_K x scene radius.
Usage: CUDA_VISIBLE_DEVICES=g python video2_render.py outdoor bridge 1 | indoor oLBMNvg9in8_L1_S36"""
import json
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fig3"))
sys.path.insert(0, os.path.join(HERE, "..", "video1"))
import fig3_render as F3R  # noqa: E402
import video1_render as V1R  # noqa: E402  (path_pos, frustum_edges)
from pytorch3d.renderer import FoVPerspectiveCameras  # noqa: E402

RC, FL = F3R.RC, F3R.FL
REPO = F3R.REPO if hasattr(F3R, "REPO") else os.path.abspath(os.path.join(HERE, *[".."] * 5))
WORK = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "video2")
ASPECT = 830 / 1400                                                    # panel h / w of video2_compose.py
DISP_W, SS, SUB, NPT = 1500, 2, 4, 24
FR_K = {"outdoor": 0.075, "indoor": 0.06}


def forward(Fw, s, T):
    s = np.clip(np.atleast_1d(np.asarray(s, np.float64)), 0, T)
    n0 = np.floor(s).astype(int).clip(0, T)
    n1 = np.minimum(n0 + 1, T)
    w = (s - n0)[:, None]
    f = (1 - w) * Fw[n0] + w * Fw[n1]
    return f / np.linalg.norm(f, axis=1, keepdims=True).clip(1e-9)


def frusta(cp, ct, Fw, T, L):
    sg = np.arange(T * SUB + 1) / SUB
    P = V1R.path_pos(cp, np.asarray(ct, np.float64), sg)
    F = forward(Fw, sg, T)
    return sg, np.stack([V1R.frustum_edges(P[i], F[i], L, NPT) for i in range(len(sg))])     # [S, 8, NPT, 3]


def outdoor(scene, k, dev):
    name = f"v2vid_{scene}_s{k}"
    src = os.path.join(F3R.OUT, name + ".npz")
    if not os.path.exists(src):
        H = int(round(DISP_W * ASPECT))
        subprocess.run([sys.executable, os.path.join(HERE, "..", "fig3", "fig3_render.py"), "--scene", scene, "--start", str(k), "--search",
                        "--search_tag", "v2vid", "--view_note", "3/4 rule (Fig. 3 v5 / video1), video2 panel aspect",
                        "--grid_az", *map(str, (30, 60, 120, 150, 210, 240, 300, 330)), "--grid_el", "35", "45", "55",
                        "--size", str(H), str(DISP_W), "--ss", str(SS), "--name", name], check=True)
    z = np.load(src)
    out = {key: z[key] for key in ("ss", "rgb_ss", "hit_ss", "roi_ss", "zbuf_ss", "tf_0", "smooth_xy_0", "smooth_t_0", "smooth_vis_0",
                                    "traj_xy_0", "cov_0")}
    meta = json.loads(str(z["meta"]))
    ss = int(z["ss"])
    H, W = meta["size"][0] * ss, meta["size"][1] * ss
    cam = FoVPerspectiveCameras(R=torch.as_tensor(z["cam_R"], device=dev), T=torch.as_tensor(z["cam_T"], device=dev),
                                fov=float(meta["fov_render_used"]), znear=float(meta["znear"]), zfar=float(meta["zfar"]), device=dev)
    pt = F3R.pose_table(scene)
    lut = {tuple(int(x) for x in r): j for j, r in enumerate(pt["idx"])}
    rec = RC.load_record(F3R.record_dir(scene, "V3-T0-D1"), scene, k)
    js = [lut[tuple(int(x) for x in key)] for key in rec["keys"]]
    C = np.array([pt["C"][j] for j in js], np.float64)
    Fw = np.array([np.asarray(pt["R"][j])[:, 2] for j in js], np.float64)
    txy, _ = F3R.project(cam, C, H, W, dev)
    err = float(np.abs(txy / ss - z["traj_xy_0"]).max())
    assert err < 0.05, f"rebuilt camera does not reproduce traj_xy_0 ({err} px)"
    cp, ct = F3R.smooth(C)[:2]
    L = FR_K["outdoor"] * float(meta["rad"])
    sg, E = frusta(cp, ct, Fw, 100, L)
    xy, zz = F3R.project(cam, E.reshape(-1, 3), H, W, dev)
    vis = F3R.visible(xy, zz, z["zbuf_ss"])
    meta_v = {"domain": "outdoor", "scene": scene, "start": k, "T": 100, "source_render": os.path.relpath(src, REPO), "view": meta["view"],
              "record": rec["record"], "camera_check_px": err, "frustum_len": L, "fr_k": FR_K["outdoor"], "auc100": rec["auc100"], "final": rec["final"]}
    return out, sg, xy, zz, vis, E.shape, meta_v, f"v2out_{scene}_s{k}"


def indoor(case, dev):
    from scipy.spatial import cKDTree
    import indoor_failure_render as IFR
    R2 = IFR.R2
    level, start = case.rsplit("_S", 1)
    fs = np.load(os.path.join(WORK, f"indoor_{case}_firstseen.npz"))
    c = R2.Case({"domain": "indoor", "scene": level, "start": start}, dev)
    assert np.array_equal(c.G.astype(np.float32), fs["pts"]), "GT points of the display case != coverage points"
    tree = cKDTree(c.G)
    vis_pts, firsts, C = fs["visible"].astype(bool), [fs["first"]], fs["cams"]
    T = len(C) - 1
    cp, ct = FL.sweep_path(C, 0.5, 2.0)[:2]
    ct = np.asarray(ct, np.float64)
    P = c.fv.reshape(-1, 3)
    center = (0.5 * (P.min(0).values + P.max(0).values)).double().cpu().numpy()
    rows = []
    for el in (60.0, 75.0):
        for az in range(0, 360, 45):
            cam, _ = R2.fit_camera(P, center, az, el, 240, 240, dev)
            _, _, roi, _, zb = IFR.surface(c, cam, 240, 240, dev, tree, vis_pts, firsts)
            if not roi.any():
                continue
            pxy, pz = IFR.project(cam, cp, 240, 240, dev)
            q = np.concatenate([np.stack(np.nonzero(roi)[::-1], 1).astype(np.float64), pxy])
            w, h = np.ptp(q[:, 0]) + 1, np.ptp(q[:, 1]) + 1
            w, h = max(w, h / ASPECT), max(h, w * ASPECT)
            fill, pv = float(roi.sum() / (w * h)), float(IFR.path_vis(pxy, pz, zb).mean())
            rows.append({"az": az, "el": el, "fill": round(fill, 4), "path_vis": round(pv, 4), "score": round(fill * pv, 4)})
    best = max(rows, key=lambda r: r["score"])
    print("indoor view", json.dumps(best), flush=True)
    W, H = DISP_W * SS, int(round(DISP_W * ASPECT)) * SS
    cam, camp = R2.fit_camera(P, center, best["az"], best["el"], W, H, dev)
    rgb, hit, roi, tf, zb = IFR.surface(c, cam, H, W, dev, tree, vis_pts, firsts)
    sxy, sz = IFR.project(cam, cp, H, W, dev)
    txy, _ = IFR.project(cam, C, H, W, dev)
    out = {"ss": SS, "rgb_ss": np.round(rgb * 255).astype(np.uint8), "hit_ss": hit, "roi_ss": roi, "zbuf_ss": zb.astype(np.float32),
           "tf_0": tf[0], "smooth_xy_0": sxy / SS, "smooth_t_0": ct, "smooth_vis_0": IFR.path_vis(sxy, sz, zb), "traj_xy_0": txy / SS,
           "cov_0": fs["cov"]}
    rad = 0.5 * float((P.max(0).values - P.min(0).values).norm())
    L = FR_K["indoor"] * rad
    Fw = fs["rots"][:, :, 2]
    sg, E = frusta(cp, ct, Fw, T, L)
    xy, zz = IFR.project(cam, E.reshape(-1, 3), H, W, dev)
    vis = IFR.path_vis(xy, zz, zb)
    meta_v = {"domain": "indoor", "case": case, "level": level, "start": int(start), "T": T, "view": best, "search": rows, "camera": camp,
              "frustum_len": L, "fr_k": FR_K["indoor"], "final": float(fs["cov"][-1]), "roi_px_share": float(roi.mean())}
    return out, sg, xy, zz, vis, E.shape, meta_v, f"v2in_{case}"


def main():
    dev = torch.device("cuda")
    os.makedirs(WORK, exist_ok=True)
    if sys.argv[1] == "outdoor":
        out, sg, xy, zz, vis, shp, meta, name = outdoor(sys.argv[2], int(sys.argv[3]), dev)
    else:
        out, sg, xy, zz, vis, shp, meta, name = indoor(sys.argv[2], dev)
    ss = int(out["ss"])
    out.update({"fr_s": sg, "fr_xy": (xy / ss).reshape(shp[:3] + (2,)).astype(np.float32), "fr_z": zz.reshape(shp[:3]).astype(np.float32),
                "fr_vis": vis.reshape(shp[:3]), "meta": json.dumps(meta, default=float)})
    np.savez_compressed(os.path.join(WORK, name + ".npz"), **out)
    print("wrote", name, json.dumps({k: meta[k] for k in meta if k not in ("search", "camera")}, default=float), flush=True)


if __name__ == "__main__":
    main()
