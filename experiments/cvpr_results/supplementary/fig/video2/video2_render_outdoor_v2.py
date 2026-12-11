"""Video 2 v2, outdoor renderer (user 2026-12-05: 'the outdoor viewpoints must be chosen well'). magician env, ONE GPU, read-only.
Seen2Map only: unlike v1 (fig3_render.py, framed on BOTH methods' paths), the look-at target and the field of view use only the Seen2Map
path + the evaluation box, fitted to the video panel aspect (video2_render.ASPECT).

views <scene> <start>: contact sheet of candidate views for picking by eye: az 0..330 step 30 x el {15, 25, 35, 50}; every thumbnail
  is the FINAL Seen2Map map (first-seen colours, Fig. 1 skin4) + the Seen2Map path, cut to the panel aspect; title = az / el / fill
  (ROI share of the panel) / visible share of the path / share of ROI pixels first seen after step 20 (how much of the later
  exploration the view shows). -> work_dirs/.../video2/views/<scene>_s<k>_{a,b}.jpg + .csv
final <scene> <start> <az> <el> [margin]: render at the chosen view -> work_dirs/.../video2/v2out2_<scene>_s<k>.npz (fields of
  video2_render.py: rgb_ss, hit_ss, roi_ss, zbuf_ss, tf_0, smooth_*, traj_xy_0, cov_0, fr_*, meta).
Camera = fig3_render.camera (f1 azimuth convention, union focus = Seen2Map centres + inner half of the box, margin, fov 35) then the
fov is refitted to the ROI + path with 4 % padding exactly as fig3_render.main; first seen = fig3_render rule (SK.seen against the stored
depth of every executed view, t = 100 rendered)."""
import csv
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import video2_render as V2R  # noqa: E402  (F3R, V1R, frusta, ASPECT, DISP_W, SS, WORK, FR_K)

F3R, RC, FL, SK = V2R.F3R, V2R.RC, V2R.FL, V2R.F3R.SK
FoV = V2R.FoVPerspectiveCameras
PAL4 = np.array([(0x3B, 0x6F, 0xE0), (0x22, 0xB5, 0x73), (0xF5, 0xB7, 0x00), (0xE4, 0x57, 0x2E)], np.float32) / 255
EDGES = np.array([0, 21, 51, 71, 101])
AZS, ELS = tuple(range(0, 360, 30)), (15.0, 25.0, 35.0, 50.0)


def skin4(rgb, tf, roi, alpha=0.78):
    """= f1_compose_v34.skin4 on the ROI (white elsewhere), rgb float [0, 1]."""
    lum = (rgb @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    b = np.clip(np.searchsorted(EDGES, tf, side="right") - 1, 0, 3)
    col = np.clip((1 - alpha) * rgb + alpha * PAL4[b] * (0.50 + 0.70 * lum), 0, 1)
    ghost = 0.80 + 0.15 * lum * np.ones(3, np.float32)
    return np.where(roi[..., None], np.where((tf >= 0)[..., None], col, ghost), 1.0)


class Ep:
    def __init__(self, scene, k, dev):
        self.scene, self.k, self.dev = scene, k, dev
        params, sj, mesh = FL.load_scene(scene, dev)
        FL.pad_texture(mesh, 0.75)
        self.sj, self.amb, self.contrast, self.zfar0 = sj, params.ambient_light_intensity, float(sj["camera"]["contrast_factor"]), params.zfar
        self.lo, self.hi = (torch.as_tensor(10.0 * np.asarray(sj["scene"][b]), dtype=torch.float32, device=dev) for b in ("x_min", "x_max"))
        self.mesh_roi, _ = F3R.roi_mesh(mesh, self.lo, self.hi)
        pt = F3R.pose_table(scene)
        lut = {tuple(int(x) for x in r): j for j, r in enumerate(pt["idx"])}
        self.rec = RC.load_record(F3R.record_dir(scene, "V3-T0-D1"), scene, k)
        js = [lut[tuple(int(x) for x in key)] for key in self.rec["keys"]]
        self.C = np.array([pt["C"][j] for j in js], np.float64)
        self.Fw = np.array([np.asarray(pt["R"][j])[:, 2] for j in js], np.float64)
        self.cp, self.ct = F3R.smooth(self.C)[:2]
        self.obs, _, self.guard = RC.observations(self.rec, scene, k, mesh, pt, lut, dev)

    def camera(self, az, el, H, W, margin=0.8):
        eye, tgt, dist, rad, R, T = F3R.camera(self.sj, [self.C], az, el, margin, "union", (0.0, 0.0, 0.0), 35.0, self.dev)
        zfar = 4 * dist + 2 * self.zfar0
        FW = 80.0
        hs, ws = (240, max(1, round(240 * W / H))) if H <= W else (max(1, round(240 * H / W)), 240)
        camw = FoV(R=R, T=T, fov=FW, znear=0.5, zfar=zfar, device=self.dev)
        _, hw, ww, _, _ = RC.render_view(self.mesh_roi, self.amb, self.contrast, camw, hs, ws, self.dev, False)
        rw = (hw & ((ww >= self.lo) & (ww <= self.hi)).all(-1)).cpu().numpy()
        yy, xx = np.nonzero(rw)
        xy, zz = F3R.project(camw, self.cp, hs, ws, self.dev)
        pts = np.concatenate([np.stack([xx + 0.5, yy + 0.5], 1), xy[zz > 0]])
        m = min(hs, ws) / 2.0
        tx = np.abs(pts[:, 0] - ws / 2.0).max() / m * np.tan(np.deg2rad(FW / 2))
        ty = np.abs(pts[:, 1] - hs / 2.0).max() / m * np.tan(np.deg2rad(FW / 2))
        mn = min(H, W)
        fov = float(np.rad2deg(2 * np.arctan(1.04 * max(tx * mn / W, ty * mn / H))))
        cam = FoV(R=R, T=T, fov=fov, znear=0.5, zfar=zfar, device=self.dev)
        return cam, {"az": az, "el": el, "margin": margin, "eye": eye.tolist(), "tgt": tgt.tolist(), "dist": dist, "rad": rad, "fov": fov,
                     "znear": 0.5, "zfar": zfar, "path_min_depth": float(zz.min()), "R": R.cpu().numpy(), "T": T.cpu().numpy()}

    def render(self, cam, H, W):
        rgb, hit, world, zb, _ = RC.render_view(self.mesh_roi, self.amb, self.contrast, cam, H, W, self.dev, False)
        roi = hit & ((world >= self.lo) & (world <= self.hi)).all(-1)
        p = world[roi]
        t1 = torch.full((p.shape[0],), -1, dtype=torch.long, device=self.dev)
        for t, (zbo, mk, Rt, Tt) in enumerate(self.obs):
            sn = SK.seen(p, zbo, mk, Rt, Tt, self.dev)
            t1 = torch.where((t1 < 0) & sn, torch.full_like(t1, t), t1)
        full = torch.full(roi.shape, -2, dtype=torch.long, device=self.dev)
        full[roi] = t1
        return rgb.cpu().numpy(), hit.cpu().numpy(), roi.cpu().numpy(), full.cpu().numpy().astype(np.int16), zb.cpu().numpy()


def views(scene, k, dev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = Ep(scene, k, dev)
    W = 420
    H = int(round(W * V2R.ASPECT))
    rows, th = [], {}
    for el in ELS:
        for az in AZS:
            cam, cm = ep.camera(float(az), el, H, W)
            rgb, hit, roi, tf, zb = ep.render(cam, H, W)
            xy, zz = F3R.project(cam, ep.cp, H, W, dev)
            vis = F3R.visible(xy, zz, zb)
            r = {"az": az, "el": el, "fill": round(float(roi.mean()), 4), "path_vis": round(float(vis.mean()), 3),
                 "late_share": round(float((tf[roi] > 20).mean()) if roi.any() else 0.0, 3),
                 "path_near": bool(cm["path_min_depth"] < 0.15 * cm["dist"])}
            rows.append(r)
            th[(az, el)] = (skin4(rgb, tf, roi), xy, vis)
            print("view", json.dumps(r), flush=True)
    od = os.path.join(V2R.WORK, "views")
    os.makedirs(od, exist_ok=True)
    base = os.path.join(od, f"{scene}_s{k}")
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for part, azs in (("a", AZS[:6]), ("b", AZS[6:])):
        fig, axs = plt.subplots(len(ELS), len(azs), figsize=(len(azs) * 3.2, len(ELS) * 3.2 * V2R.ASPECT + 0.6))
        for i, el in enumerate(ELS):
            for j, az in enumerate(azs):
                img, xy, vis = th[(az, el)]
                r = next(q for q in rows if q["az"] == az and q["el"] == el)
                ax = axs[i, j]
                ax.imshow(img, extent=(0, W, H, 0))
                ax.plot(np.where(vis, xy[:, 0], np.nan), np.where(vis, xy[:, 1], np.nan), color="#D55E00", lw=0.9)
                ax.set_xlim(0, W); ax.set_ylim(H, 0)
                ax.set_title(f"az {az} el {el:.0f} | fill {r['fill']:.2f} vis {r['path_vis']:.2f} late {r['late_share']:.2f}"
                             + (" NEAR" if r["path_near"] else ""), fontsize=7)
                ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"{scene} s{k}: candidate views (final Seen2Map map, first-seen colours; orange = path)", fontsize=10)
        fig.tight_layout()
        fig.savefig(f"{base}_{part}.jpg", dpi=90)
        plt.close(fig)
    print("wrote", base, flush=True)


def preview(scene, k, cands, dev):
    """larger look at a few candidate views (az:el), final map + path, 2 per row -> views/<scene>_s<k>_preview.jpg"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = Ep(scene, k, dev)
    W = 900
    H = int(round(W * V2R.ASPECT))
    n = len(cands)
    fig, axs = plt.subplots(-(-n // 2), 2, figsize=(2 * 7.0, -(-n // 2) * 7.0 * V2R.ASPECT + 0.4), squeeze=False)
    for ax, c in zip(axs.ravel(), cands):
        az, el = map(float, c.split(":"))
        cam, cm = ep.camera(az, el, H, W)
        rgb, hit, roi, tf, zb = ep.render(cam, H, W)
        xy, zz = F3R.project(cam, ep.cp, H, W, dev)
        vis = F3R.visible(xy, zz, zb)
        ax.imshow(skin4(rgb, tf, roi), extent=(0, W, H, 0))
        ax.plot(np.where(vis, xy[:, 0], np.nan), np.where(vis, xy[:, 1], np.nan), color="#D55E00", lw=1.0)
        ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{scene} s{k}  az {az:.0f} el {el:.0f}  fill {roi.mean():.2f}", fontsize=10)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(V2R.WORK, "views", f"{scene}_s{k}_preview.jpg"), dpi=80)
    plt.close(fig)
    print("wrote preview", scene, k, flush=True)


def final(scene, k, az, el, margin, dev):
    ep = Ep(scene, k, dev)
    W, H = V2R.DISP_W * V2R.SS, int(round(V2R.DISP_W * V2R.ASPECT)) * V2R.SS
    cam, cm = ep.camera(az, el, H, W, margin)
    rgb, hit, roi, tf, zb = ep.render(cam, H, W)
    ss = V2R.SS
    sxy, sz = F3R.project(cam, ep.cp, H, W, dev)
    txy, _ = F3R.project(cam, ep.C, H, W, dev)
    L = V2R.FR_K["outdoor"] * float(cm["rad"])
    sg, E = V2R.frusta(ep.cp, ep.ct, ep.Fw, 100, L)
    xy, zz = F3R.project(cam, E.reshape(-1, 3), H, W, dev)
    vis = F3R.visible(xy, zz, zb)
    shp = E.shape
    final_share = float(((tf[roi] >= 0)).mean())
    meta = {"domain": "outdoor", "scene": scene, "start": k, "T": 100, "renderer": "video2_render_outdoor_v2.py (Seen2Map-only framing)",
            "view": {k_: cm[k_] for k_ in ("az", "el", "margin", "eye", "tgt", "dist", "rad", "fov", "znear", "zfar", "path_min_depth")},
            "record": ep.rec["record"], "auc100": ep.rec["auc100"], "final": ep.rec["final"], "guard": ep.guard, "frustum_len": L,
            "fr_k": V2R.FR_K["outdoor"], "roi_px_share": float(roi.mean()), "view_seen_share_final": final_share,
            "path_visible_share": float(F3R.visible(sxy, sz, zb).mean())}
    out = {"ss": ss, "rgb_ss": np.round(rgb * 255).astype(np.uint8), "hit_ss": hit, "roi_ss": roi, "zbuf_ss": zb.astype(np.float32), "tf_0": tf,
           "smooth_xy_0": sxy / ss, "smooth_t_0": np.asarray(ep.ct, np.float64), "smooth_vis_0": F3R.visible(sxy, sz, zb), "traj_xy_0": txy / ss,
           "cov_0": ep.rec["cov"], "fr_s": sg, "fr_xy": (xy / ss).reshape(shp[:3] + (2,)).astype(np.float32),
           "fr_z": zz.reshape(shp[:3]).astype(np.float32), "fr_vis": vis.reshape(shp[:3]), "meta": json.dumps(meta, default=float)}
    name = f"v2out2_{scene}_s{k}"
    np.savez_compressed(os.path.join(V2R.WORK, name + ".npz"), **out)
    print("wrote", name, json.dumps(meta, default=float), flush=True)


def main():
    dev = torch.device("cuda")
    mode, scene, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
    if mode == "views":
        views(scene, k, dev)
    elif mode == "preview":
        preview(scene, k, sys.argv[4:], dev)
    else:
        final(scene, k, float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]) if len(sys.argv) > 6 else 0.8, dev)


if __name__ == "__main__":
    main()
