"""Fig. 2, Stage 1 assets (magician env, light GPU rasterisation only, no model inference, read-only).

Real active-mapping state of a Table 1 episode of V3-T0-D1 at step t, drawn on a textured render of the real scene:
  map layer     : surface already observed by the executed views 0..t in full colour, not-yet-observed surface as a pale ghost.
                  'Observed' = exact visibility test against the STORED depth maps of the episode (svc records: zbuf/mask/R/T),
                  i.e. the depth the simulator really gave the planner; nothing is re-simulated.
  overlay layer : executed trajectory, current camera, and the legal candidate cameras the planner scored at step t (svc legal_R/T).
Outputs: assets/stage1/<scene>_s<k>_t<t>_{map,overlay,composite}.png (+ overlay .pdf, vector)."""
import argparse, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s1_scene_thumbs as S1  # noqa: E402
np, torch, REPO = S1.np, S1.torch, S1.REPO
from pytorch3d.renderer import FoVPerspectiveCameras, look_at_view_transform  # noqa: E402
from PIL import Image  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

RUN = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "g3", "closed_loop", "outdoor", "V3-T0-D1", "V2M")
C_TRAJ, C_CUR, C_CAND = "#1f4e9c", "#1f4e9c", "#f08a24"


def svc(scene, k, t):
    return np.load(os.path.join(RUN, "svc", f"V2M_{scene}_s{k}_r0", f"svc_{scene}_s{k}_t{t}.npz"))


def seen_mask(world, hit, recs, zfar, dev, rel=0.02, abs_tol=0.4):
    """pixel's surface point is seen if some executed view has it in its image at the stored depth (shadow-map test)."""
    pts = torch.as_tensor(world[hit], device=dev)
    seen = torch.zeros(len(pts), dtype=torch.bool, device=dev)
    for z in recs:
        H, W = z["zbuf"].shape
        cam = FoVPerspectiveCameras(R=torch.as_tensor(z["R"][None], dtype=torch.float32, device=dev),
                                    T=torch.as_tensor(z["T"][None], dtype=torch.float32, device=dev), zfar=zfar, device=dev)
        zv = cam.get_world_to_view_transform().transform_points(pts)[:, 2]
        s = cam.transform_points_screen(pts, image_size=((H, W),))
        u, v = s[:, 0].floor().long(), s[:, 1].floor().long()
        ok = (zv > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        zb = torch.as_tensor(z["zbuf"], device=dev)[v.clamp(0, H - 1), u.clamp(0, W - 1)]
        mk = torch.as_tensor(z["mask"], device=dev)[v.clamp(0, H - 1), u.clamp(0, W - 1)]
        seen |= ok & mk & ((zv - zb).abs() < torch.clamp(rel * zv, min=abs_tol))
    out = np.zeros(hit.shape, bool)
    out[hit] = seen.cpu().numpy()
    return out


def frustum_world(R, T, size, aspect=456 / 256, fov=60.0):
    """camera centre + 4 image corners at depth `size` (PyTorch3D: view = world @ R + T, +x left, +y up, +z forward)."""
    h = size * np.tan(np.deg2rad(fov) / 2)
    w = h * aspect
    v = np.array([[0, 0, 0], [w, h, size], [-w, h, size], [-w, -h, size], [w, -h, size]], np.float64)
    return (v - np.asarray(T)[None]) @ np.asarray(R).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="neuschwanstein")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--steps", type=int, nargs="+", default=[10])
    ap.add_argument("--az", type=float, default=315.0)
    ap.add_argument("--dist", type=float, default=1.5)
    ap.add_argument("--elev", type=float, default=0.5)
    ap.add_argument("--size", type=int, nargs=2, default=[1080, 1920])
    ap.add_argument("--frustum", type=float, default=0.07, help="frustum depth as a fraction of the ROI diagonal")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    dev = torch.device("cuda")
    out = os.path.join(os.path.dirname(HERE), "assets", "stage1")
    os.makedirs(out, exist_ok=True)
    params, sj, mesh, lo, hi = S1.load(a.scene, dev)
    c, ext = 0.5 * (lo + hi), hi - lo
    rad = 0.5 * float(np.linalg.norm(ext[[0, 2]]))
    d = a.dist * max(rad, 0.9 * float(ext[1]))
    az = np.deg2rad(a.az)
    eye = (c[0] + d * np.cos(az), c[1] + a.elev * d, c[2] + d * np.sin(az))
    R, T = look_at_view_transform(eye=(eye,), at=(tuple(c),), up=((0.0, 1.0, 0.0),), device=dev)
    H, W = a.size
    rgb, world, hit, cam = S1.render(mesh, params, float(sj["camera"]["contrast_factor"]), R, T, H, W, dev)

    def proj(p):
        p = torch.as_tensor(np.asarray(p, np.float64), dtype=torch.float32, device=dev)
        return cam.transform_points_screen(p, image_size=((H, W),))[:, :2].cpu().numpy()

    ep = json.load(open(os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "episodes", "V3-T0-D1", f"{a.scene}_s{a.start}.json")))
    fs = a.frustum * float(np.linalg.norm(ext))
    # sanity: the stored depth of step 0 equals a re-render from the stored pose (checks the camera convention of the visibility test)
    z0 = svc(a.scene, a.start, 0)
    _, w0, h0, cam0 = S1.render(mesh, params, 1.0, torch.as_tensor(z0["R"][None], dtype=torch.float32, device=dev),
                                torch.as_tensor(z0["T"][None], dtype=torch.float32, device=dev), *z0["zbuf"].shape, dev)
    zv0 = cam0.get_world_to_view_transform().transform_points(torch.as_tensor(w0[h0], device=dev))[:, 2].cpu().numpy()
    both = h0 & z0["mask"]
    zr = np.zeros(h0.shape, np.float32); zr[h0] = zv0
    print("sanity step 0: mask agreement", float((h0 == z0["mask"]).mean()).__round__(4), "median |z_rerender - z_stored|",
          float(np.median(np.abs(zr[both] - z0["zbuf"][both]))).__round__(4), "self-visibility",
          float(seen_mask(w0, h0, [z0], params.zfar, dev)[h0].mean()).__round__(4), flush=True)

    for t in a.steps:
        recs = [svc(a.scene, a.start, i) for i in range(t + 1)]
        seen = seen_mask(world, hit, recs, params.zfar, dev)
        f = rgb.astype(np.float32) / 255
        lum = f @ np.array([0.299, 0.587, 0.114], np.float32)
        ghost = (0.66 + 0.22 * lum)[..., None] * np.array([0.88, 0.93, 1.0], np.float32)          # pale blue-grey, keeps the shading
        img = np.where(seen[..., None], f, ghost)
        rgba = np.dstack([(img * 255).round().astype(np.uint8), (hit * 255).astype(np.uint8)])
        name = f"{a.scene}_s{a.start}_t{t}{a.tag}"
        Image.fromarray(rgba).save(os.path.join(out, name + "_map.png"))

        fig = plt.figure(figsize=(W / 200, H / 200), dpi=200)
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
        cur = recs[-1]
        cen = proj(np.stack([r["cam_center"] for r in recs]))
        ax.plot(cen[:, 0], cen[:, 1], "-", color="white", lw=3.2, solid_capstyle="round", zorder=3)
        ax.plot(cen[:, 0], cen[:, 1], "-o", color=C_TRAJ, lw=1.6, ms=3.2, zorder=4)

        def frustum(Rc, Tc, col, lw, alpha, zo):
            p = proj(frustum_world(Rc, Tc, fs))
            ax.add_patch(Polygon(p[1:], closed=True, fc=col, ec=col, alpha=alpha, lw=0, zorder=zo))
            for i in range(1, 5):
                ax.plot([p[0, 0], p[i, 0]], [p[0, 1], p[i, 1]], color=col, lw=lw, zorder=zo + 1)
                ax.plot([p[i, 0], p[i % 4 + 1, 0]], [p[i, 1], p[i % 4 + 1, 1]], color=col, lw=lw, zorder=zo + 1)

        for j in range(len(cur["legal_R"])):
            frustum(cur["legal_R"][j], cur["legal_T"][j], C_CAND, 1.1, 0.22, 5)
        frustum(cur["R"], cur["T"], C_CUR, 1.6, 0.35, 7)
        fig.savefig(os.path.join(out, name + "_overlay.png"), transparent=True)
        fig.savefig(os.path.join(out, name + "_overlay.pdf"), transparent=True)
        plt.close(fig)
        base = Image.new("RGBA", (W, H), "white"); base.alpha_composite(Image.fromarray(rgba))
        base.alpha_composite(Image.open(os.path.join(out, name + "_overlay.png")).convert("RGBA").resize((W, H)))
        base.convert("RGB").save(os.path.join(out, name + "_composite.jpg"), quality=93)
        print(name, "observed share of visible surface", float(seen[hit].mean()).__round__(3), "official coverage", round(ep["coverage_official"][t], 3),
              "candidates", len(cur["legal_R"]), flush=True)


if __name__ == "__main__":
    main()
