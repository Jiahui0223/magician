"""Fig. 2, Stage 1 preview panels (magician env, light GPU rasterisation only, no model inference, read-only).

  1.1 initial observation : real textured scene + the initial camera, the REAL stored depth map pasted on its image plane
  1.2 partial TSDF        : the real 4x partial TSDF of that observation (t1_partial_tsdf.py): BAND cells = solid cubes,
                            carved free space = translucent green, unknown = grey ghost of the scene; + a vertical slice image
  1.3 candidate poses     : the legal one-step neighbours the planner scored at this step (translations = camera glyphs joined to
                            the current camera, in-place rotations = narrow view glyphs), one highlighted as c_i, over the 1.2 map
Outputs: assets/stage1/<scene>_s<k>_t<t>_p11.jpg / _p12.jpg / _p12_slice.png / _p13.jpg"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s1_scene_thumbs as S1  # noqa: E402
import s2_stage1_map as S2  # noqa: E402
np, torch, REPO = S1.np, S1.torch, S1.REPO
from pytorch3d.renderer import FoVPerspectiveCameras, look_at_view_transform, RasterizationSettings, MeshRasterizer  # noqa: E402
from pytorch3d.structures import Meshes  # noqa: E402
from PIL import Image  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

SENSOR_RANGE = 70.0
C_CUR, C_CAND, C_PICK = "#1f4e9c", "#f08a24", "#d81b60"
COL_BAND = np.array([0.55, 0.36, 0.80], np.float32)
COL_FREE = np.array([0.10, 0.75, 0.30], np.float32)
COL_UNK = np.array([0.60, 0.62, 0.66], np.float32)
FREE_ALPHA = [0.28]
CUBE_V = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)], np.float32)
CUBE_F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int64)


def cell_centres(g, idx):
    """4x cell indices [N, 3] (i, j, k of the z-up model grid) -> y-up runtime centres (i -> +x, j -> -z, k -> +y)."""
    c = float(g["cell_runtime"])
    return np.stack([g["bmin_y"][0] + (idx[:, 0] + 0.5) * c, g["bmin_y"][1] + (idx[:, 2] + 0.5) * c, g["bmax_y"][2] - (idx[:, 1] + 0.5) * c], 1).astype(np.float32)


def raster_cubes(centres, size, cam, H, W, dev, light=(0.35, 0.85, 0.4)):
    """-> zbuf (view z, inf where empty) [H, W], shade [H, W] in [0.55, 1] (flat Lambert per face)."""
    v = torch.as_tensor(centres[:, None] + CUBE_V[None] * size, device=dev).reshape(-1, 3)
    f = torch.as_tensor(CUBE_F[None] + 8 * np.arange(len(centres))[:, None, None], device=dev).reshape(-1, 3)
    rs = RasterizationSettings(image_size=(H, W), blur_radius=0.0, faces_per_pixel=1, max_faces_per_bin=3000000)
    with torch.no_grad():
        fr = MeshRasterizer(cameras=cam, raster_settings=rs)(Meshes([v], [f]))
        p2f = fr.pix_to_face[0, ..., 0]
        tri = v[f[p2f.clamp(min=0)]]
        n = torch.cross(tri[..., 1, :] - tri[..., 0, :], tri[..., 2, :] - tri[..., 0, :], dim=-1)
        n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        l = torch.tensor(light, device=dev); l = l / l.norm()
        sh = 0.55 + 0.45 * (n @ l).abs()
        z = torch.where(p2f >= 0, fr.zbuf[0, ..., 0], torch.full_like(sh, float("inf")))
    return z.cpu().numpy(), sh.cpu().numpy()


def ghost_of(rgb):
    f = rgb.astype(np.float32) / 255
    lum = f @ np.array([0.299, 0.587, 0.114], np.float32)
    return (0.70 + 0.22 * lum)[..., None] * np.array([0.93, 0.95, 1.0], np.float32)


def view_of(mesh, params, contrast, eye, at, H, W, dev):
    R, T = look_at_view_transform(eye=(tuple(map(float, eye)),), at=(tuple(map(float, at)),), up=((0.0, 1.0, 0.0),), device=dev)
    rgb, world, hit, cam = S1.render(mesh, params, contrast, R, T, H, W, dev)
    zs = np.full(hit.shape, np.inf, np.float32)
    zs[hit] = cam.get_world_to_view_transform().transform_points(torch.as_tensor(world[hit], device=dev))[:, 2].cpu().numpy()
    proj = lambda p: cam.transform_points_screen(torch.as_tensor(np.asarray(p, np.float64), dtype=torch.float32, device=dev), image_size=((H, W),))[:, :2].cpu().numpy()  # noqa: E731
    return rgb, hit, zs, cam, proj, world


def tsdf_layers(base, hit, zs, g, cam, H, W, dev, show_free=True):
    """ghost scene + translucent free space + solid BAND cubes (depth-tested against the scene and each other)."""
    c = float(g["cell_runtime"])
    img = np.where(hit[..., None], base, 1.0).astype(np.float32)
    zf, _ = raster_cubes(cell_centres(g, np.argwhere((g["free"] > 127) & (g["band"] == 0))), c, cam, H, W, dev)
    zb, sb = raster_cubes(cell_centres(g, np.argwhere(g["band"] > 0)), c * 0.92, cam, H, W, dev)
    band = np.isfinite(zb) & (zb < zs + 1.5 * c)
    img[band] = sb[band][:, None] * COL_BAND[None]
    free = np.isfinite(zf) & (zf < np.minimum(zs, np.where(band, zb, np.inf))) & show_free
    img[free] = (1 - FREE_ALPHA[0]) * img[free] + FREE_ALPHA[0] * COL_FREE[None]
    return img, hit | band | free


def draw_frustum(ax, proj, R, T, size, col, lw=1.4, alpha=0.25, fov=60.0, z=5):
    p = proj(S2.frustum_world(R, T, size, fov=fov))
    ax.add_patch(Polygon(p[1:], closed=True, fc=col, ec="none", alpha=alpha, zorder=z))
    for i in range(1, 5):
        ax.plot([p[0, 0], p[i, 0]], [p[0, 1], p[i, 1]], color=col, lw=lw, zorder=z + 1, solid_capstyle="round")
        ax.plot([p[i, 0], p[i % 4 + 1, 0]], [p[i, 1], p[i % 4 + 1, 1]], color=col, lw=lw, zorder=z + 1, solid_capstyle="round")
    return p


def canvas(img, H, W, mask=None):
    """mask = pixels with content; everything else is transparent in the .png output (line widths scale with the resolution)."""
    dpi = 200.0 * W / 1920.0
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
    fig.patch.set_alpha(0.0)
    rgba = np.dstack([np.clip(img, 0, 1), np.ones(img.shape[:2], np.float32) if mask is None else mask.astype(np.float32)])
    ax = fig.add_axes([0, 0, 1, 1]); ax.patch.set_alpha(0.0); ax.imshow(rgba, extent=(0, W, H, 0), interpolation="nearest")
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    return fig, ax


def save(fig, path):
    fig.savefig(path + ".png", transparent=True)                 # transparent background
    fig.savefig(path + ".jpg", facecolor="white", pil_kwargs={"quality": 93})
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="neuschwanstein"); ap.add_argument("--start", type=int, default=3); ap.add_argument("--t", type=int, default=0)
    ap.add_argument("--az", type=float, default=215.0); ap.add_argument("--dist", type=float, default=1.9); ap.add_argument("--elev", type=float, default=0.45)
    ap.add_argument("--zoom", type=float, nargs=3, default=[24.0, 15.0, 20.0], help="1.3 view: back / up / side offset of the eye from the camera (runtime units)")
    ap.add_argument("--size", type=int, nargs=2, default=[1080, 1920])
    ap.add_argument("--bg", default="ghost", choices=["ghost", "color"], help="1.2 / 1.3 background: grey ghost or the textured scene")
    ap.add_argument("--free", type=int, default=1, help="1.2 / 1.3: draw the carved free space")
    ap.add_argument("--free_alpha", type=float, default=0.28)
    ap.add_argument("--box", type=int, default=0, help="1.2: draw the map domain (scene box) as a wireframe")
    ap.add_argument("--tag", default="")
    ap.add_argument("--p13", default="zoom", choices=["zoom", "main"], help="1.3 view: own zoomed view, or the same view as 1.1 / 1.2 (+ a crop around the camera)")
    a = ap.parse_args()
    sfx = a.tag or ("" if (a.bg == "ghost" and a.free) else f"_{a.bg}" + ("" if a.free else "_nofree"))
    FREE_ALPHA[0] = a.free_alpha
    bgf = (lambda x: x.astype(np.float32) / 255) if a.bg == "color" else ghost_of
    dev = torch.device("cuda")
    H, W = a.size
    out = os.path.join(os.path.dirname(HERE), "assets", "stage1")
    os.makedirs(out, exist_ok=True)
    name = os.path.join(out, f"{a.scene}_s{a.start}_t{a.t}")
    params, sj, mesh, lo, hi = S1.load(a.scene, dev)
    contrast = float(sj["camera"]["contrast_factor"])
    rec = S2.svc(a.scene, a.start, a.t)
    g = np.load(os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "tsdf", f"{a.scene}_s{a.start}_t{a.t}.npz"))
    cc, Rc, Tc = np.asarray(rec["cam_center"], np.float64), rec["R"], rec["T"]
    fwd = np.asarray(Rc)[:, 2]
    c, ext = 0.5 * (lo + hi), hi - lo
    diag = float(np.linalg.norm(ext))
    d = a.dist * max(0.5 * float(np.linalg.norm(ext[[0, 2]])), 0.9 * float(ext[1]))
    az = np.deg2rad(a.az)
    eye = np.array([c[0] + d * np.cos(az), c[1] + a.elev * d, c[2] + d * np.sin(az)])
    at = 0.75 * c + 0.25 * cc
    rgb, hit, zs, cam, proj, world = view_of(mesh, params, contrast, eye, at, H, W, dev)

    # ---------------- 1.1  (rays of the executed views 0..t to the real surface; the measured depth painted on the surface they hit.
    #                        Only depth within the sensor range (z < 70) is a measurement = exactly what the map of 1.2 is built from.)
    recs = [S2.svc(a.scene, a.start, i) for i in range(a.t + 1)]
    img = np.where(hit[..., None], rgb.astype(np.float32) / 255, 1.0)
    near, far = np.zeros(hit.shape, bool), np.zeros(hit.shape, bool)
    wt = torch.as_tensor(world[hit], device=dev)
    for r in recs:
        sm = S2.seen_mask(world, hit, [r], params.zfar, dev)
        camr = FoVPerspectiveCameras(R=torch.as_tensor(r["R"][None], dtype=torch.float32, device=dev), T=torch.as_tensor(r["T"][None], dtype=torch.float32, device=dev), zfar=params.zfar, device=dev)
        zr = np.zeros(hit.shape, np.float32)
        zr[hit] = camr.get_world_to_view_transform().transform_points(wt)[:, 2].cpu().numpy()
        near |= sm & (zr < SENSOR_RANGE)
        far |= sm & (zr >= SENSOR_RANGE)
    far &= ~near
    dist = np.linalg.norm(world - cc[None, None].astype(np.float32), axis=-1)
    v0, v1 = float(dist[near].min()), float(np.percentile(dist[near], 99.5))
    img[near] = 0.22 * img[near] + 0.78 * plt.get_cmap("turbo_r")(np.clip((dist[near] - v0) / (v1 - v0), 0, 1))[:, :3]
    img[far] = 0.55 * img[far] + 0.45 * np.array([0.82, 0.86, 0.95], np.float32)
    fig, ax = canvas(img, H, W, hit)
    st = 20 if len(recs) == 1 else 44
    for r in recs:
        zb, mk = np.asarray(r["zbuf"], np.float32), np.asarray(r["mask"], bool)
        _, w0, h0, _ = S1.render(mesh, params, 1.0, torch.as_tensor(r["R"][None], dtype=torch.float32, device=dev), torch.as_tensor(r["T"][None], dtype=torch.float32, device=dev), *zb.shape, dev)
        cp = proj(np.asarray(r["cam_center"], np.float64)[None])[0]
        for v in range(st // 2, zb.shape[0], st):
            for u in range(st // 2, zb.shape[1], st):
                if h0[v, u] and mk[v, u] and zb[v, u] < SENSOR_RANGE:
                    q = proj(w0[v, u][None])[0]
                    ax.plot([cp[0], q[0]], [cp[1], q[1]], color=C_CUR, lw=0.6, alpha=0.5, zorder=5)
                    ax.plot(*q, "o", color=C_CUR, ms=1.6, zorder=6)
    draw_frustum(ax, proj, Rc, Tc, 0.03 * diag, C_CUR, lw=1.8, alpha=0.4, z=8)
    ax.plot(*proj(cc[None])[0], "o", color=C_CUR, ms=5, zorder=9)
    save(fig, name + "_p11")

    # ---------------- 1.2
    img12, m12 = tsdf_layers(bgf(rgb), hit, zs, g, cam, H, W, dev, bool(a.free))
    fig, ax = canvas(img12, H, W, m12)
    draw_frustum(ax, proj, Rc, Tc, 0.06 * diag, C_CUR, lw=1.6, alpha=0.3)
    if a.box:
        cs = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        for i, j in ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)):
            q2 = proj(cs[[i, j]])
            ax.plot(q2[:, 0], q2[:, 1], color="#555555", lw=1.0, ls=(0, (4, 3)), zorder=9)
    j0 = int(np.clip(np.floor((g["bmax_y"][2] - cc[2]) / float(g["cell_runtime"])), 0, g["sdf"].shape[1] - 1))     # vertical slice through the camera (x-y plane)
    zc = g["bmax_y"][2] - (j0 + 0.5) * float(g["cell_runtime"])
    q = proj(np.array([[g["bmin_y"][0], g["bmin_y"][1], zc], [g["bmax_y"][0], g["bmin_y"][1], zc], [g["bmax_y"][0], g["bmax_y"][1], zc], [g["bmin_y"][0], g["bmax_y"][1], zc]]))
    save(fig, name + f"_p12{sfx}")
    # slice image: unknown grey, free pale green, BAND coloured by the signed distance
    sdf, bd, fr_ = g["sdf"][:, j0, :].T[::-1] / 127.0, g["band"][:, j0, :].T[::-1], g["free"][:, j0, :].T[::-1]
    sl = np.tile(COL_UNK, sdf.shape + (1,))
    sl[(fr_ > 127)] = 0.45 + 0.55 * COL_FREE
    sl[bd > 0] = COL_BAND
    fig = plt.figure(figsize=(sl.shape[1] / 18, sl.shape[0] / 18), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(sl, interpolation="nearest"); ax.axis("off")
    ax.set_xticks(np.arange(-.5, sl.shape[1], 1), minor=True); ax.set_yticks(np.arange(-.5, sl.shape[0], 1), minor=True)
    fig.savefig(name + "_p12_slice.png"); plt.close(fig)

    # ---------------- 1.3 (zoomed on the camera)
    fh = fwd.copy(); fh[1] = 0; fh /= max(np.linalg.norm(fh), 1e-9)
    side = np.cross([0.0, 1.0, 0.0], fh)
    eye3 = cc - a.zoom[0] * fh + np.array([0, a.zoom[1], 0]) + a.zoom[2] * side
    if a.p13 == "main":
        proj3, img13, m13, k3 = proj, img12, m12, 1.7                 # same picture as 1.2; glyphs a little larger
    else:
        rgb3, hit3, zs3, cam3, proj3, _ = view_of(mesh, params, contrast, eye3, cc + 10.0 * fh, H, W, dev)
        img13, m13 = tsdf_layers(bgf(rgb3), hit3, zs3, g, cam3, H, W, dev, bool(a.free))
        k3 = 1.0
    fig, ax = canvas(img13, H, W, m13)
    nxt = S2.svc(a.scene, a.start, a.t + 1)["pose_idx"]
    L = np.asarray(rec["legal_idx"]); cur = np.asarray(rec["pose_idx"])
    c0 = proj3(cc[None])[0]
    for j in range(len(L)):
        pick = bool((L[j] == nxt).all())
        col = C_PICK if pick else C_CAND
        moved = bool((L[j][:3] != cur[:3]).any())
        if moved:
            pc = proj3(np.asarray(rec["legal_center"][j])[None])[0]
            ax.plot([c0[0], pc[0]], [c0[1], pc[1]], ls=(0, (3, 2)), color=col, lw=1.3, zorder=6)
            draw_frustum(ax, proj3, rec["legal_R"][j], rec["legal_T"][j], 3.0 * k3, col, lw=1.5 if not pick else 2.2, alpha=0.25, z=7)
            ax.plot(*pc, "o", color=col, ms=4, zorder=9)
            tip = pc
        else:
            pr = draw_frustum(ax, proj3, rec["legal_R"][j], rec["legal_T"][j], 5.5 * k3, col, lw=1.2 if not pick else 2.0, alpha=0.18, fov=24.0, z=7)
            tip = pr[1:].mean(0)
        if pick or a.p13 == "zoom":                              # main view: only the highlighted candidate is labelled (no clutter)
          ax.text(tip[0] + 10, tip[1] - 10, "$c_i$" if pick else f"$c_{{{j + 1}}}$", color=col, fontsize=9 if not pick else 12, zorder=12,
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.6))
    draw_frustum(ax, proj3, Rc, Tc, 3.6 * k3, C_CUR, lw=2.2, alpha=0.35, z=10)
    ax.plot(*c0, "o", color=C_CUR, ms=5, zorder=11)
    save(fig, name + f"_p13{sfx}")
    if a.p13 == "main":                                              # close-up: crop of the same picture around the camera
        im = Image.open(name + f"_p13{sfx}.png")
        cw, ch = W // 3, H // 3
        x0, y0 = int(np.clip(c0[0] - cw / 2, 0, W - cw)), int(np.clip(c0[1] - ch * 0.45, 0, H - ch))
        im.crop((x0, y0, x0 + cw, y0 + ch)).save(name + f"_p13{sfx}_crop.png")
    print("done", name, "camera", np.round(cc, 1), "forward", np.round(fwd, 2), "slice j", j0, "legal", len(L), "executed next", nxt, flush=True)


if __name__ == "__main__":
    main()
