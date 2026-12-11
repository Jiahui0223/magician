"""Fig. 2, Stage 1 ABSTRACT panels (magician env, light rasterisation only, no model inference, read-only).

No scene texture / background: the real partial TSDF of a state drawn as stacked "token" cubes (small gap + dark outlines),
in the same viewpoint as the real Stage 1 panels (p11 / p13 of s3_stage1_panels.py), so that the panels still correspond.

  A  surface      : observed surface band cells (purple)
  B  surface+free : + carved free space as translucent green cubes
  C  cutaway      : a block of the map at the latent resolution (2 x 2 x 2 cells of the 4x grid) with all three states
                    (surface purple / free green / unknown grey), the half facing the viewer removed to show the inside
  rays_<A|C>      : the chosen candidate c_i and a sparse subset of its 64 x 114 rays with the points where the latent is sampled
Data: work_dirs/cvpr_results/figs/fig2/tsdf/<state>.npz (t1_partial_tsdf.py), model/<state>.npz (rays, m1_model_internals.py).
Outputs: assets/stage1_abstract/<state>_<variant>.png (transparent, cropped to content)."""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
sys.path.insert(0, os.path.join(REPO, "experiments", "exp3b_macaronspp_transfer"))
import m_magician_replay as RP  # noqa: E402
np, torch, P = RP.np, RP.torch, RP.P
from pytorch3d.renderer import FoVPerspectiveCameras, look_at_view_transform, RasterizationSettings, MeshRasterizer  # noqa: E402
from pytorch3d.structures import Meshes  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from PIL import Image  # noqa: E402

COL = {"band": (0.56, 0.38, 0.82), "free": (0.42, 0.80, 0.52), "unk": (0.80, 0.81, 0.84)}
C_CUR, C_PICK = "#1f4e9c", "#d81b60"
CUBE_V = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)], np.float32)
CUBE_F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int64)
LIGHT = np.array([0.35, 1.0, 0.55]) / np.linalg.norm([0.35, 1.0, 0.55])


def raster_tokens(cen, size, cam, H, W, dev, gap=0.86, edge=0.06):
    """cubes (centre [N, 3], edge length size * gap) -> zbuf [H, W] (inf = empty), shade [H, W], cube index [H, W], outline mask [H, W]."""
    s = size * gap
    v = torch.as_tensor(cen[:, None] + CUBE_V[None] * s, device=dev).reshape(-1, 3)
    f = torch.as_tensor(CUBE_F[None] + 8 * np.arange(len(cen))[:, None, None], device=dev).reshape(-1, 3)
    rs = RasterizationSettings(image_size=(H, W), blur_radius=0.0, faces_per_pixel=1, max_faces_per_bin=4000000)
    with torch.no_grad():
        fr = MeshRasterizer(cameras=cam, raster_settings=rs)(Meshes([v], [f]))
        p2f = fr.pix_to_face[0, ..., 0]
        hit = p2f >= 0
        pf = p2f.clamp(min=0)
        tri = v[f[pf]]
        world = (fr.bary_coords[0, ..., 0, :, None] * tri).sum(-2)
        ci = torch.div(pf, 12, rounding_mode="floor")
        local = (world - torch.as_tensor(cen, device=dev)[ci]) / s
        outline = ((local.abs() > 0.5 - edge).sum(-1) >= 2) & hit
        n = torch.cross(tri[..., 1, :] - tri[..., 0, :], tri[..., 2, :] - tri[..., 0, :], dim=-1)
        n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        shade = 0.62 + 0.38 * (n @ torch.as_tensor(LIGHT, dtype=n.dtype, device=dev)).abs()
        z = torch.where(hit, fr.zbuf[0, ..., 0], torch.full_like(shade, float("inf")))
    return z.cpu().numpy(), shade.cpu().numpy(), ci.cpu().numpy(), outline.cpu().numpy()


def paint(z, sh, ci, ol, colors, outline_dark=0.55):
    img = np.ones(z.shape + (3,), np.float32)
    m = np.isfinite(z)
    img[m] = sh[m][:, None] * colors[ci[m]]
    img[ol] = outline_dark * img[ol]
    return img, m


def cell_centres(g, idx, factor=1):
    """cell indices [N, 3] of the 4x grid (factor 1) or of its 2 x 2 x 2 aggregation (factor 2) -> y-up runtime centres."""
    c = float(g["cell_runtime"]) * factor
    return np.stack([g["bmin_y"][0] + (idx[:, 0] + 0.5) * c, g["bmin_y"][1] + (idx[:, 2] + 0.5) * c, g["bmax_y"][2] - (idx[:, 1] + 0.5) * c], 1).astype(np.float32)


def frustum_world(R, T, size, aspect=456 / 256, fov=60.0):
    h = size * np.tan(np.deg2rad(fov) / 2)
    w = h * aspect
    v = np.array([[0, 0, 0], [w, h, size], [-w, h, size], [-w, -h, size], [w, -h, size]], np.float64)
    return (v - np.asarray(T)[None]) @ np.asarray(R).T


def save_crop(img, mask, path, overlay=None, pad=40):
    """img [H, W, 3] + alpha mask (+ optional RGBA overlay of the same size) -> transparent PNG cropped to the content."""
    rgba = np.dstack([(np.clip(img, 0, 1) * 255).round().astype(np.uint8), (mask * 255).astype(np.uint8)])
    im = Image.fromarray(rgba)
    if overlay is not None:
        im.alpha_composite(overlay)
    a = np.asarray(im)[..., 3] > 0
    ys, xs = np.where(a)
    box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, im.size[0]), min(ys.max() + pad, im.size[1]))
    im.crop(box).save(path)
    return box


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="neuschwanstein"); ap.add_argument("--start", type=int, default=1); ap.add_argument("--t", type=int, default=4)
    ap.add_argument("--az", type=float, default=215.0); ap.add_argument("--dist", type=float, default=1.9); ap.add_argument("--elev", type=float, default=0.45)
    ap.add_argument("--size", type=int, nargs=2, default=[2160, 3840])
    ap.add_argument("--ray_stride", type=int, nargs=2, default=[13, 16])
    a = ap.parse_args()
    dev = torch.device("cuda")
    H, W = a.size
    st = f"{a.scene}_s{a.start}_t{a.t}"
    out = os.path.join(os.path.dirname(HERE), "assets", "stage1_abstract")
    os.makedirs(out, exist_ok=True)
    name = os.path.join(out, st)
    params = RP.load_params(os.path.join(P.MAGICIAN_CLEAN_ROOT, "configs", "macarons", "macarons_default_training_config.json"))
    sj = json.load(open(os.path.join(P.scene_dir(a.scene), "settings.json")))
    lo, hi = 10.0 * np.asarray(sj["scene"]["x_min"], np.float64), 10.0 * np.asarray(sj["scene"]["x_max"], np.float64)
    g = np.load(os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "tsdf", f"{st}.npz"))
    zm = np.load(os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "model", f"{st}.npz"))
    rec = np.load(os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "g3", "closed_loop", "outdoor", "V3-T0-D1", "V2M", "svc",
                               f"V2M_{a.scene}_s{a.start}_r0", f"svc_{a.scene}_s{a.start}_t{a.t}.npz"))
    cc = np.asarray(rec["cam_center"], np.float64)
    # same camera as the real Stage 1 panels (s3_stage1_panels.py)
    c, ext = 0.5 * (lo + hi), hi - lo
    d = a.dist * max(0.5 * float(np.linalg.norm(ext[[0, 2]])), 0.9 * float(ext[1]))
    az = np.deg2rad(a.az)
    eye = np.array([c[0] + d * np.cos(az), c[1] + a.elev * d, c[2] + d * np.sin(az)])
    at = 0.75 * c + 0.25 * cc
    R, T = look_at_view_transform(eye=(tuple(map(float, eye)),), at=(tuple(map(float, at)),), up=((0.0, 1.0, 0.0),), device=dev)
    cam = FoVPerspectiveCameras(R=R, T=T, zfar=params.zfar, device=dev)
    proj = lambda p: cam.transform_points_screen(torch.as_tensor(np.asarray(p, np.float64), dtype=torch.float32, device=dev), image_size=((H, W),))[:, :2].cpu().numpy()  # noqa: E731
    cs = float(g["cell_runtime"])
    band, free, dom = g["band"] > 0, (g["free"] > 127) & (g["band"] == 0), g["dom"] > 0

    # ---------------- A: surface tokens
    ib = np.argwhere(band)
    zb, sb, cb, ob = raster_tokens(cell_centres(g, ib), cs, cam, H, W, dev)
    imgA, mA = paint(zb, sb, cb, ob, np.tile(np.asarray(COL["band"], np.float32), (len(ib), 1)))
    boxA = save_crop(imgA, mA, name + "_A_surface.png")

    # ---------------- B: + translucent free space
    jf = np.argwhere(free)
    zf, sf, cf, of = raster_tokens(cell_centres(g, jf), cs, cam, H, W, dev, gap=0.8)
    imgB, mB = imgA.copy(), mA.copy()
    front = np.isfinite(zf) & (zf < zb)
    al = 0.30
    fc = np.asarray(COL["free"], np.float32)
    fcol = sf[front][:, None] * fc[None]
    fcol[of[front]] *= 0.75
    under = np.where(mA[front][:, None], imgA[front], 1.0)
    imgB[front] = (1 - al) * under + al * fcol
    mB = mA | front
    alphaB = np.where(mA, 1.0, np.where(front, al + 0.15, 0.0))
    rgba = np.dstack([(np.clip(imgB, 0, 1) * 255).round().astype(np.uint8), (alphaB * 255).round().astype(np.uint8)])
    Image.fromarray(rgba).crop(boxA if False else save_crop(imgB, mB, name + "_B_surface_free_tmp.png")).save(name + "_B_surface_free.png")
    os.remove(name + "_B_surface_free_tmp.png")

    # ---------------- C: cut-away block at the latent resolution, three states
    X, Y, Z = band.shape
    pad = [(0, X % 2), (0, Y % 2), (0, Z % 2)]
    bp, fp, dp = np.pad(band, pad), np.pad(g["free"].astype(np.float32) / 255 * (~band), pad), np.pad(dom, pad)
    r8 = lambda x, op: op(x.reshape(x.shape[0] // 2, 2, x.shape[1] // 2, 2, x.shape[2] // 2, 2), axis=(1, 3, 5))  # noqa: E731
    b8, f8, d8 = r8(bp, np.any), r8(fp, np.mean), r8(dp, np.any)
    state = np.full(b8.shape, -1, np.int8)
    state[d8] = 2
    state[d8 & (f8 > 0.5)] = 1
    state[b8] = 0
    known = state >= 0
    obs = (state == 0) | (state == 1)
    lo_i = np.maximum(np.argwhere(obs).min(0) - 2, 0)
    hi_i = np.minimum(np.argwhere(obs).max(0) + 3, np.asarray(state.shape))
    crop = np.zeros_like(known)
    crop[lo_i[0]:hi_i[0], lo_i[1]:hi_i[1], lo_i[2]:hi_i[2]] = True
    c8 = 2 * cs
    i_cam = int(np.floor((cc[0] - g["bmin_y"][0]) / c8))                       # cut plane x = x_camera; the viewer looks from -x
    ii = np.arange(state.shape[0])[:, None, None]
    keep = known & crop & (ii >= i_cam)
    idx = np.argwhere(keep)
    cols = np.asarray([COL["band"], COL["free"], COL["unk"]], np.float32)[state[keep]]
    zc, sc, ccx, oc = raster_tokens(cell_centres(g, idx, 2), c8, cam, H, W, dev, gap=0.9, edge=0.05)
    imgC, mC = paint(zc, sc, ccx, oc, cols)
    save_crop(imgC, mC, name + "_C_cutaway.png")

    # ---------------- rays of the executed candidate c_i, over A and over C
    p, kM, n = int(zm["pick"]), float(zm["k_M"]), int(zm["n_points"])
    o, dirs, L = zm["o_runtime"][p], zm["d_runtime"][p].reshape(64, 114, 3), (zm["tcap"][p] * kM).reshape(64, 114)
    for tag, img, msk in (("A", imgA, mA), ("C", imgC, mC)):
        fig = plt.figure(figsize=(W / 200, H / 200), dpi=200)
        fig.patch.set_alpha(0.0)
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off"); ax.patch.set_alpha(0.0)
        op = proj(o[None])[0]
        for v in range(a.ray_stride[0] // 2, 64, a.ray_stride[0]):
            for u in range(a.ray_stride[1] // 2, 114, a.ray_stride[1]):
                ts = (np.arange(n) + 0.5) / n * L[v, u]
                q = proj(o[None] + dirs[v, u][None] * np.concatenate([[0.0], ts, [L[v, u]]])[:, None])
                ax.plot(q[[0, -1], 0], q[[0, -1], 1], color=C_PICK, lw=1.2, alpha=0.85, zorder=6)
                ax.plot(q[1:-1:4, 0], q[1:-1:4, 1], "o", color="white", mec=C_PICK, mew=0.9, ms=3.4, zorder=7)
        fp_ = proj(frustum_world(zm["legal_R"][p], zm["legal_T"][p], 7.0))
        ax.add_patch(Polygon(fp_[1:], closed=True, fc=C_PICK, ec="none", alpha=0.35, zorder=9))
        for i in range(1, 5):
            ax.plot([fp_[0, 0], fp_[i, 0]], [fp_[0, 1], fp_[i, 1]], color=C_PICK, lw=2.4, zorder=10)
            ax.plot([fp_[i, 0], fp_[i % 4 + 1, 0]], [fp_[i, 1], fp_[i % 4 + 1, 1]], color=C_PICK, lw=2.4, zorder=10)
        tmp = name + "_ov.png"
        fig.savefig(tmp, transparent=True); plt.close(fig)
        save_crop(img, msk, name + f"_rays_{tag}.png", overlay=Image.open(tmp).convert("RGBA").resize((W, H)))
        os.remove(tmp)
    print(st, "| band cells", len(ib), "| free cells", len(jf), "| cutaway cells", len(idx), "(surface / free / unknown:",
          [int((state[keep] == s).sum()) for s in (0, 1, 2)], ") | cut at x index", i_cam, "| pick", p)


if __name__ == "__main__":
    main()
