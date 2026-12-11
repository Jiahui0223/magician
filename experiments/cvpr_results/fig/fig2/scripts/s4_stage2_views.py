"""Fig. 2, 3D views of the model internals in the SAME viewpoint as the Stage 1 panels (magician env, light rasterisation, read-only).

  rays    : the executed candidate c_i and a sparse subset of its 64 x 114 rays, drawn to the sensor range with the points where
            the latent is sampled (the model samples 32 points per ray; every 4th is drawn), over the scene + purple partial TSDF
  latent  : the latent mu_t as cubes at the latent resolution (cells containing observed surface), coloured by the first three
            principal components of the 16 channels; alone (transparent background) and over the faded scene
Outputs: assets/stage2/<scene>_s<k>_t<t>_rays.png / _latent_cubes.png / _latent_cubes_scene.png"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s1_scene_thumbs as S1  # noqa: E402
import s2_stage1_map as S2  # noqa: E402
import s3_stage1_panels as S3  # noqa: E402
np, torch, REPO, plt = S1.np, S1.torch, S1.REPO, S3.plt
from pytorch3d.renderer import RasterizationSettings, MeshRasterizer  # noqa: E402
from pytorch3d.structures import Meshes  # noqa: E402


def raster_cubes_idx(centres, size, cam, H, W, dev, light=(0.35, 0.85, 0.4)):
    v = torch.as_tensor(centres[:, None] + S3.CUBE_V[None] * size, device=dev).reshape(-1, 3)
    f = torch.as_tensor(S3.CUBE_F[None] + 8 * np.arange(len(centres))[:, None, None], device=dev).reshape(-1, 3)
    rs = RasterizationSettings(image_size=(H, W), blur_radius=0.0, faces_per_pixel=1, max_faces_per_bin=3000000)
    with torch.no_grad():
        fr = MeshRasterizer(cameras=cam, raster_settings=rs)(Meshes([v], [f]))
        p2f = fr.pix_to_face[0, ..., 0]
        tri = v[f[p2f.clamp(min=0)]]
        n = torch.cross(tri[..., 1, :] - tri[..., 0, :], tri[..., 2, :] - tri[..., 0, :], dim=-1)
        n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        l = torch.tensor(light, device=dev); l = l / l.norm()
        sh = 0.62 + 0.38 * (n @ l).abs()
        z = torch.where(p2f >= 0, fr.zbuf[0, ..., 0], torch.full_like(sh, float("inf")))
    return z.cpu().numpy(), sh.cpu().numpy(), torch.div(p2f, 12, rounding_mode="floor").cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="neuschwanstein"); ap.add_argument("--start", type=int, default=1); ap.add_argument("--t", type=int, default=4)
    ap.add_argument("--az", type=float, default=215.0); ap.add_argument("--dist", type=float, default=1.9); ap.add_argument("--elev", type=float, default=0.45)
    ap.add_argument("--size", type=int, nargs=2, default=[2160, 3840])
    ap.add_argument("--ray_stride", type=int, nargs=2, default=[9, 12])
    a = ap.parse_args()
    dev = torch.device("cuda")
    H, W = a.size
    out = os.path.join(os.path.dirname(HERE), "assets", "stage2")
    os.makedirs(out, exist_ok=True)
    name = os.path.join(out, f"{a.scene}_s{a.start}_t{a.t}")
    params, sj, mesh, lo, hi = S1.load(a.scene, dev)
    rec = S2.svc(a.scene, a.start, a.t)
    g = np.load(os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "tsdf", f"{a.scene}_s{a.start}_t{a.t}.npz"))
    z = np.load(os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "model", f"{a.scene}_s{a.start}_t{a.t}.npz"))
    cc = np.asarray(rec["cam_center"], np.float64)
    c, ext = 0.5 * (lo + hi), hi - lo
    d = a.dist * max(0.5 * float(np.linalg.norm(ext[[0, 2]])), 0.9 * float(ext[1]))
    az = np.deg2rad(a.az)
    eye = np.array([c[0] + d * np.cos(az), c[1] + a.elev * d, c[2] + d * np.sin(az)])
    rgb, hit, zs, cam, proj, world = S3.view_of(mesh, params, float(sj["camera"]["contrast_factor"]), eye, 0.75 * c + 0.25 * cc, H, W, dev)   # = the Stage 1 view

    # ---------------- rays of c_i through the map
    img, m = S3.tsdf_layers(rgb.astype(np.float32) / 255, hit, zs, g, cam, H, W, dev, False)
    fig, ax = S3.canvas(img, H, W, m)
    p, kM = int(z["pick"]), float(z["k_M"])
    o, dirs, L = z["o_runtime"][p], z["d_runtime"][p].reshape(64, 114, 3), (z["tcap"][p] * kM).reshape(64, 114)
    n = int(z["n_points"])
    op = proj(o[None])[0]
    for v in range(a.ray_stride[0] // 2, 64, a.ray_stride[0]):
        for u in range(a.ray_stride[1] // 2, 114, a.ray_stride[1]):
            ts = (np.arange(n) + 0.5) / n * L[v, u]
            pts = proj(o[None] + dirs[v, u][None] * np.concatenate([[0.0], ts, [L[v, u]]])[:, None])
            ax.plot(pts[[0, -1], 0], pts[[0, -1], 1], color=S3.C_PICK, lw=0.7, alpha=0.75, zorder=6)
            ax.plot(pts[1:-1:4, 0], pts[1:-1:4, 1], "o", color="white", mec=S3.C_PICK, mew=0.5, ms=2.0, zorder=7)
    S3.draw_frustum(ax, proj, rec["R"], rec["T"], 5.0, S3.C_CUR, lw=1.6, alpha=0.3, z=8)
    S3.draw_frustum(ax, proj, z["legal_R"][p], z["legal_T"][p], 6.0, S3.C_PICK, lw=2.2, alpha=0.35, z=9)
    ax.plot(*op, "o", color=S3.C_PICK, ms=4, zorder=10)
    S3.save(fig, name + "_rays")

    # ---------------- latent cubes (cells with observed surface), PCA colours
    mu, sup = z["mu"], z["band8"] > 0
    idx = np.argwhere(sup)
    x = mu[:, sup].T
    xc = x - x.mean(0)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    y = xc @ vt[:3].T
    col = np.clip((y - np.percentile(y, 2, 0)) / np.maximum(np.percentile(y, 98, 0) - np.percentile(y, 2, 0), 1e-9), 0, 1).astype(np.float32)
    col = 0.15 + 0.85 * col
    c8 = 2.0 * float(z["cell4_runtime"])
    cen = np.stack([z["bmin_y"][0] + (idx[:, 0] + 0.5) * c8, z["bmin_y"][1] + (idx[:, 2] + 0.5) * c8, z["bmax_y"][2] - (idx[:, 1] + 0.5) * c8], 1).astype(np.float32)
    zc, sh, ci = raster_cubes_idx(cen, c8 * 0.9, cam, H, W, dev)
    mk = np.isfinite(zc)
    cube = np.ones((H, W, 3), np.float32)
    cube[mk] = sh[mk][:, None] * col[ci[mk]]
    fig, ax = S3.canvas(cube, H, W, mk); S3.save(fig, name + "_latent_cubes")
    base = np.where(hit[..., None], S3.ghost_of(rgb), 1.0).astype(np.float32)
    vis = mk & (zc < zs + 2.0 * c8)
    base[vis] = cube[vis]
    fig, ax = S3.canvas(base, H, W, hit | vis); S3.save(fig, name + "_latent_cubes_scene")
    print("rays drawn", len(range(a.ray_stride[0] // 2, 64, a.ray_stride[0])) * len(range(a.ray_stride[1] // 2, 114, a.ray_stride[1])), "| latent cubes", len(idx), "cell", round(c8, 2), "| ray length (runtime) min/max", L.min().round(1), L.max().round(1))


if __name__ == "__main__":
    main()
