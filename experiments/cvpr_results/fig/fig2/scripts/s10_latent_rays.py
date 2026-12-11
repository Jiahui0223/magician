"""Fig. 2, latent panels in the abstract token style (magician env, light rasterisation, read-only).

  latent_tokens : the latent mu_t of the 3D VAE (16 channels, latent resolution = 2 x 2 x 2 cells of the 4x grid) as token cubes,
                  coloured by the first three principal components (cells with observed surface; same PCA as s4_stage2_views.py)
  latent_rays   : INTERMEDIATE panel = latent tokens + the rays of the chosen candidate c_i; the sample points on every drawn ray are
                  coloured by the latent value they pick up (same PCA colours; grey = outside the observed latent support), i.e. what
                  the ray encoder receives: mu_t sampled along the rays of c_i (32 points per ray, every 2nd drawn)
  ray_samples   : the same sampled features laid out as a token matrix (one column per drawn ray, 32 rows = points along the ray)
Data: model/<state>.npz (m1_model_internals.py: mu, valid8, band8, rays of the candidates), tsdf/<state>.npz (grid frame).
Outputs: assets/stage1_abstract/<state>_latent_tokens.png / _latent_rays.png / _ray_samples.png (transparent, cropped)."""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s9_abstract_tsdf as S9  # noqa: E402
np, torch, P, plt, REPO = S9.np, S9.torch, S9.P, S9.plt, S9.REPO
from pytorch3d.renderer import FoVPerspectiveCameras, look_at_view_transform  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

GREY = np.array([0.82, 0.83, 0.86], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="neuschwanstein"); ap.add_argument("--start", type=int, default=1); ap.add_argument("--t", type=int, default=4)
    ap.add_argument("--az", type=float, default=215.0); ap.add_argument("--dist", type=float, default=1.9); ap.add_argument("--elev", type=float, default=0.45)
    ap.add_argument("--size", type=int, nargs=2, default=[2160, 3840])
    ap.add_argument("--ray_stride", type=int, nargs=2, default=[21, 28])
    a = ap.parse_args()
    dev = torch.device("cuda")
    H, W = a.size
    st = f"{a.scene}_s{a.start}_t{a.t}"
    name = os.path.join(os.path.dirname(HERE), "assets", "stage1_abstract", st)
    params = S9.RP.load_params(os.path.join(P.MAGICIAN_CLEAN_ROOT, "configs", "macarons", "macarons_default_training_config.json"))
    sj = json.load(open(os.path.join(P.scene_dir(a.scene), "settings.json")))
    lo, hi = 10.0 * np.asarray(sj["scene"]["x_min"], np.float64), 10.0 * np.asarray(sj["scene"]["x_max"], np.float64)
    g = np.load(os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "tsdf", f"{st}.npz"))
    zm = np.load(os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "model", f"{st}.npz"))
    rec = np.load(os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "g3", "closed_loop", "outdoor", "V3-T0-D1", "V2M", "svc",
                               f"V2M_{a.scene}_s{a.start}_r0", f"svc_{a.scene}_s{a.start}_t{a.t}.npz"))
    cc = np.asarray(rec["cam_center"], np.float64)
    c, ext = 0.5 * (lo + hi), hi - lo
    d = a.dist * max(0.5 * float(np.linalg.norm(ext[[0, 2]])), 0.9 * float(ext[1]))
    az = np.deg2rad(a.az)
    eye = np.array([c[0] + d * np.cos(az), c[1] + a.elev * d, c[2] + d * np.sin(az)])
    R, T = look_at_view_transform(eye=(tuple(map(float, eye)),), at=(tuple(map(float, 0.75 * c + 0.25 * cc)),), up=((0.0, 1.0, 0.0),), device=dev)
    cam = FoVPerspectiveCameras(R=R, T=T, zfar=params.zfar, device=dev)
    proj = lambda p: cam.transform_points_screen(torch.as_tensor(np.asarray(p, np.float64), dtype=torch.float32, device=dev), image_size=((H, W),))[:, :2].cpu().numpy()  # noqa: E731

    # ---------------- PCA colours of the latent (fitted on the cells with observed surface, as s4_stage2_views.py)
    mu, sup, val = zm["mu"], zm["band8"] > 0, zm["valid8"] > 0
    x = mu[:, sup].T
    mean = x.mean(0)
    _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
    y = (x - mean) @ vt[:3].T
    plo, phi = np.percentile(y, 2, 0), np.percentile(y, 98, 0)
    pca = lambda f: (0.15 + 0.85 * np.clip(((f - mean) @ vt[:3].T - plo) / np.maximum(phi - plo, 1e-9), 0, 1)).astype(np.float32)  # noqa: E731
    idx = np.argwhere(sup)
    cols = pca(x)
    c8 = 2.0 * float(g["cell_runtime"])
    zc, sc, ci, oc = S9.raster_tokens(S9.cell_centres(g, idx, 2), c8, cam, H, W, dev, gap=0.86, edge=0.06)
    img, m = S9.paint(zc, sc, ci, oc, cols)
    S9.save_crop(img, m, name + "_latent_tokens.png")

    # ---------------- rays of c_i through the latent: sample points coloured by the latent value they pick up
    p, kM, n = int(zm["pick"]), float(zm["k_M"]), int(zm["n_points"])
    o, dirs, L = zm["o_runtime"][p], zm["d_runtime"][p].reshape(64, 114, 3), (zm["tcap"][p] * kM).reshape(64, 114)
    shape = np.asarray(mu.shape[1:])

    def sample(pts):
        """runtime points [M, 3] -> colours [M, 3], valid [M] (nearest latent cell; valid = inside the grid and observed latent support)."""
        ijk = np.stack([np.floor((pts[:, 0] - g["bmin_y"][0]) / c8), np.floor((g["bmax_y"][2] - pts[:, 2]) / c8), np.floor((pts[:, 1] - g["bmin_y"][1]) / c8)], 1).astype(int)
        inside = ((ijk >= 0) & (ijk < shape[None])).all(1)
        ok = np.zeros(len(pts), bool)
        colr = np.tile(GREY, (len(pts), 1))
        q = ijk[inside]
        good = val[q[:, 0], q[:, 1], q[:, 2]] & (sup[q[:, 0], q[:, 1], q[:, 2]] | (zm["free8"][q[:, 0], q[:, 1], q[:, 2]] > 0))
        ii = np.flatnonzero(inside)[good]
        ok[ii] = True
        colr[ii] = pca(mu[:, q[good, 0], q[good, 1], q[good, 2]].T)
        return colr, ok

    fig = plt.figure(figsize=(W / 200, H / 200), dpi=200)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off"); ax.patch.set_alpha(0.0)
    op = proj(o[None])[0]
    columns = []
    for v in range(a.ray_stride[0] // 2, 64, a.ray_stride[0]):
        for u in range(a.ray_stride[1] // 2, 114, a.ray_stride[1]):
            ts = (np.arange(n) + 0.5) / n * L[v, u]
            pts = o[None] + dirs[v, u][None] * ts[:, None]
            colr, ok = sample(pts)
            columns.append((colr, ok))
            q = proj(np.concatenate([o[None], pts, (o + dirs[v, u] * L[v, u])[None]]))
            ax.plot(q[[0, -1], 0], q[[0, -1], 1], color=S9.C_PICK, lw=2.6, alpha=0.85, zorder=6)
            for k in range(1, n, 4):
                ax.plot(*q[1 + k], "s", color=tuple(colr[k]), mec="#333333" if ok[k] else "#aaaaaa", mew=1.6, ms=24 if ok[k] else 11, zorder=7 + int(ok[k]))
    fp = proj(S9.frustum_world(zm["legal_R"][p], zm["legal_T"][p], 9.0))
    ax.add_patch(Polygon(fp[1:], closed=True, fc=S9.C_PICK, ec="none", alpha=0.35, zorder=9))
    for i in range(1, 5):
        ax.plot([fp[0, 0], fp[i, 0]], [fp[0, 1], fp[i, 1]], color=S9.C_PICK, lw=2.4, zorder=10)
        ax.plot([fp[i, 0], fp[i % 4 + 1, 0]], [fp[i, 1], fp[i % 4 + 1, 1]], color=S9.C_PICK, lw=2.4, zorder=10)
    tmp = name + "_ov.png"
    fig.savefig(tmp, transparent=True); plt.close(fig)
    faded = np.where(m[..., None], 0.6 * img + 0.4, img)                    # latent tokens faded, so that the sampled points stand out
    S9.save_crop(faded, m, name + "_latent_rays.png", overlay=Image.open(tmp).convert("RGBA").resize((W, H)))
    os.remove(tmp)

    # ---------------- the sampled features as a token matrix (columns = rays, rows = the 32 points along each ray, near to far)
    nr = len(columns)
    fig = plt.figure(figsize=(nr * 0.16 + 0.1, n * 0.16 + 0.1), dpi=300)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-0.1, nr + 0.1); ax.set_ylim(n + 0.1, -0.1); ax.axis("off")
    for j, (colr, ok) in enumerate(columns):
        for k in range(n):
            ax.add_patch(Rectangle((j + 0.08, k + 0.08), 0.84, 0.84, fc=tuple(colr[k]) if ok[k] else tuple(GREY * 1.08), ec="#444444" if ok[k] else "#bbbbbb", lw=0.4))
    fig.savefig(name + "_ray_samples.png", transparent=True); plt.close(fig)
    share = np.mean([ok.mean() for _, ok in columns])
    print(st, "| latent tokens", len(idx), "| rays drawn", nr, "| share of sample points inside the observed latent support", round(float(share), 3))


if __name__ == "__main__":
    main()
