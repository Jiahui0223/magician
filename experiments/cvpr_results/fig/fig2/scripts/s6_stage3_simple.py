"""Fig. 2, Stage 3 in a SIMPLIFIED, high-contrast style for small print sizes (magician env, light rasterisation, read-only).

No texture: the scene is a flat pale silhouette, the observed map a pale purple, and the predicted new coverage is drawn as large bright
cubes (the planner's novel points of the K samples binned into `--cell` runtime units; colour strength = share of the K samples that
predict the cell). All tiles share one tight crop around the region where the predictions fall; cameras are drawn large.
Data = exact planner replay (m3_planner_replay.py). Outputs: assets/stage3/<state>_simple_c<m>.png, _simple_twostep.png, _simple_updated.png (real outcome), _simple_scores.png"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s1_scene_thumbs as S1  # noqa: E402
import s2_stage1_map as S2  # noqa: E402
import s3_stage1_panels as S3  # noqa: E402
import s4_stage2_views as S4  # noqa: E402
np, torch, REPO, plt = S1.np, S1.torch, S1.REPO, S3.plt
from PIL import Image  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

C_SECOND = "#ff8c00"
C_REAL = "#12a150"                                       # surface really added after executing the view


def cells(P_list, cell):
    """novel points of the K samples -> (cell centres [N, 3], share of samples predicting the cell [N])."""
    keys = {}
    for k, P in enumerate(P_list):
        if len(P):
            for c in set(map(tuple, np.floor(P[:, :3] / cell).astype(np.int64))):
                keys.setdefault(c, set()).add(k)
    if not keys:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
    idx = np.asarray(list(keys))
    return ((idx + 0.5) * cell).astype(np.float32), np.asarray([len(keys[tuple(i)]) for i in idx], np.float32) / len(P_list)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="neuschwanstein"); ap.add_argument("--start", type=int, default=4); ap.add_argument("--t", type=int, default=18)
    ap.add_argument("--az", type=float, default=215.0); ap.add_argument("--dist", type=float, default=1.9); ap.add_argument("--elev", type=float, default=0.45)
    ap.add_argument("--size", type=int, nargs=2, default=[2160, 3840]); ap.add_argument("--cell", type=float, default=3.0); ap.add_argument("--aspect", type=float, default=1.25)
    a = ap.parse_args()
    dev = torch.device("cuda")
    H, W = a.size
    st = f"{a.scene}_s{a.start}_t{a.t}"
    out = os.path.join(os.path.dirname(HERE), "assets", "stage3", st)
    M = os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2")
    params, sj, mesh, lo, hi = S1.load(a.scene, dev)
    rec = S2.svc(a.scene, a.start, a.t)
    g = np.load(os.path.join(M, "tsdf", f"{st}.npz"))
    z = np.load(os.path.join(M, "model", f"{st}_replay.npz"))
    cc = np.asarray(rec["cam_center"], np.float64)
    c, ext = 0.5 * (lo + hi), hi - lo
    d = a.dist * max(0.5 * float(np.linalg.norm(ext[[0, 2]])), 0.9 * float(ext[1]))
    az = np.deg2rad(a.az)
    eye = np.array([c[0] + d * np.cos(az), c[1] + a.elev * d, c[2] + d * np.sin(az)])
    rgb, hit, zs, cam, proj, world = S3.view_of(mesh, params, float(sj["camera"]["contrast_factor"]), eye, 0.75 * c + 0.25 * cc, H, W, dev)
    # flat base: pale scene silhouette (a little shading kept) + pale purple observed map
    lum = (rgb.astype(np.float32) / 255) @ np.array([0.299, 0.587, 0.114], np.float32)
    base = np.where(hit[..., None], (0.86 + 0.10 * lum)[..., None] * np.ones(3, np.float32), 1.0).astype(np.float32)
    cs = float(g["cell_runtime"])
    zo, so = S3.raster_cubes(S3.cell_centres(g, np.argwhere(g["band"] > 0)), cs * 0.95, cam, H, W, dev)
    mo = np.isfinite(zo) & (zo < zs + 1.5 * cs)
    base[mo] = (0.80 + 0.20 * so[mo])[:, None] * np.array([0.80, 0.72, 0.93], np.float32)[None]
    mask0 = hit | mo
    K = 4
    n = len(z["scores_logged"])
    p = int(z["pick"])
    sets = {m: cells([z[f"novel_{m}_{q}"] for q in range(K)], a.cell) for m in range(n)}
    set2 = cells([z[f"novel2_{p}_{q}"] for q in range(K)], a.cell)
    # one crop for all tiles: predictions of every candidate + the cameras
    pts = np.concatenate([v[0] for v in sets.values() if len(v[0])] + ([set2[0]] if len(set2[0]) else []) + [z["legal_center"], cc[None], z[f"c2_C_{p}"][None]])
    s = proj(pts)
    x0, x1, y0, y1 = s[:, 0].min(), s[:, 0].max(), s[:, 1].min(), s[:, 1].max()
    cx, cy, w = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, (y1 - y0) * a.aspect) * 1.28
    w = max(w, 700.0)
    box = [int(np.clip(cx - w / 2, 0, W - w)), int(np.clip(cy - w / a.aspect / 2, 0, H - w / a.aspect))]
    box += [box[0] + int(w), box[1] + int(w / a.aspect)]
    fs = 0.035 * w / (W / (2 * d))                                   # frustum size that stays readable in the crop (runtime units, approx.)
    fs = float(np.clip(w / W * d * 0.16, 4.0, 14.0))
    lw = 2.2 * w / 1200.0 * 1.6

    def layer(img, mask, cen, share, colour):
        if not len(cen):
            return
        zc, sh, ci = S4.raster_cubes_idx(cen, a.cell * 0.9, cam, H, W, dev)
        mk = np.isfinite(zc)
        col = np.asarray(to_rgb(colour), np.float32)
        tint = (0.62 + 0.38 * share[ci[mk]])[:, None]                 # predicted by 1 of K samples = pale, by all K = full colour
        img[mk] = (0.72 + 0.28 * sh[mk])[:, None] * (tint * col[None] + (1 - tint))
        mask |= mk

    def finish(img, mask, cams, name):
        fig, ax = S3.canvas(img, H, W, mask)
        S3.draw_frustum(ax, proj, rec["R"], rec["T"], fs, S3.C_CUR, lw=lw * 0.8, alpha=0.2, z=8)
        for R_, T_, col in cams:
            S3.draw_frustum(ax, proj, R_, T_, fs * 1.15, col, lw=lw, alpha=0.35, z=9)
        fig.savefig(out + name + "_full.png", transparent=True); plt.close(fig)
        Image.open(out + name + "_full.png").crop(box).save(out + name + ".png")
        os.remove(out + name + "_full.png")

    for m in range(n):
        img, mask = base.copy(), mask0.copy()
        col = S3.C_PICK if m == p else C_SECOND
        layer(img, mask, *sets[m], col)
        finish(img, mask, [(z["legal_R"][m], z["legal_T"][m], col)], f"_simple_c{m}")
    img, mask = base.copy(), mask0.copy()
    layer(img, mask, *set2, C_SECOND); layer(img, mask, *sets[p], S3.C_PICK)
    finish(img, mask, [(z[f"c2_R_{p}"], z[f"c2_T_{p}"], C_SECOND), (z["legal_R"][p], z["legal_T"][p], S3.C_PICK)], "_simple_twostep")
    # outcome of executing c_i, measured like the prediction: surface points of the REAL depth of the executed view (in range, inside
    # the scene box) that are farther than the coverage tolerance (1.0) from everything observed before -> same cells, same crop
    from scipy.spatial import cKDTree
    nxt = S2.svc(a.scene, a.start, a.t + 1)
    Rn, Tn = torch.as_tensor(nxt["R"][None], dtype=torch.float32, device=dev), torch.as_tensor(nxt["T"][None], dtype=torch.float32, device=dev)
    _, wn, hn_, camn = S1.render(mesh, params, 1.0, Rn, Tn, *np.asarray(nxt["zbuf"]).shape, dev)
    okn = hn_ & np.asarray(nxt["mask"], bool) & (np.asarray(nxt["zbuf"]) < 70.0)
    pn = wn[okn].astype(np.float64)
    pn = pn[((pn >= lo[None]) & (pn <= hi[None])).all(1)]
    dist, _ = cKDTree(z["obs_points"].astype(np.float64)).query(pn, k=1, distance_upper_bound=1.0)
    real_new = pn[~np.isfinite(dist)].astype(np.float32)
    img, mask = base.copy(), mask0.copy()
    cen_r, sh_r = cells([np.concatenate([real_new, np.zeros((len(real_new), 2), np.float32)], 1)], a.cell)
    layer(img, mask, cen_r, sh_r, C_REAL)
    pk = {tuple(c) for c in np.floor(sets[p][0] / a.cell).astype(int)}; rk = {tuple(c) for c in np.floor(cen_r / a.cell).astype(int)}
    print("real new cells", len(rk), "| predicted cells of the pick (any of K)", len(pk), "| overlap", len(pk & rk), "| share of real new cells that were predicted", round(len(pk & rk) / max(len(rk), 1), 3),
          "| share of predicted cells that became real", round(len(pk & rk) / max(len(pk), 1), 3))
    fig, ax = S3.canvas(img, H, W, mask)
    S3.draw_frustum(ax, proj, nxt["R"], nxt["T"], fs * 1.15, S3.C_CUR, lw=lw, alpha=0.35, z=9)
    fig.savefig(out + "_simple_updated_full.png", transparent=True); plt.close(fig)
    Image.open(out + "_simple_updated_full.png").crop(box).save(out + "_simple_updated.png"); os.remove(out + "_simple_updated_full.png")
    # score bars (the planner's logged two-step value of every candidate)
    sc = z["scores_logged"]; o = np.argsort(-sc)
    fig = plt.figure(figsize=(2.4, 1.5), dpi=400); ax = fig.add_axes([0.04, 0.2, 0.92, 0.76])
    ax.bar(range(n), sc[o], color=[S3.C_PICK if i == p else "#f0b36b" for i in o], width=0.72)
    ax.set_xticks([]); ax.set_yticks([]); [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]
    ax.set_xlabel("candidates (sorted)", fontsize=7, labelpad=2)
    fig.savefig(out + "_simple_scores.png", transparent=True); plt.close(fig)
    print("crop", box, "px | cells per candidate (ranked):", [(int(i), len(sets[int(i)][0])) for i in o], "| second step cells", len(set2[0]), "| frustum", round(fs, 1))


if __name__ == "__main__":
    main()
