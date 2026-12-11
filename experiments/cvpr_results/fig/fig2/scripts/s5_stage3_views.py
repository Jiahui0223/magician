"""Fig. 2, Stage 3 views in the SAME viewpoint as Stages 1 / 2 (magician env, light rasterisation, read-only).
Data = the exact planner replay of m3_planner_replay.py (scores bitwise equal to the closed-loop log).

  cov_c<m>   : predicted new coverage of candidate m = the novel points the planner counted for sample 0 (predicted first hits farther
               than the coverage tolerance from everything observed so far), over the scene + purple partial TSDF
  twostep    : the chosen candidate c_i (magenta) and its best second-step pose (orange): union of their novel points
  updated    : the map after executing c_i and fusing the REAL depth (P_{t+1}); cells added by the new view are highlighted
Outputs: assets/stage3/<scene>_s<k>_t<t>_*.png"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s1_scene_thumbs as S1  # noqa: E402
import s2_stage1_map as S2  # noqa: E402
import s3_stage1_panels as S3  # noqa: E402
np, torch, REPO, plt = S1.np, S1.torch, S1.REPO, S3.plt
C_SECOND, C_NEW = "#ff8c00", np.array([1.0, 0.78, 0.10], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="neuschwanstein"); ap.add_argument("--start", type=int, default=1); ap.add_argument("--t", type=int, default=4)
    ap.add_argument("--az", type=float, default=215.0); ap.add_argument("--dist", type=float, default=1.9); ap.add_argument("--elev", type=float, default=0.45)
    ap.add_argument("--size", type=int, nargs=2, default=[2160, 3840]); ap.add_argument("--sample", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda")
    H, W = a.size
    out = os.path.join(os.path.dirname(HERE), "assets", "stage3")
    os.makedirs(out, exist_ok=True)
    name = os.path.join(out, f"{a.scene}_s{a.start}_t{a.t}")
    M = os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2")
    params, sj, mesh, lo, hi = S1.load(a.scene, dev)
    rec = S2.svc(a.scene, a.start, a.t)
    g = np.load(os.path.join(M, "tsdf", f"{a.scene}_s{a.start}_t{a.t}.npz"))
    g1 = np.load(os.path.join(M, "tsdf", f"{a.scene}_s{a.start}_t{a.t + 1}.npz"))
    z = np.load(os.path.join(M, "model", f"{a.scene}_s{a.start}_t{a.t}_replay.npz"))
    cc = np.asarray(rec["cam_center"], np.float64)
    c, ext = 0.5 * (lo + hi), hi - lo
    d = a.dist * max(0.5 * float(np.linalg.norm(ext[[0, 2]])), 0.9 * float(ext[1]))
    az = np.deg2rad(a.az)
    eye = np.array([c[0] + d * np.cos(az), c[1] + a.elev * d, c[2] + d * np.sin(az)])
    rgb, hit, zs, cam, proj, world = S3.view_of(mesh, params, float(sj["camera"]["contrast_factor"]), eye, 0.75 * c + 0.25 * cc, H, W, dev)
    base, m = S3.tsdf_layers(rgb.astype(np.float32) / 255, hit, zs, g, cam, H, W, dev, False)
    base = np.where(m[..., None], 0.55 * base + 0.45, base).astype(np.float32)          # faded, so that the predicted points stand out
    p, q = int(z["pick"]), a.sample
    order = np.argsort(-z["scores_logged"])

    def pts(ax, P, col, ms=2.4):
        if len(P):
            s = proj(P[:, :3])
            ax.plot(s[:, 0], s[:, 1], "o", color=col, ms=ms, mew=0, alpha=0.9, zorder=6)

    for mm in range(len(z["scores_logged"])):
        fig, ax = S3.canvas(base, H, W, m)
        col = S3.C_PICK if mm == p else S3.C_CAND
        pts(ax, z[f"novel_{mm}_{q}"], col)
        S3.draw_frustum(ax, proj, rec["R"], rec["T"], 5.0, S3.C_CUR, lw=1.4, alpha=0.25, z=8)
        S3.draw_frustum(ax, proj, z["legal_R"][mm], z["legal_T"][mm], 6.0, col, lw=2.2, alpha=0.35, z=9)
        S3.save(fig, name + f"_cov_c{mm}")
    fig, ax = S3.canvas(base, H, W, m)
    pts(ax, z[f"novel2_{p}_{q}"], C_SECOND); pts(ax, z[f"novel_{p}_{q}"], S3.C_PICK)
    c1, c2 = proj(z["legal_center"][p][None])[0], proj(z[f"c2_C_{p}"][None])[0]
    ax.plot([c1[0], c2[0]], [c1[1], c2[1]], ls=(0, (3, 2)), color=C_SECOND, lw=1.4, zorder=8)
    S3.draw_frustum(ax, proj, z[f"c2_R_{p}"], z[f"c2_T_{p}"], 6.0, C_SECOND, lw=2.2, alpha=0.35, z=9)
    S3.draw_frustum(ax, proj, z["legal_R"][p], z["legal_T"][p], 6.0, S3.C_PICK, lw=2.2, alpha=0.35, z=10)
    S3.save(fig, name + "_twostep")
    # updated map P_{t+1}: cells of the 4x grid that became surface band with the new real view
    old, new = g["band"] > 0, (g1["band"] > 0) & ~(g["band"] > 0)
    cs = float(g["cell_runtime"])
    img = np.where(hit[..., None], rgb.astype(np.float32) / 255, 1.0).astype(np.float32)
    zo, so = S3.raster_cubes(S3.cell_centres(g, np.argwhere(old)), cs * 0.92, cam, H, W, dev)
    zn, sn = S3.raster_cubes(S3.cell_centres(g, np.argwhere(new)), cs * 0.92, cam, H, W, dev)
    mo = np.isfinite(zo) & (zo < zs + 1.5 * cs)
    mn = np.isfinite(zn) & (zn < zs + 1.5 * cs) & (zn <= np.where(mo, zo, np.inf))
    img[mo] = so[mo][:, None] * S3.COL_BAND[None]
    img[mn] = sn[mn][:, None] * C_NEW[None]
    fig, ax = S3.canvas(img, H, W, hit | mo | mn)
    nxt = S2.svc(a.scene, a.start, a.t + 1)
    cen = proj(np.stack([S2.svc(a.scene, a.start, i)["cam_center"] for i in range(a.t + 2)]))
    ax.plot(cen[:, 0], cen[:, 1], "-o", color=S3.C_CUR, lw=1.4, ms=3, zorder=8)
    S3.draw_frustum(ax, proj, nxt["R"], nxt["T"], 6.0, S3.C_CUR, lw=2.2, alpha=0.35, z=9)
    S3.save(fig, name + "_updated")
    print("ranking (logged D1 score):", [(int(i), round(float(z["scores_logged"][i]))) for i in order], "| pick", p, "| new band cells", int(new.sum()), "old", int(old.sum()),
          "| novel points pick / best c2:", len(z[f"novel_{p}_{q}"]), len(z[f"novel2_{p}_{q}"]))


if __name__ == "__main__":
    main()
