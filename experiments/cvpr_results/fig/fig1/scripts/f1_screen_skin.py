"""Fig. 1 v3.5 scene screening: which (scene, start, view) gives a balanced first-observation skin with the 0-20 | 21-50 | 51-70 | 71-100
bins (user request 2026-11-14: Redeemer s3 is seen 98 % by step 20). magician env, light rasterisation, read-only, no model inference.
Per (scene, start): load the mesh once, render the left-panel framing (f1_render_left: focus 'union', fov 35, margin) at every
azimuth x elevation at preview size, first-observation step of every visible ROI pixel with the same test as f1_skin (stored depth
of the executed views t = 0..99, sensor render at t = 100, range 70), bin shares; preview jpg with the 4-colour skin + the path.
Output: work_dirs/cvpr_results/figs/fig1/screen/<scene>_s<k>_el<el>_az<az>.jpg and <scene>_s<k>.json
Usage: f1_screen_skin.py --cases pantheon:1 dunnottar:0 ... [--az 0 45 ...] [--elev 20 35]"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f1_render_left as FL  # noqa: E402
import f1_skin as SK  # noqa: E402
np, torch = FL.np, FL.torch
from pytorch3d.renderer import FoVPerspectiveCameras, look_at_view_transform  # noqa: E402

OUT = os.path.join(FL.REPO, "work_dirs", "cvpr_results", "figs", "fig1", "screen")
PAL4 = np.array([(0x3B, 0x6F, 0xE0), (0x22, 0xB5, 0x73), (0xF5, 0xB7, 0x00), (0xE4, 0x57, 0x2E)], np.float32) / 255
TRAJ = ["#3D4BD8", "#8A3FD6", "#D93E9C", "#F06A3A", "#F2A900"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", required=True, help="scene:start")
    ap.add_argument("--az", type=float, nargs="+", default=[0, 45, 90, 135, 180, 225, 270, 315])
    ap.add_argument("--elev", type=float, nargs="+", default=[20, 35])
    ap.add_argument("--fov", type=float, default=35.0)
    ap.add_argument("--margin", type=float, default=0.85)
    ap.add_argument("--size", type=int, nargs=2, default=[360, 624])
    ap.add_argument("--bins", type=int, nargs="+", default=[0, 21, 51, 71, 101])
    ap.add_argument("--tag", default="", help="suffix for the output names (v4 portrait screening)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    os.makedirs(OUT, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.collections import LineCollection
    cm = LinearSegmentedColormap.from_list("traj", TRAJ)
    edges = np.array(a.bins)
    for case in a.cases:
        scene, k = case.split(":")[0], int(case.split(":")[1])
        params, sj, mesh = FL.load_scene(scene, dev)
        FL.pad_texture(mesh, 0.75)
        Rs, Ts, Cs, cov = FL.trajectory(scene, k)
        lo, hi = 10.0 * np.asarray(sj["scene"]["x_min"]), 10.0 * np.asarray(sj["scene"]["x_max"])
        pts = np.concatenate([Cs, np.stack([lo + 0.25 * (hi - lo), hi - 0.25 * (hi - lo)])])
        blo, bhi = pts.min(0), pts.max(0)
        tgt = 0.5 * (blo + bhi)
        rad = 0.5 * float(np.linalg.norm(bhi - blo))
        dist = a.margin * rad / np.sin(np.deg2rad(a.fov) / 2)
        H, W = a.size
        views, P_all, owner = [], [], []
        lo_t = torch.as_tensor(lo, dtype=torch.float32, device=dev)
        hi_t = torch.as_tensor(hi, dtype=torch.float32, device=dev)
        for el_d in a.elev:
            for az in a.az:
                el, th = np.deg2rad(el_d), np.deg2rad(az)
                eye = tgt + dist * np.array([np.cos(el) * np.cos(th), np.sin(el), np.cos(el) * np.sin(th)])
                R, T = look_at_view_transform(eye=(tuple(eye),), at=(tuple(tgt),), up=((0.0, 1.0, 0.0),), device=dev)
                cam = FoVPerspectiveCameras(R=R, T=T, fov=a.fov, znear=0.5, zfar=4 * dist + 2 * params.zfar, device=dev)
                rgb, hit, world = SK.render_full(mesh, params.ambient_light_intensity, float(sj["camera"]["contrast_factor"]), cam, H, W, dev)
                roi = hit & ((world >= lo_t) & (world <= hi_t)).all(-1)
                txy = cam.transform_points_screen(torch.as_tensor(Cs, dtype=torch.float32, device=dev), image_size=((H, W),))[:, :2].cpu().numpy()
                views.append(dict(el=el_d, az=az, rgb=rgb.cpu().numpy(), hit=hit.cpu().numpy(), roi=roi.cpu().numpy(), txy=txy))
                P_all.append(world[hit]); owner.append(torch.full((int(hit.sum()),), len(views) - 1, device=dev))
        P_all, owner = torch.cat(P_all), torch.cat(owner)
        tf = torch.full((P_all.shape[0],), -1, dtype=torch.long, device=dev)
        rd = SK.run_dir("V3-T0-D1")
        tag = f"V2M_{scene}_s{k}_r0"
        for t in range(101):
            f = os.path.join(rd, "svc", tag, f"svc_{scene}_s{k}_t{t}.npz")
            if os.path.exists(f):
                z = np.load(f)
                zb, mk, Rt, Tt = z["zbuf"], z["mask"], z["R"], z["T"]
            else:
                Rt, Tt = Rs[t], Ts[t]
                zb, mk = SK.sensor_depth(mesh, Rt, Tt, dev)
            s = SK.seen(P_all, zb, mk, Rt, Tt, dev)
            tf = torch.where((tf < 0) & s, torch.full_like(tf, t), tf)
        res = []
        for i, v in enumerate(views):
            t_img = np.full(v["hit"].shape, -2, np.int64)
            t_img[v["hit"]] = tf[owner == i].cpu().numpy()
            vis = t_img[v["roi"]]
            share = [float(((vis >= e0) & (vis < e1)).mean()) for e0, e1 in zip(edges[:-1], edges[1:])]
            never = float((vis == -1).mean())
            roi_px = float(v["roi"].mean())
            in_frame = float(((v["txy"][:, 0] >= 0) & (v["txy"][:, 0] < W) & (v["txy"][:, 1] >= 0) & (v["txy"][:, 1] < H)).mean())
            res.append(dict(el=v["el"], az=v["az"], share=[round(x, 3) for x in share], never=round(never, 3), roi_px=round(roi_px, 3), traj_in_frame=round(in_frame, 2),
                            hist=np.bincount(vis[vis >= 0], minlength=101).tolist(), n_roi=int(vis.size)))
            f_ = v["rgb"]
            lum = (f_ @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
            b = np.clip(np.searchsorted(edges, t_img, side="right") - 1, 0, len(edges) - 2)
            col = np.clip(0.22 * f_ + 0.78 * PAL4[b] * (0.50 + 0.70 * lum), 0, 1)
            img = np.where((v["roi"] & (t_img >= 0))[..., None], col, np.where(v["roi"][..., None], 0.8 + 0.15 * lum, 0.6 * f_ + 0.4))
            img = np.where(v["hit"][..., None], img, 1.0)
            fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
            ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
            seg = np.stack([v["txy"][:-1], v["txy"][1:]], 1)
            ax.add_collection(LineCollection(seg, colors="white", linewidths=2.6))
            ax.add_collection(LineCollection(seg, colors=cm(np.linspace(0, 1, 100)), linewidths=1.4))
            ax.text(6, 16, f"{scene} s{k} el{v['el']:.0f} az{v['az']:.0f} | " + " / ".join(f"{x:.0%}" for x in share) + f" | never {never:.0%} | roi px {roi_px:.0%}",
                    fontsize=7, color="k", bbox=dict(fc="white", ec="none", alpha=0.8))
            fig.savefig(os.path.join(OUT, f"{scene}_s{k}{a.tag}_el{int(v['el']):02d}_az{int(v['az']):03d}.jpg"), dpi=100)
            plt.close(fig)
        json.dump({"scene": scene, "start": k, "bins": a.bins, "official_cov": [round(float(cov[t]), 3) for t in (20, 50, 70, 100)], "views": res},
                  open(os.path.join(OUT, f"{scene}_s{k}{a.tag}.json"), "w"), indent=1)
        best = sorted(res, key=lambda r: abs(r["share"][0] - 0.45) + 0.5 * np.std(r["share"][1:]))[:3]
        print(scene, k, "best", json.dumps(best), flush=True)
        del mesh
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
