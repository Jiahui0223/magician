"""Fig. 1 V4.8 view search (user 2026-11-15: Dunnottar / Alhambra tiles are too blue; find views with a mix of first-seen colours).
For a grid of figure cameras (azimuth x elevation x margin x target shift, same camera model as f1_render_left: target = focus box
centre + shift, distance = margin * rad / sin(fov / 2), fov 35), render the scene at a small size and compute the first-seen step of
every visible surface pixel exactly as f1_skin (same svc records, same shadow-map test `seen`, t = 100 from the pose table), then the
share of visible ROI pixels per first-seen colour bin (0-20 / 21-50 / 51-70 / 71-100), the never-seen share, and the share of the
executed camera positions inside the frame. The mesh and the 101 executed views are loaded ONCE for the whole grid.
magician env, light rasterisation, read-only, no model inference.
Output: work_dirs/cvpr_results/figs/fig1/search/<scene>_s<k>_<tag>.npz (per view: rgb, hit, roi, tfirst at the small size) + .csv."""
import argparse, csv, itertools, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f1_render_left as FL  # noqa: E402
import f1_skin as SK  # noqa: E402
np, torch = FL.np, FL.torch
from pytorch3d.renderer import FoVPerspectiveCameras, look_at_view_transform  # noqa: E402

OUT = os.path.join(FL.REPO, "work_dirs", "cvpr_results", "figs", "fig1", "search")
EDGES = (0, 21, 51, 71, 101)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--method", default="V3-T0-D1")
    ap.add_argument("--focus", default="union", choices=("union", "traj", "scene"))
    ap.add_argument("--crop", type=float, default=0.0)
    ap.add_argument("--crop_floor", type=float, default=None)
    ap.add_argument("--size", type=int, nargs=2, required=True, help="H W (small; same aspect as the tile)")
    ap.add_argument("--az", type=float, nargs="+", required=True)
    ap.add_argument("--el", type=float, nargs="+", required=True)
    ap.add_argument("--margin", type=float, nargs="+", required=True)
    ap.add_argument("--shift", nargs="+", default=["0,0,0"], help="target offsets x,y,z (scene units)")
    ap.add_argument("--fov", type=float, default=35.0)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    os.makedirs(OUT, exist_ok=True)
    params, sj, mesh = FL.load_scene(a.scene, dev)
    FL.pad_texture(mesh, 0.75)
    mesh_fig = FL.crop_mesh(mesh, sj, a.crop, 0, a.crop_floor)[0] if a.crop > 0 else mesh
    Rs, Ts, Cs, cov = FL.trajectory(a.scene, a.start)
    lo, hi = 10.0 * np.asarray(sj["scene"]["x_min"]), 10.0 * np.asarray(sj["scene"]["x_max"])
    pts = {"traj": Cs, "scene": np.stack([lo, hi])}.get(a.focus, None)
    if pts is None:
        pts = np.concatenate([Cs, np.stack([lo + 0.25 * (hi - lo), hi - 0.25 * (hi - lo)])])
    blo, bhi = pts.min(0), pts.max(0)
    centre, rad = 0.5 * (blo + bhi), 0.5 * float(np.linalg.norm(bhi - blo))
    # the 101 executed views (as f1_skin): stored svc depth for t < 100, sensor render at the pose table for t = 100
    rd = SK.run_dir(a.method)
    tag = f"{'V2M' if a.method != 'MAG-B' else 'MAG-B'}_{a.scene}_s{a.start}_r0"
    ep = json.load(open(os.path.join(rd, "episodes", f"ep_{tag}.json")))
    keys = [json.loads(x) if isinstance(x, str) else x for x in ep["executed_keys"]]
    pt = np.load(os.path.join(FL.REPO, "work_dirs", "exp6_v3", "H", "pose_tables", f"{a.scene}.npz"))
    lut = {tuple(int(x) for x in r): j for j, r in enumerate(pt["idx"])}
    obs = []
    for t in range(len(keys)):
        f = os.path.join(rd, "svc", tag, f"svc_{a.scene}_s{a.start}_t{t}.npz")
        if os.path.exists(f):
            z = np.load(f)
            obs.append((z["zbuf"], z["mask"], z["R"], z["T"]))
        else:
            j = lut[tuple(int(x) for x in keys[t])]
            zb, mk = SK.sensor_depth(mesh, pt["R"][j], pt["T"][j], dev)
            obs.append((zb, mk, pt["R"][j], pt["T"][j]))
    H, W = a.size
    lo_t, hi_t = (torch.as_tensor(v, dtype=torch.float32, device=dev) for v in (lo, hi))
    rows, store = [], {}
    shifts = [np.array([float(v) for v in s.split(",")]) for s in a.shift]
    for i, (az, el, mg, sh) in enumerate(itertools.product(a.az, a.el, a.margin, shifts)):
        tgt = centre + sh
        dist = mg * rad / np.sin(np.deg2rad(a.fov) / 2)
        e, th = np.deg2rad(el), np.deg2rad(az)
        eye = tgt + dist * np.array([np.cos(e) * np.cos(th), np.sin(e), np.cos(e) * np.sin(th)])
        R, T = look_at_view_transform(eye=(tuple(eye),), at=(tuple(tgt),), up=((0.0, 1.0, 0.0),), device=dev)
        cam = FoVPerspectiveCameras(R=R, T=T, fov=a.fov, znear=0.5, zfar=4 * dist + 2 * params.zfar, device=dev)
        rgb, hit, world = SK.render_full(mesh_fig, params.ambient_light_intensity, float(sj["camera"]["contrast_factor"]), cam, H, W, dev)
        p = world[hit]
        tfirst = torch.full((p.shape[0],), -1, dtype=torch.long, device=dev)
        for t, (zb, mk, Rt, Tt) in enumerate(obs):
            s = SK.seen(p, zb, mk, Rt, Tt, dev)
            tfirst = torch.where((tfirst < 0) & s, torch.full_like(tfirst, t), tfirst)
        tf = torch.full(hit.shape, -2, dtype=torch.long, device=dev)
        tf[hit] = tfirst
        roi = hit & ((world >= lo_t) & (world <= hi_t)).all(-1)
        vis = tf[roi].cpu().numpy()
        shares = [float(((vis >= e0) & (vis < e1)).mean()) if vis.size else 0.0 for e0, e1 in zip(EDGES[:-1], EDGES[1:])]
        cs = cam.transform_points_screen(torch.as_tensor(Cs, dtype=torch.float32, device=dev), image_size=((H, W),))[:, :2].cpu().numpy()
        cz = cam.get_world_to_view_transform().transform_points(torch.as_tensor(Cs, dtype=torch.float32, device=dev))[:, 2].cpu().numpy()
        inframe = float(((cs[:, 0] >= 0) & (cs[:, 0] < W) & (cs[:, 1] >= 0) & (cs[:, 1] < H) & (cz > 0)).mean())
        name = f"az{az:05.1f}_el{el:04.1f}_m{mg:.2f}_s{'_'.join(f'{v:g}' for v in sh)}"
        row = {"name": name, "az": az, "el": el, "margin": mg, "shift": " ".join(f"{v:g}" for v in sh), "dist": round(float(dist), 2),
               "blue": round(shares[0], 3), "green": round(shares[1], 3), "yellow": round(shares[2], 3), "red": round(shares[3], 3),
               "never": round(float((vis == -1).mean()) if vis.size else 0.0, 3), "roi_px_share": round(float(roi.float().mean()), 3),
               "mesh_px_share": round(float(hit.float().mean()), 3), "traj_in_frame": round(inframe, 3)}
        rows.append(row)
        store[f"rgb_{i}"] = (rgb.cpu().numpy() * 255).round().astype(np.uint8)
        store[f"hit_{i}"] = hit.cpu().numpy()
        store[f"roi_{i}"] = roi.cpu().numpy()
        store[f"tf_{i}"] = tf.cpu().numpy().astype(np.int16)
        print(i, json.dumps(row), flush=True)
    base = os.path.join(OUT, f"{a.scene}_s{a.start}_{a.tag}")
    np.savez_compressed(base + ".npz", rows=json.dumps(rows), meta=json.dumps(vars(a)), centre=centre, rad=rad, **store)
    with open(base + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", base, len(rows), "views", flush=True)


if __name__ == "__main__":
    main()
