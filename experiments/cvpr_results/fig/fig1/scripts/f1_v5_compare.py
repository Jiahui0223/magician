"""Fig. 1 teaser V5 (user 2026-11-16: merge Fig. 6 into the teaser): MAGICIAN vs Ours, surface observed after N steps, same figure
camera for both methods. For a grid of figure cameras around the target of an existing left-tile render (same target, same distance,
other azimuth / elevation), render the scene and compute, for EACH method, the first-seen step of every visible surface pixel exactly as
f1_skin (same svc records of the Table 1 episodes, same shadow-map test `seen`, t = 100 from the pose table). Then per view
  one_only = visible ROI pixels seen by step N by exactly one of the two methods (the Fig. 6 view rule: symmetric, does not favour
             either method), ours_only, mag_only, and the share of visible ROI pixels seen by step N per method.
The mesh and the 2 x 101 executed views are loaded once. magician env, light rasterisation, read-only, no model inference.
Output: work_dirs/cvpr_results/figs/fig1/compare/<scene>_s<k>_<tag>.{npz,csv} (per view: rgb, hit, roi, tf_ours, tf_mag; ss x size).
Usage: f1_v5_compare.py --left redeemer_s0_v43c_az075 --az 0 45 ... --el 15 35 --size 393 182 --tag search
       f1_v5_compare.py --scene neuschwanstein --start 3 --margin 0.8 --az 90 --el 50 --size 300 540 --tag search
Azimuth convention = f1_render_left (eye dir cos(el)cos(az), sin(el), cos(el)sin(az)); Fig. 6 azimuth A = f1 azimuth 90 - A."""
import argparse, csv, itertools, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f1_render_left as FL  # noqa: E402
import f1_skin as SK  # noqa: E402
np, torch = FL.np, FL.torch
from pytorch3d.renderer import FoVPerspectiveCameras, look_at_view_transform  # noqa: E402

OUT = os.path.join(FL.REPO, "work_dirs", "cvpr_results", "figs", "fig1", "compare")
METHODS = {"ours": "V3-T0-D1", "mag": "MAG-B"}


MAG_ALT = os.path.join(FL.REPO, "work_dirs", "exp5_future_view", "task2", "eval", "outdoor", "closed_loop", "MAG-B")   # Table 1 MAG-B records of
#   the Test-3 scenes (same source as the Fig. 6 v4 mask manifest, f6v4_masks_manifest.csv)


def observations(scene, k, method, mesh, dev):
    rd = SK.run_dir(method)
    tag = f"{'V2M' if method != 'MAG-B' else 'MAG-B'}_{scene}_s{k}_r0"
    if method == "MAG-B" and not os.path.exists(os.path.join(rd, "episodes", f"ep_{tag}.json")):
        rd = MAG_ALT
    ep = json.load(open(os.path.join(rd, "episodes", f"ep_{tag}.json")))
    keys = [json.loads(x) if isinstance(x, str) else x for x in ep["executed_keys"]]
    pt = np.load(os.path.join(FL.REPO, "work_dirs", "exp6_v3", "H", "pose_tables", f"{scene}.npz"))
    lut = {tuple(int(x) for x in r): j for j, r in enumerate(pt["idx"])}
    obs = []
    for t in range(len(keys)):
        f = os.path.join(rd, "svc", tag, f"svc_{scene}_s{k}_t{t}.npz")
        if os.path.exists(f):
            z = np.load(f)
            obs.append((z["zbuf"], z["mask"], z["R"], z["T"]))
        else:
            j = lut[tuple(int(x) for x in keys[t])]
            zb, mk = SK.sensor_depth(mesh, pt["R"][j], pt["T"][j], dev)
            obs.append((zb, mk, pt["R"][j], pt["T"][j]))
    return obs, np.asarray(ep["coverage"], np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", default=None, help="left-tile render whose target / distance / fov are reused")
    ap.add_argument("--scene", default=None, help="without --left: target = evaluation box centre, distance = margin * rad / sin(fov / 2)")
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--margin", type=float, default=0.8)
    ap.add_argument("--fov", type=float, default=35.0)
    ap.add_argument("--shift", type=float, nargs=3, default=[0.0, 0.0, 0.0], help="without --left: target offset (scene units)")
    ap.add_argument("--az", type=float, nargs="+", required=True)
    ap.add_argument("--el", type=float, nargs="+", required=True)
    ap.add_argument("--dist_scale", type=float, nargs="+", default=[1.0])
    ap.add_argument("--size", type=int, nargs=2, required=True, help="H W")
    ap.add_argument("--ss", type=int, default=1)
    ap.add_argument("--step", type=int, default=20)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    os.makedirs(OUT, exist_ok=True)
    if a.left:
        L0 = np.load(os.path.join(FL.OUT, a.left + ".npz"))
        m0 = json.loads(str(L0["meta"]))
        scene, k = m0["scene"], m0["start"]
        tgt, fov, dist0 = np.asarray(L0["tgt"], np.float64), float(L0["fov"]), float(m0["dist"])
    else:                                                                # Fig. 6 scenes: framing of the evaluation box (f1 focus 'scene')
        scene, k, fov, m0 = a.scene, a.start, a.fov, {}
    params, sj, mesh = FL.load_scene(scene, dev)
    if not a.left:
        blo, bhi = 10.0 * np.asarray(sj["scene"]["x_min"]), 10.0 * np.asarray(sj["scene"]["x_max"])
        tgt = 0.5 * (blo + bhi) + np.asarray(a.shift)
        dist0 = a.margin * 0.5 * float(np.linalg.norm(bhi - blo)) / np.sin(np.deg2rad(fov) / 2)
    FL.pad_texture(mesh, m0.get("pad_tex", 0.75))
    obs, cov = {}, {}
    for key, meth in METHODS.items():
        obs[key], cov[key] = observations(scene, k, meth, mesh, dev)
    lo, hi = (torch.as_tensor(10.0 * np.asarray(sj["scene"][b]), dtype=torch.float32, device=dev) for b in ("x_min", "x_max"))
    H, W = a.size[0] * a.ss, a.size[1] * a.ss
    rows, store = [], {}
    for i, (az, el, ds) in enumerate(itertools.product(a.az, a.el, a.dist_scale)):
        dist = dist0 * ds
        e, th = np.deg2rad(el), np.deg2rad(az)
        eye = tgt + dist * np.array([np.cos(e) * np.cos(th), np.sin(e), np.cos(e) * np.sin(th)])
        R, T = look_at_view_transform(eye=(tuple(eye),), at=(tuple(tgt),), up=((0.0, 1.0, 0.0),), device=dev)
        cam = FoVPerspectiveCameras(R=R, T=T, fov=fov, znear=0.5, zfar=4 * dist + 2 * params.zfar, device=dev)
        rgb, hit, world = SK.render_full(mesh, params.ambient_light_intensity, float(sj["camera"]["contrast_factor"]), cam, H, W, dev)
        p = world[hit]
        roi = hit & ((world >= lo) & (world <= hi)).all(-1)
        tf = {}
        for key in METHODS:
            t1 = torch.full((p.shape[0],), -1, dtype=torch.long, device=dev)
            for t, (zb, mk, Rt, Tt) in enumerate(obs[key]):
                s = SK.seen(p, zb, mk, Rt, Tt, dev)
                t1 = torch.where((t1 < 0) & s, torch.full_like(t1, t), t1)
            full = torch.full(hit.shape, -2, dtype=torch.long, device=dev)
            full[hit] = t1
            tf[key] = full.cpu().numpy().astype(np.int16)
        r = roi.cpu().numpy()
        so, sm = [(tf[key] >= 0) & (tf[key] <= a.step) & r for key in ("ours", "mag")]
        n = max(int(r.sum()), 1)
        row = {"i": i, "az": az, "el": el, "dist_scale": ds, "roi_px": int(r.sum()), "one_only": int((so ^ sm).sum()),
               "ours_only": int((so & ~sm).sum()), "mag_only": int((sm & ~so).sum()),
               "ours_seen_share": round(float(so.sum() / n), 3), "mag_seen_share": round(float(sm.sum() / n), 3)}
        rows.append(row)
        store[f"rgb_{i}"] = (rgb.cpu().numpy() * 255).round().astype(np.uint8)
        store[f"hit_{i}"] = hit.cpu().numpy()
        store[f"roi_{i}"] = r
        store[f"tfo_{i}"] = tf["ours"]
        store[f"tfm_{i}"] = tf["mag"]
        print(json.dumps(row), flush=True)
    base = os.path.join(OUT, f"{scene}_s{k}_{a.tag}")
    np.savez_compressed(base + ".npz", rows=json.dumps(rows), meta=json.dumps({**vars(a), "scene": scene, "start": k, "tgt": tgt.tolist(),
                        "dist0": dist0, "fov": fov}), cov_ours=cov["ours"], cov_mag=cov["mag"], **store)
    with open(base + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", base, len(rows), "views | Cov@%d ours %.3f mag %.3f" % (a.step, cov["ours"][a.step], cov["mag"][a.step]), flush=True)


if __name__ == "__main__":
    main()
