"""Supplementary Fig. 3 renders (magician env, light GPU rasterisation, read-only, no model inference, nothing re-simulated).
Copy-and-extend of fig_s4_trajectories/render_compare.py (imported, not modified) for the Fig. 3 look (user 2026-11-20):
  * ROI-only object: the figure camera renders ONLY the faces whose bounding box intersects the evaluation box (settings.json scene
    box x 10 = the coverage domain); pixels whose first surface point lies outside the box are transparent. Surfaces outside the box
    neither appear nor occlude the object. The first-seen step of every visible ROI pixel is exactly the Fig. 1 / Fig. S4 rule
    (f1_skin.seen: shadow-map test against the STORED depth of executed views t = 0..99, t = 100 rendered with the simulator's sensor
    camera on the FULL mesh at the executed pose of the pose table, depth < 70).
  * smooth display paths: f1_render_left.sweep_path (the teaser's `--smooth_mode sweep`, frac 0.5, rmax 2 grid steps) through the 101
    executed camera centres (pose table C); per-position distance to the drawn curve in grid steps is stored (curve_dev).
  * view search (--search): method-agnostic rule on a grid of figure cameras (never looks at first-seen colours or coverage):
    fill = visible ROI pixels / area of the panel crop box (bounding box of the ROI + both smoothed paths, grown to the panel aspect),
    vis = mean share of the two smoothed paths not hidden behind the ROI surface; score = fill x vis; argmax is rendered.
St. Sofia (protocol v1.1): records in work_dirs/cvpr_results/supplementary/episodes, pose table protocol_v1_1/pose_tables; its mesh
only loads through exp_b3_sofia/scripts/b3_launch.py (run `python b3_launch.py fig3_render.py ...`).
Output: work_dirs/cvpr_results/supplementary/renders/fig3/<name>.npz (+ _preview.jpg; search: search/<scene>_s<k>.{csv,jpg}).
Usage: fig3_render.py --scene bridge --start 3 --az 0 --el 20 --name f3_bridge_s3
       fig3_render.py --scene dunnottar --start 4 --search --name f3_dunnottar_s4"""
import argparse, csv, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
sys.path.insert(0, os.path.join(REPO, "experiments", "cvpr_results", "supplementary", "fig_s4_trajectories"))
import render_compare as RC  # noqa: E402
FL, SK = RC.FL, RC.SK
np, torch = RC.np, RC.torch
from pytorch3d.renderer import FoVPerspectiveCameras, look_at_view_transform, TexturesUV, TexturesAtlas  # noqa: E402
from pytorch3d.structures import Meshes  # noqa: E402

torch.set_num_threads(2)
WD = os.path.join(REPO, "work_dirs", "cvpr_results")
OUT = os.path.join(WD, "supplementary", "renders", "fig3")
SUP_EP = os.path.join(WD, "supplementary", "episodes")
SOFIA_PT = os.path.join(WD, "supplementary", "b3_sofia", "protocol_v1_1", "pose_tables")
METHODS = (("Seen2Map", "V3-T0-D1"), ("MAGICIAN", "MAG-B"))
ASPECT = 0.82                                                          # panel height / width of the composed figure


def record_dir(scene, src):
    return os.path.join(SUP_EP, src) if scene == "sofia_church" else RC.SOURCES[src]


def pose_table(scene):
    d = SOFIA_PT if scene == "sofia_church" else RC.POSE_TABLES
    return np.load(os.path.join(d, f"{scene}.npz"))


def roi_mesh(mesh, lo, hi):
    """faces whose axis-aligned bounding box intersects the evaluation box (texture kept per face)."""
    v, f = mesh.verts_packed(), mesh.faces_packed()
    tri = v[f]
    keep = ((tri.max(1).values >= lo) & (tri.min(1).values <= hi)).all(-1)
    tx = mesh.textures
    if isinstance(tx, TexturesUV):
        nt = TexturesUV(maps=tx.maps_padded(), faces_uvs=[tx.faces_uvs_padded()[0][keep]], verts_uvs=[tx.verts_uvs_padded()[0]],
                        padding_mode=tx.padding_mode, align_corners=tx.align_corners, sampling_mode=tx.sampling_mode)
    elif isinstance(tx, TexturesAtlas):
        nt = TexturesAtlas(atlas=[tx.atlas_padded()[0][keep]])
    else:
        raise TypeError(type(tx))
    return Meshes(verts=[v], faces=[f[keep]], textures=nt), float(keep.float().mean())


def camera(sj, Cs, az, el, margin, focus, shift, fov, dev):
    """= render_compare.figure_camera (union / scene focus), f1 azimuth convention."""
    lo, hi = 10.0 * np.asarray(sj["scene"]["x_min"]), 10.0 * np.asarray(sj["scene"]["x_max"])
    if focus == "scene":
        pts = np.stack([lo, hi])
    else:
        pts = np.concatenate(list(Cs) + [np.stack([lo + 0.25 * (hi - lo), hi - 0.25 * (hi - lo)])])
    blo, bhi = pts.min(0), pts.max(0)
    tgt = 0.5 * (blo + bhi) + np.asarray(shift, np.float64)
    rad = 0.5 * float(np.linalg.norm(bhi - blo))
    dist = margin * rad / np.sin(np.deg2rad(fov) / 2)
    e, th = np.deg2rad(el), np.deg2rad(az)
    eye = tgt + dist * np.array([np.cos(e) * np.cos(th), np.sin(e), np.cos(e) * np.sin(th)])
    R, T = look_at_view_transform(eye=(tuple(eye),), at=(tuple(tgt),), up=((0.0, 1.0, 0.0),), device=dev)
    return eye, tgt, dist, rad, R, T


def project(cam, q, H, W, dev):
    q = torch.as_tensor(np.asarray(q, np.float64).reshape(-1, 3), dtype=torch.float32, device=dev)
    s = cam.transform_points_screen(q, image_size=((H, W),))[:, :2].cpu().numpy()
    zz = cam.get_world_to_view_transform().transform_points(q)[:, 2].cpu().numpy()
    return s, zz


def visible(xy, zz, zb, tol=0.01, outside_visible=False):
    H, W = zb.shape
    u = np.clip(np.floor(xy[:, 0]).astype(int), 0, W - 1)
    v = np.clip(np.floor(xy[:, 1]).astype(int), 0, H - 1)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
    z_ = zb[v, u]
    ok = (zz > 0) & ((z_ <= 0) | (zz <= z_ * (1 + tol)))
    return np.where(inside, ok, outside_visible & (zz > 0))


def crop_box(roi, curves_xy, aspect, pad=0.025):
    """bounding box of the ROI pixels + curve samples, padded, grown to height / width = aspect (same rule as make_figs.crop_box)."""
    yy, xx = np.nonzero(roi)
    p = np.concatenate([np.stack([xx, yy], 1).astype(np.float64), np.stack([xx + 1.0, yy + 1.0], 1)] + list(curves_xy))
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    d = pad * max(x1 - x0, y1 - y0)
    x0, y0, x1, y1 = x0 - d, y0 - d, x1 + d, y1 + d
    w, h = x1 - x0, y1 - y0
    if h / w < aspect:
        c = 0.5 * (y0 + y1); h = w * aspect; y0, y1 = c - h / 2, c + h / 2
    else:
        c = 0.5 * (x0 + x1); w = h / aspect; x0, x1 = c - w / 2, c + w / 2
    return np.array([x0, y0, x1, y1])


def smooth(C):
    cp, ct, runs, n_spur, dev_steps, gstep = FL.sweep_path(C, 0.5, 2.0)
    return cp, ct, runs, n_spur, np.asarray(dev_steps, np.float64), float(gstep)


def search(a, sj, mesh_roi, amb, contrast, lo_t, hi_t, Cs, curves, dev):
    """grid of figure cameras -> fill x vis (method-agnostic); returns the rows sorted by score and writes csv + contact sheet."""
    FW = 80.0
    hs, ws = 360, int(round(360 / ASPECT))
    rows, thumbs = [], {}
    for el in a.grid_el:
        for az in a.grid_az:
            eye, tgt, dist, rad, R, T = camera(sj, Cs, az, el, a.margin, a.focus, a.shift, a.fov, dev)
            cam = FoVPerspectiveCameras(R=R, T=T, fov=FW, znear=0.5, zfar=4 * dist + 2000.0, device=dev)
            rgb, hit, world, zb, _ = RC.render_view(mesh_roi, amb, contrast, cam, hs, ws, dev, a.cull)
            roi = (hit & ((world >= lo_t) & (world <= hi_t)).all(-1)).cpu().numpy()
            zb = zb.cpu().numpy()
            cx, vis, zmin = [], [], np.inf
            for cp in curves:
                xy, zz = project(cam, cp, hs, ws, dev)
                zmin = min(zmin, float(zz.min()))
                cx.append(xy)
                vis.append(float(visible(xy, zz, zb, outside_visible=True).mean()))
            ok = roi.any() and zmin > 0.15 * dist
            if ok:
                box = crop_box(roi, cx, ASPECT)
                fill = float(roi.sum() / ((box[2] - box[0]) * (box[3] - box[1])))
            else:
                box, fill = np.zeros(4), 0.0
            r = {"az": az, "el": el, "fill": round(fill, 4), "vis_ours": round(vis[0], 3), "vis_mag": round(vis[1], 3),
                 "score": round(fill * 0.5 * (vis[0] + vis[1]), 4), "valid": bool(ok)}
            rows.append(r)
            thumbs[(az, el)] = (np.where(roi[..., None], rgb.cpu().numpy(), 1.0), cx, box)
            print("search", json.dumps(r), flush=True)
    rows.sort(key=lambda r: -r["score"])
    sd = os.path.join(OUT, "search")
    os.makedirs(sd, exist_ok=True)
    base = os.path.join(sd, f"{a.scene}_s{a.start}_{a.search_tag}")
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = rows[:12]
    fig, axs = plt.subplots(3, 4, figsize=(16, 12 * ASPECT))
    for ax, r in zip(axs.ravel(), top):
        img, cx, box = thumbs[(r["az"], r["el"])]
        ax.imshow(img, extent=(0, ws, hs, 0))
        for xy, col in zip(cx, ("#3B6FE0", "#E4572E")):
            ax.plot(xy[:, 0], xy[:, 1], color=col, lw=1.0)
        ax.plot([box[0], box[2], box[2], box[0], box[0]], [box[1], box[1], box[3], box[3], box[1]], color="0.4", lw=0.6, ls="--")
        ax.set_xlim(box[0], box[2]); ax.set_ylim(box[3], box[1])
        ax.set_title(f"az {r['az']:.0f} el {r['el']:.0f} | fill {r['fill']:.3f} vis {r['vis_ours']:.2f}/{r['vis_mag']:.2f} | {r['score']:.3f}", fontsize=8)
        ax.axis("off")
    for ax in axs.ravel()[len(top):]:
        ax.axis("off")
    fig.suptitle(f"{a.scene} s{a.start}: top-12 views (blue = Seen2Map path, red = MAGICIAN path, dashed = panel crop)", fontsize=10)
    fig.tight_layout()
    fig.savefig(base + ".jpg", dpi=70)
    plt.close(fig)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--az", type=float, default=45.0)
    ap.add_argument("--el", type=float, default=35.0)
    ap.add_argument("--margin", type=float, default=0.8)
    ap.add_argument("--fov", type=float, default=35.0)
    ap.add_argument("--shift", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    ap.add_argument("--focus", default="union", choices=("union", "scene"))
    ap.add_argument("--cull", action="store_true", help="back-face culling of the figure render (interior scenes)")
    ap.add_argument("--search", action="store_true", help="choose az / el by the fill x vis rule, then render the best view")
    ap.add_argument("--search_only", action="store_true")
    ap.add_argument("--search_tag", default="full", help="suffix of the search csv / contact sheet")
    ap.add_argument("--view_note", default="", help="where a frozen view comes from (stored in meta)")
    ap.add_argument("--grid_az", type=float, nargs="+", default=list(range(0, 360, 30)))
    ap.add_argument("--grid_el", type=float, nargs="+", default=[25.0, 35.0, 45.0, 55.0])
    ap.add_argument("--size", type=int, nargs=2, default=[1000, 1220], help="H W of the display image")
    ap.add_argument("--ss", type=int, default=2)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    os.makedirs(OUT, exist_ok=True)
    params, sj, mesh = FL.load_scene(a.scene, dev)
    FL.pad_texture(mesh, 0.75)
    amb, contrast = params.ambient_light_intensity, float(sj["camera"]["contrast_factor"])
    lo_t, hi_t = (torch.as_tensor(10.0 * np.asarray(sj["scene"][b]), dtype=torch.float32, device=dev) for b in ("x_min", "x_max"))
    mesh_roi, kept = roi_mesh(mesh, lo_t, hi_t)
    print("ROI mesh: kept face share", round(kept, 4), "of", int(mesh.faces_packed().shape[0]), flush=True)
    pt = pose_table(a.scene)
    lut = {tuple(int(x) for x in r): j for j, r in enumerate(pt["idx"])}
    recs = [RC.load_record(record_dir(a.scene, src), a.scene, a.start) for _, src in METHODS]
    Cs = []
    for rec in recs:
        Cs.append(np.array([pt["C"][lut[tuple(int(x) for x in key)]] for key in rec["keys"]], np.float64))
    sm = [smooth(C) for C in Cs]
    chosen = {"rule": "frozen", "note": a.view_note}
    if a.search or a.search_only:
        rows = search(a, sj, mesh_roi, amb, contrast, lo_t, hi_t, Cs, [s[0] for s in sm], dev)
        best = rows[0]
        a.az, a.el = float(best["az"]), float(best["el"])
        chosen = {"rule": "search argmax fill x vis", "grid_az": a.grid_az, "grid_el": a.grid_el, "note": a.view_note, "best": best,
                  "runner_up": rows[1:4]}
        print("search best", json.dumps(best), flush=True)
        if a.search_only:
            return
    # observations (stored depth; t = 100 sensor render on the FULL mesh)
    obs, guards = [], []
    for rec in recs:
        o, C, g = RC.observations(rec, a.scene, a.start, mesh, pt, lut, dev)
        obs.append(o); guards.append(g)
    H, W = a.size[0] * a.ss, a.size[1] * a.ss
    eye, tgt, dist, rad, R, T = camera(sj, Cs, a.az, a.el, a.margin, a.focus, a.shift, a.fov, dev)
    zfar = 4 * dist + 2 * params.zfar
    # field of view fitted to the ROI + both smoothed paths (same eye and direction; 4 % padding), cf. render_compare --fov_render auto
    FW = 80.0
    hs, ws = (240, max(1, round(240 * W / H))) if H <= W else (max(1, round(240 * H / W)), 240)
    camw = FoVPerspectiveCameras(R=R, T=T, fov=FW, znear=0.5, zfar=zfar, device=dev)
    _, hw, ww, _, _ = RC.render_view(mesh_roi, amb, contrast, camw, hs, ws, dev, a.cull)
    rw = (hw & ((ww >= lo_t) & (ww <= hi_t)).all(-1)).cpu().numpy()
    yy, xx = np.nonzero(rw)
    pts = [np.stack([xx + 0.5, yy + 0.5], 1)]
    for s in sm:
        xy, zz = project(camw, s[0], hs, ws, dev)
        pts.append(xy[zz > 0])
    pts = np.concatenate(pts)
    m = min(hs, ws) / 2.0
    tx = np.abs(pts[:, 0] - ws / 2.0).max() / m * np.tan(np.deg2rad(FW / 2))
    ty = np.abs(pts[:, 1] - hs / 2.0).max() / m * np.tan(np.deg2rad(FW / 2))
    mn = min(H, W)
    fov_r = float(np.rad2deg(2 * np.arctan(1.04 * max(tx * mn / W, ty * mn / H))))
    edge = bool((pts[:, 0] <= 1).any() or (pts[:, 0] >= ws - 1).any() or (pts[:, 1] <= 1).any() or (pts[:, 1] >= hs - 1).any())
    print("fov_render", round(fov_r, 2), "prepass touches edge", edge, flush=True)
    cam = FoVPerspectiveCameras(R=R, T=T, fov=fov_r, znear=0.5, zfar=zfar, device=dev)
    rgb, hit, world, zbuf, _ = RC.render_view(mesh_roi, amb, contrast, cam, H, W, dev, a.cull)
    roi = hit & ((world >= lo_t) & (world <= hi_t)).all(-1)
    r_np = roi.cpu().numpy()
    zb_np = zbuf.cpu().numpy()
    p = world[roi]
    store, summary = {}, []
    for i, ((lab, src), o, C, rec, s) in enumerate(zip(METHODS, obs, Cs, recs, sm)):
        t1 = torch.full((p.shape[0],), -1, dtype=torch.long, device=dev)
        for t, (zb, mk, Rt, Tt) in enumerate(o):
            sn = SK.seen(p, zb, mk, Rt, Tt, dev)
            t1 = torch.where((t1 < 0) & sn, torch.full_like(t1, t), t1)
        full = torch.full(roi.shape, -2, dtype=torch.long, device=dev)  # -2 not ROI (transparent), -1 ROI never observed
        full[roi] = t1
        tf = full.cpu().numpy().astype(np.int16)
        cp, ct, runs, n_spur, dev_steps, gstep = s
        cxy, cz = project(cam, cp, H, W, dev)
        cvis = visible(cxy, cz, zb_np)
        txy, tz = project(cam, C, H, W, dev)
        store.update({f"tf_{i}": tf, f"cov_{i}": rec["cov"], f"centres_{i}": C, f"smooth_xy_{i}": cxy / a.ss, f"smooth_t_{i}": ct,
                      f"smooth_vis_{i}": cvis, f"smooth_z_{i}": cz, f"traj_xy_{i}": txy / a.ss, f"traj_vis_{i}": visible(txy, tz, zb_np),
                      f"curve_dev_{i}": dev_steps})
        vr = tf[r_np]
        row = {"label": lab, "record": rec["record"], "cov20": round(float(rec["cov"][20]), 4), "final": round(rec["final"], 4),
               "roi_px": int(r_np.sum()), "view_seen_share_by": {t: round(float(((vr >= 0) & (vr <= t)).mean()), 3) for t in (5, 10, 20, 50, 100)},
               "curve_dev_grid_steps": {"median": round(float(np.median(dev_steps)), 3), "p90": round(float(np.percentile(dev_steps, 90)), 3),
                                        "max": round(float(dev_steps.max()), 3)},
               "grid_step": round(gstep, 4), "n_spurs_hidden": int(n_spur), "n_runs": len(runs),
               "curve_visible": round(float(cvis.mean()), 3), "curve_in_frame": round(float(((cxy[:, 0] >= 0) & (cxy[:, 0] < W) & (cxy[:, 1] >= 0) & (cxy[:, 1] < H) & (cz > 0)).mean()), 3),
               "guard": guards[i]}
        summary.append(row)
        print(json.dumps(row), flush=True)
    meta = {**vars(a), "labels": [m_[0] for m_ in METHODS], "eye": eye.tolist(), "tgt": tgt.tolist(), "dist": dist, "rad": rad,
            "fov_render_used": fov_r, "fit_prepass_touches_edge": edge, "znear": 0.5, "zfar": zfar, "roi_mesh_face_share": kept,
            "view": chosen, "summary": summary}
    rgb8 = (rgb.cpu().numpy() * 255).round().astype(np.uint8)
    np.savez_compressed(os.path.join(OUT, a.name + ".npz"), rgb_ss=rgb8, hit_ss=hit.cpu().numpy(), roi_ss=r_np, zbuf_ss=zb_np.astype(np.float32),
                        ss=a.ss, n_methods=len(recs), cam_R=R.cpu().numpy(), cam_T=T.cpu().numpy(), meta=json.dumps(meta), **store)
    # preview: ROI only, both smoothed paths
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sm_ = rgb8[::a.ss, ::a.ss]
    img = np.where(r_np[::a.ss, ::a.ss, None], sm_, 255).astype(np.uint8)
    fig = plt.figure(figsize=(a.size[1] / 100, a.size[0] / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img); ax.axis("off")
    for i, col in enumerate(("#3B6FE0", "#E4572E")):
        xy = store[f"smooth_xy_{i}"]
        ax.plot(xy[:, 0], xy[:, 1], color=col, lw=1.2)
    ax.set_xlim(0, a.size[1]); ax.set_ylim(a.size[0], 0)
    fig.savefig(os.path.join(OUT, a.name + "_preview.jpg"), dpi=100)
    plt.close(fig)
    print("wrote", os.path.join(OUT, a.name + ".npz"), "| az", a.az, "el", a.el, "eye", np.round(eye, 2).tolist(), "tgt", np.round(tgt, 2).tolist(), flush=True)


if __name__ == "__main__":
    main()
