"""Supplementary Figs. S4 / S5 / S7: one figure camera, several methods (magician env, light GPU rasterisation, read-only, no model
inference, nothing re-simulated).

Mode `view` (default): for one Macarons++ scene / official start and a list of (label, record source) pairs, render from ONE figure
camera
  * the textured scene (same renderer settings as the simulator: ambient light, scene contrast; display-only UV inset of
    f1_render_left.pad_texture; optional back-face culling for the interior scenes barts / sestino_museum, as in Fig. 6 v4/v5);
  * for EACH method the episode step at which every visible surface pixel is first observed (exactly the Fig. 1 rule,
    f1_skin.seen: shadow-map test against the STORED depth of the executed view t = 0..99 in the svc records, t = 100 rendered with
    the simulator's sensor camera at the executed pose of the pose table; only in-range observations, depth < 70);
  * for EACH method the executed camera path: camera centres of the 101 executed poses (pose table field C, looked up by the
    executed key; checked against the svc cam_center for t < 100), projected with the figure camera, segments densely sampled and
    tested against the figure z-buffer (occluded samples are drawn faded by the compositor).
Record sources: V3-T0-D1 / MAG-B (Table 1 canonical records, work_dirs/cvpr_results/table1/episodes/<m>/), V3-T0-DV2
(work_dirs/cvpr_results/supplementary/episodes/V3-T0-DV2/) or any directory holding <scene>_s<k>.json canonical records. The
record's `episode_file` gives the run directory of the svc records (MAG-B records of the Test-3 / Dev scenes live under
work_dirs/exp5_future_view/..., which the record already points to); executed_keys of the record == those of the episode file ==
pose_idx of every svc record (asserted).
Figure camera (f1 azimuth convention: eye direction cos(el)cos(az), sin(el), cos(el)sin(az); Fig. 6 azimuth A = 90 - f1 az):
  --focus union  target / radius = bounding box of all methods' camera centres + the inner half of the evaluation box
                 (= f1_render_left --focus union, generalised to several trajectories), distance = margin * rad / sin(fov / 2)
  --focus scene  target = evaluation-box centre + shift, rad = half box diagonal (= f1_v5_compare --scene, the Fig. 1 castle view)
  --frozen NAME  eye / target / fov of an existing f1 left render (work_dirs/cvpr_results/figs/fig1/left/NAME.npz)
  --fov_render auto (default): the eye position and viewing direction are those above (distance from the nominal --fov 35), but the
                 render's field of view is widened / narrowed so that the visible ROI surface and (with --fit roi+paths) every
                 projected camera centre and path sample just fit, 4 % padding (a cheap 80-degree pre-pass measures the extent).
                 Same perspective as the nominal camera, only the frame changes; the compositor then crops to the content.

Mode `sensor` (S7 c): the camera image of the simulator's sensor (fov 60, 256 x 456 aspect, rendered at --size) at the executed pose
of step --t of one record, without culling (the simulator does not cull) and the per-pixel back-face mask
(face normal . (face centre - camera centre) > 0, the test of fig/scripts/audit_start_backface.py); guard: the rendered depth at
256 x 456 equals the stored svc depth of that step.

Output: work_dirs/cvpr_results/supplementary/renders/<name>.npz (+ <name>_preview.jpg). Usage:
  render_compare.py --scene alhambra --start 0 --methods Seen2Map=V3-T0-D1 MAGICIAN=MAG-B --az 60 --el 25 --margin 0.9 \
                    --focus union --size 900 1200 --ss 2 --name s4_alhambra_s0
  render_compare.py --mode sensor --scene neuschwanstein --start 2 --t 0 --methods Seen2Map=V3-T0-D1 --size 768 1368 --name s7c_n2
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 4))
F1 = os.path.join(REPO, "experiments", "cvpr_results", "fig", "fig1", "scripts")
sys.path.insert(0, F1)
import f1_render_left as FL  # noqa: E402
import f1_skin as SK  # noqa: E402
np, torch = FL.np, FL.torch
from pytorch3d.renderer import (FoVPerspectiveCameras, look_at_view_transform, RasterizationSettings, MeshRasterizer,  # noqa: E402
                                MeshRendererWithFragments, SoftPhongShader, AmbientLights)
from macarons.utility.macarons_utils import adjust_contrast, transpose_channels  # noqa: E402

torch.set_num_threads(2)
WD = os.path.join(REPO, "work_dirs", "cvpr_results")
OUT = os.path.join(WD, "supplementary", "renders")
SOURCES = {"V3-T0-D1": os.path.join(WD, "table1", "episodes", "V3-T0-D1"),
           "MAG-B": os.path.join(WD, "table1", "episodes", "MAG-B"),
           "V3-T0-DV2": os.path.join(WD, "supplementary", "episodes", "V3-T0-DV2")}
POSE_TABLES = os.path.join(REPO, "work_dirs", "exp6_v3", "H", "pose_tables")


def auc(c, T=100):
    c = np.asarray(c, np.float64)
    return float(np.trapz(c[:T + 1], dx=1.0) / T)


def load_record(src, scene, k):
    """canonical record + its svc directory. Returns dict(keys [101,5], cov [101], svc_dir, tag, record path)."""
    d = SOURCES.get(src, src)
    rec_path = os.path.join(d, f"{scene}_s{k}.json")
    rec = json.load(open(rec_path))
    ep_file = os.path.join(REPO, rec["episode_file"])
    rd = os.path.dirname(os.path.dirname(ep_file))
    tag = os.path.basename(ep_file)[3:-5]                               # ep_<tag>.json
    ep = json.load(open(ep_file))
    keys = [json.loads(x) if isinstance(x, str) else x for x in rec["executed_keys"]]
    keys_ep = [json.loads(x) if isinstance(x, str) else x for x in ep["executed_keys"]]
    assert keys == keys_ep, ("record / episode executed_keys differ", rec_path)
    assert len(keys) == 101, len(keys)
    cov = np.asarray(rec["coverage_official"], np.float64)
    return {"keys": np.array(keys, np.int64), "cov": cov, "svc_dir": os.path.join(rd, "svc", tag), "tag": tag, "record": os.path.relpath(rec_path, REPO),
            "episode_file": rec["episode_file"], "auc100": auc(cov), "final": float(cov[100])}


def observations(rec, scene, k, mesh, pt, lut, dev):
    """per step t = 0..100: (zbuf, mask, R, T) of the executed view (stored svc record; t = 100 rendered at the pose-table pose) and
    the camera centre (pose table C). Guards: svc pose_idx == executed key, |svc cam_center - pose table C| small, t = 0 stored depth ==
    sensor render at the pose-table pose."""
    obs, C, guard = [], [], {}
    for t, key in enumerate(rec["keys"]):
        j = lut[tuple(int(x) for x in key)]
        C.append(pt["C"][j])
        f = os.path.join(rec["svc_dir"], f"svc_{scene}_s{k}_t{t}.npz")
        if os.path.exists(f):
            z = np.load(f)
            assert list(z["pose_idx"]) == list(key), (f, z["pose_idx"], key)
            dc = float(np.abs(np.asarray(z["cam_center"]) - pt["C"][j]).max())
            assert dc < 1e-3, (f, dc)
            guard["max_cam_center_dev"] = max(guard.get("max_cam_center_dev", 0.0), dc)
            obs.append((z["zbuf"], z["mask"], z["R"], z["T"]))
            if t == 0:
                zr, mr = SK.sensor_depth(mesh, pt["R"][j], pt["T"][j], dev)
                both = mr & z["mask"]
                guard["t0_mask_agree"] = float((mr == z["mask"]).mean())
                guard["t0_max_abs_dz"] = float(np.abs(zr[both] - z["zbuf"][both]).max()) if both.any() else None
        else:
            assert t == 100, ("missing svc record", f)
            zb, mk = SK.sensor_depth(mesh, pt["R"][j], pt["T"][j], dev)
            obs.append((zb, mk, pt["R"][j], pt["T"][j]))
            guard["t100_rendered"] = True
    return obs, np.array(C, np.float64), guard


def render_view(mesh, amb, contrast, cam, H, W, dev, cull):
    """textured render (simulator shading) + per-pixel world point, view depth and face index of the first (non-culled) surface."""
    rs = RasterizationSettings(image_size=(H, W), blur_radius=0.0, faces_per_pixel=1, bin_size=max(32, -(-max(H, W) // 20)),
                               max_faces_per_bin=int(mesh.faces_packed().shape[0]), cull_backfaces=bool(cull))
    rnd = MeshRendererWithFragments(rasterizer=MeshRasterizer(cameras=cam, raster_settings=rs),
                                    shader=SoftPhongShader(device=dev, cameras=cam, lights=AmbientLights(ambient_color=((amb,) * 3,), device=dev)))
    with torch.no_grad():
        img, frag = rnd(mesh, cameras=cam)
        rgb = transpose_channels(adjust_contrast(transpose_channels(img[..., :3], True), contrast), False)[0].clamp(0, 1)
        p2f = frag.pix_to_face[0, ..., 0]
        hit = p2f >= 0
        v, f = mesh.verts_packed(), mesh.faces_packed()
        world = (frag.bary_coords[0, ..., 0, :, None] * v[f[p2f.clamp(min=0)]]).sum(-2)
        zb = torch.where(hit, frag.zbuf[0, ..., 0], torch.zeros_like(frag.zbuf[0, ..., 0]))
    del rnd, img, frag
    return rgb, hit, world, zb, p2f


def figure_camera(a, sj, trajs, dev):
    if a.frozen:
        L0 = np.load(os.path.join(FL.OUT, a.frozen + ".npz"))
        eye, tgt, fov = np.asarray(L0["eye"], np.float64), np.asarray(L0["tgt"], np.float64), float(L0["fov"])
        dist = float(np.linalg.norm(eye - tgt))
        info = {"frozen": a.frozen, "frozen_meta": json.loads(str(L0["meta"]))}
    else:
        lo, hi = 10.0 * np.asarray(sj["scene"]["x_min"]), 10.0 * np.asarray(sj["scene"]["x_max"])
        if a.focus == "scene":
            pts = np.stack([lo, hi])
        else:
            pts = np.concatenate(list(trajs) + [np.stack([lo + 0.25 * (hi - lo), hi - 0.25 * (hi - lo)])])
        blo, bhi = pts.min(0), pts.max(0)
        tgt = 0.5 * (blo + bhi) + np.asarray(a.shift, np.float64)
        rad = 0.5 * float(np.linalg.norm(bhi - blo))
        fov = a.fov
        dist = a.margin * rad / np.sin(np.deg2rad(fov) / 2)
        e, th = np.deg2rad(a.el), np.deg2rad(a.az)
        eye = tgt + dist * np.array([np.cos(e) * np.cos(th), np.sin(e), np.cos(e) * np.sin(th)])
        info = {"rad": rad}
    R, T = look_at_view_transform(eye=(tuple(eye),), at=(tuple(tgt),), up=((0.0, 1.0, 0.0),), device=dev)
    return eye, tgt, fov, dist, R, T, info


def preview(path, rgb, hit, paths, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h, w = rgb.shape[:2]
    img = np.where(hit[..., None], rgb, 255).astype(np.uint8)
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img); ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off")
    for (xy, vis), lab, col in zip(paths, labels, ("#D55E00", "#0072B2", "#009E73")):
        ax.plot(xy[:, 0], xy[:, 1], color=col, lw=1.2)
        ax.plot(xy[0, 0], xy[0, 1], "o", mfc="none", mec=col, ms=8)
        ax.text(xy[0, 0], xy[0, 1], lab, color=col, fontsize=8)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="view", choices=("view", "sensor"))
    ap.add_argument("--scene", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--methods", nargs="+", required=True, help="label=source (source: V3-T0-D1 | MAG-B | V3-T0-DV2 | record dir)")
    ap.add_argument("--az", type=float, default=45.0)
    ap.add_argument("--el", type=float, default=30.0)
    ap.add_argument("--margin", type=float, default=0.8)
    ap.add_argument("--fov", type=float, default=35.0)
    ap.add_argument("--shift", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    ap.add_argument("--focus", default="union", choices=("union", "scene"))
    ap.add_argument("--frozen", default="")
    ap.add_argument("--fov_render", default="auto", help="'auto' (fit), '' (= --fov) or degrees")
    ap.add_argument("--fit", default="roi+paths", choices=("roi+paths", "roi"))
    ap.add_argument("--cull", action="store_true", help="back-face culling of the figure render (interior scenes)")
    ap.add_argument("--size", type=int, nargs=2, default=[900, 1200], help="H W of the output (display) image")
    ap.add_argument("--ss", type=int, default=2)
    ap.add_argument("--t", type=int, default=0, help="sensor mode: step")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    os.makedirs(OUT, exist_ok=True)
    params, sj, mesh = FL.load_scene(a.scene, dev)
    FL.pad_texture(mesh, 0.75)
    amb, contrast = params.ambient_light_intensity, float(sj["camera"]["contrast_factor"])
    pt = np.load(os.path.join(POSE_TABLES, f"{a.scene}.npz"))
    lut = {tuple(int(x) for x in r): j for j, r in enumerate(pt["idx"])}
    labels = [m.split("=", 1)[0] for m in a.methods]
    recs = [load_record(m.split("=", 1)[1], a.scene, a.start) for m in a.methods]
    H, W = a.size[0] * a.ss, a.size[1] * a.ss

    if a.mode == "sensor":
        rec = recs[0]
        j = lut[tuple(int(x) for x in rec["keys"][a.t])]
        Rt, Tt = pt["R"][j], pt["T"][j]
        cam = FoVPerspectiveCameras(R=torch.as_tensor(Rt[None], dtype=torch.float32, device=dev), T=torch.as_tensor(Tt[None], dtype=torch.float32, device=dev),
                                    fov=60.0, znear=1.0, zfar=750.0, device=dev)
        rgb, hit, world, zb, p2f = render_view(mesh, amb, contrast, cam, H, W, dev, cull=False)
        v, f = mesh.verts_packed(), mesh.faces_packed()
        fn = torch.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=-1)
        fc = v[f].mean(1)
        c = cam.get_camera_center()[0]
        back = torch.zeros_like(hit)
        pf = p2f[hit]
        back[hit] = (fn[pf] * (fc[pf] - c[None])).sum(-1) > 0
        z = np.load(os.path.join(rec["svc_dir"], f"svc_{a.scene}_s{a.start}_t{a.t}.npz"))
        zr, mr = SK.sensor_depth(mesh, Rt, Tt, dev)
        both = mr & z["mask"]
        guard = {"mask_agree": float((mr == z["mask"]).mean()), "max_abs_dz": float(np.abs(zr[both] - z["zbuf"][both]).max()) if both.any() else None}
        hb = hit.cpu().numpy()
        bk = back.cpu().numpy()
        meta = {**vars(a), "label": labels[0], "record": rec["record"], "guard": guard, "back_share_of_image": float(bk.mean()),
                "back_share_of_surface": float(bk[hb].mean()) if hb.any() else 0.0, "sky_share": float(1 - hb.mean()),
                "cov_t": float(rec["cov"][a.t]), "final": rec["final"], "auc100": rec["auc100"]}
        np.savez_compressed(os.path.join(OUT, a.name + ".npz"), rgb=(rgb.cpu().numpy() * 255).round().astype(np.uint8), hit=hb, back=bk,
                            zbuf=zb.cpu().numpy().astype(np.float32), meta=json.dumps(meta))
        print(json.dumps({k: meta[k] for k in ("guard", "back_share_of_image", "back_share_of_surface", "sky_share", "cov_t", "final")}), flush=True)
        return

    obs, Cs, guards = [], [], []
    for rec in recs:
        o, C, g = observations(rec, a.scene, a.start, mesh, pt, lut, dev)
        obs.append(o); Cs.append(C); guards.append(g)
    eye, tgt, fov, dist, R, T, cinfo = figure_camera(a, sj, Cs, dev)
    zfar = 4 * dist + 2 * params.zfar
    lo, hi = (torch.as_tensor(10.0 * np.asarray(sj["scene"][b]), dtype=torch.float32, device=dev) for b in ("x_min", "x_max"))
    fov_r = fov
    if a.fov_render == "auto":                                          # extent of ROI (+ paths) in tangent units of the view
        FW = 80.0
        hs, ws = (240, max(1, round(240 * W / H))) if H <= W else (max(1, round(240 * H / W)), 240)
        camw = FoVPerspectiveCameras(R=R, T=T, fov=FW, znear=0.5, zfar=zfar, device=dev)
        _, hw, ww, _, _ = render_view(mesh, amb, contrast, camw, hs, ws, dev, a.cull)
        rw = (hw & ((ww >= lo) & (ww <= hi)).all(-1)).cpu().numpy()
        yy, xx = np.nonzero(rw)
        pts = [np.stack([xx + 0.5, yy + 0.5], 1)]
        if a.fit == "roi+paths":
            for C in Cs:
                seg = np.concatenate([C[:-1] + (C[1:] - C[:-1]) * fr for fr in np.linspace(0, 1, 8)])
                q = torch.as_tensor(seg, dtype=torch.float32, device=dev)
                s = camw.transform_points_screen(q, image_size=((hs, ws),))[:, :2].cpu().numpy()
                zz = camw.get_world_to_view_transform().transform_points(q)[:, 2].cpu().numpy()
                pts.append(s[zz > 0])
        pts = np.concatenate(pts)
        m = min(hs, ws) / 2.0
        tx = np.abs(pts[:, 0] - ws / 2.0).max() / m * np.tan(np.deg2rad(FW / 2))
        ty = np.abs(pts[:, 1] - hs / 2.0).max() / m * np.tan(np.deg2rad(FW / 2))
        mn = min(H, W)
        fov_r = float(np.rad2deg(2 * np.arctan(1.04 * max(tx * mn / W, ty * mn / H))))
        edge = bool((pts[:, 0] <= 1).any() or (pts[:, 0] >= ws - 1).any() or (pts[:, 1] <= 1).any() or (pts[:, 1] >= hs - 1).any())
        cinfo.update({"fov_render_auto": fov_r, "fit": a.fit, "fit_prepass_touches_edge": edge})
        print("fov_render auto", round(fov_r, 2), "(nominal", fov, ") prepass edge", edge, flush=True)
    elif a.fov_render:
        fov_r = float(a.fov_render)
    cam = FoVPerspectiveCameras(R=R, T=T, fov=fov_r, znear=0.5, zfar=zfar, device=dev)
    rgb, hit, world, zbuf, _ = render_view(mesh, amb, contrast, cam, H, W, dev, a.cull)
    roi = hit & ((world >= lo) & (world <= hi)).all(-1)
    p = world[hit]
    store = {}
    zb_np = zbuf.cpu().numpy()

    def proj(q):
        q = torch.as_tensor(np.asarray(q, np.float64).reshape(-1, 3), dtype=torch.float32, device=dev)
        s = cam.transform_points_screen(q, image_size=((H, W),))[:, :2].cpu().numpy()
        zz = cam.get_world_to_view_transform().transform_points(q)[:, 2].cpu().numpy()
        return s, zz

    def visible(xy, zz, tol=0.01):
        u = np.clip(np.floor(xy[:, 0]).astype(int), 0, W - 1)
        v = np.clip(np.floor(xy[:, 1]).astype(int), 0, H - 1)
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
        zb_ = zb_np[v, u]
        return inside & (zz > 0) & ((zb_ <= 0) | (zz <= zb_ * (1 + tol)))

    r_np = roi.cpu().numpy()
    summary = []
    S = 16
    for i, (o, C, rec, lab) in enumerate(zip(obs, Cs, recs, labels)):
        t1 = torch.full((p.shape[0],), -1, dtype=torch.long, device=dev)
        for t, (zb, mk, Rt, Tt) in enumerate(o):
            s = SK.seen(p, zb, mk, Rt, Tt, dev)
            t1 = torch.where((t1 < 0) & s, torch.full_like(t1, t), t1)
        full = torch.full(hit.shape, -2, dtype=torch.long, device=dev)  # -2 background, -1 never observed
        full[hit] = t1
        tf = full.cpu().numpy().astype(np.int16)
        txy, tz = proj(C)
        seg = np.stack([C[:-1] + (C[1:] - C[:-1]) * fr for fr in np.linspace(0, 1, S)], 1)   # [100,S,3]
        sxy, sz = proj(seg.reshape(-1, 3))
        svis = visible(sxy, sz).reshape(100, S)
        inframe = (txy[:, 0] >= 0) & (txy[:, 0] < W) & (txy[:, 1] >= 0) & (txy[:, 1] < H) & (tz > 0)
        store.update({f"tf_{i}": tf, f"path_xy_{i}": txy / a.ss, f"path_z_{i}": tz, f"path_vis_{i}": visible(txy, tz),
                      f"seg_xy_{i}": sxy.reshape(100, S, 2) / a.ss, f"seg_vis_{i}": svis, f"cov_{i}": rec["cov"], f"centres_{i}": C})
        vis_roi = tf[r_np]
        row = {"label": lab, "record": rec["record"], "auc100": round(rec["auc100"], 4), "final": round(rec["final"], 4),
               "roi_px": int(r_np.sum()), "view_seen_share_by": {t: round(float(((vis_roi >= 0) & (vis_roi <= t)).mean()), 3) for t in (5, 10, 20, 50, 100)},
               "path_in_frame": round(float(inframe.mean()), 3), "path_visible": round(float(svis.mean()), 3), "guard": guards[i]}
        summary.append(row)
        print(json.dumps(row), flush=True)
    meta = {**vars(a), "labels": labels, "eye": eye.tolist(), "tgt": tgt.tolist(), "fov": fov, "fov_render_used": fov_r, "dist": dist, "camera": cinfo,
            "znear": 0.5, "zfar": zfar, "summary": summary}
    rgb8 = (rgb.cpu().numpy() * 255).round().astype(np.uint8)
    np.savez_compressed(os.path.join(OUT, a.name + ".npz"), rgb_ss=rgb8, hit_ss=hit.cpu().numpy(), roi_ss=r_np, zbuf_ss=zb_np.astype(np.float32),
                        ss=a.ss, n_methods=len(recs), cam_R=R.cpu().numpy(), cam_T=T.cpu().numpy(), meta=json.dumps(meta), **store)
    sm = rgb8[::a.ss, ::a.ss]
    preview(os.path.join(OUT, a.name + "_preview.jpg"), sm, hit.cpu().numpy()[::a.ss, ::a.ss],
            [(store[f"path_xy_{i}"], store[f"path_vis_{i}"]) for i in range(len(recs))], labels)
    print("wrote", os.path.join(OUT, a.name + ".npz"), "| eye", np.round(eye, 2).tolist(), "tgt", np.round(tgt, 2).tolist(), "dist", round(dist, 2), flush=True)


if __name__ == "__main__":
    main()
