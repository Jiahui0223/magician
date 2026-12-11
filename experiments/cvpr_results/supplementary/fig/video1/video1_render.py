"""Supplementary Video 1 panel renderer (magician env, light GPU rasterisation; read-only: no model inference, nothing re-simulated).
User 2026-11-20: left = Seen2Map, right = MAGICIAN; two versions, both coloured with the Fig. 1 / Fig. 3 first-seen skin (PAL4 bins
0-20 blue | 21-50 green | 51-70 yellow | 71-100 red-orange, texture luminance kept as shading):
  v1  "reconstruction": only surfaces observed so far exist; the virtual camera follows the agent (behind and above the executed
      camera along its smoothed horizontal heading, looking at the surface the agent looks at; offsets scale with the agent's viewing
      distance = median stored depth of its observation), so the map grows step by step from the first view; after step 100 the camera flies out
      and orbits the final map. Unobserved surfaces are never drawn, also when they would occlude observed ones (K-layer
      rasterisation, front-to-back compositing of observed layers only).
  v2  "god's-eye": fixed Fig. 3 view direction (frozen az / el of fig3_render), the whole evaluation-box object is drawn in light grey
      and is painted with the bin colour of the step at which it is first observed; the agent's camera frustum moves along the
      smoothed Fig. 3 path.
First-seen rule = Fig. 1 / Fig. 3 (f1_skin.seen: shadow-map test of the surface point against the STORED depth of the executed view
t = 0..99 and the sensor render at the pose-table pose for t = 100, depth < 70); evaluation box = settings.json scene box x 10.
Timeline (30 fps): intro 24 frames at step 0; 8 frames per step (camera moves from pose n to n+1; surfaces first observed at step n
fade in over 0.5 step once the camera has arrived at pose n); 24 frames hold at step 100; v1: 60 frames fly-out + 240 frames orbit
+ 20 hold; v2: 60 frames hold.
Output: work_dirs/cvpr_results/supplementary/video1/<scene>_s<k>/<version>/<method>/f_<i>.png (panel, ss-downsampled) +
f_<i>.npz (overlay geometry in panel px: smoothed path + visibility, frustum edges + visibility) + timeline.json.
Usage: video1_render.py --scene bridge --start 3 --method V3-T0-D1 --version v1 [--frames 0 50] [--every 1]"""
import argparse, json, os, sys, time, warnings
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
sys.path.insert(0, os.path.join(REPO, "experiments", "cvpr_results", "supplementary", "fig", "fig3"))
import fig3_render as F3  # noqa: E402  (imports render_compare, f1_render_left, f1_skin; read-only)
RC, FL, SK, np, torch = F3.RC, F3.FL, F3.SK, F3.np, F3.torch
from pytorch3d.renderer import FoVPerspectiveCameras, look_at_view_transform, RasterizationSettings, MeshRasterizer  # noqa: E402
from macarons.utility.macarons_utils import adjust_contrast, transpose_channels  # noqa: E402
from PIL import Image  # noqa: E402

torch.set_num_threads(2)
OUT = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "video1")
FIG3 = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "renders", "fig3")
PAL4 = np.array([[0x3B, 0x6F, 0xE0], [0x22, 0xB5, 0x73], [0xF5, 0xB7, 0x00], [0xE4, 0x57, 0x2E]], np.float32) / 255
EDGES = (0, 21, 51, 71, 101)
FPS, PER_STEP, INTRO, HOLD = 30, 8, 24, 24
FLY, ORBIT, END, V2_END = 60, 240, 20, 60
SENSOR_V, SENSOR_HW = 30.0, (256, 456)                               # sensor: fov 60 on the short side, 256 x 456
TARGET_FRAMES = 1200                                                 # real-time clock: ~40 s per video (user 2026-11-21); the playback
                                                                     # speed-up is the smallest integer that fits the slower method
A2RUNS = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "a2_time", "runs")
A2DIR = {"V3-T0-D1": ("OURS-K4D2", "V3-T0-D1"), "MAG-B": ("MAG-B", "MAG-B")}


def timeline(version):
    """per frame: phase, cam_s (camera position in steps), vis_s (reveal clock in steps), u (fly / orbit parameter)."""
    fr = [("intro", 0.0, -0.2 + 0.7 * i / (INTRO - 1), 0.0) for i in range(INTRO)]
    fr += [("steps", i / PER_STEP, max(i / PER_STEP, 0.5), 0.0) for i in range(1, 100 * PER_STEP + 1)]
    fr += [("hold", 100.0, 100.0 + 0.7 * min(1.0, i / 6), 0.0) for i in range(1, HOLD + 1)]
    if version == "v1":
        fr += [("fly", 100.0, 101.0, i / FLY) for i in range(1, FLY + 1)]
        fr += [("orbit", 100.0, 101.0, i / ORBIT) for i in range(1, ORBIT + 1)]
        fr += [("end", 100.0, 101.0, 1.0) for _ in range(END)]
    else:
        fr += [("end", 100.0, 101.0, 1.0) for _ in range(V2_END)]
    return fr


def step_times(scene, start, method):
    """A2 timing replay of the SAME trajectory (EXP8-R2 protocol, one L40S per planner, picks_equal 100/100):
    T_n = sum_{t<n} decision_s[t] = measured planning time until the agent arrives at pose n (T_0 = 0, T_100 = A2 sum_cycle_s)."""
    d, src = A2DIR[method]
    rows = [json.loads(l) for l in open(os.path.join(A2RUNS, d, f"{src}_{scene}_s{start}", "steps.jsonl"))]
    assert [r["t"] for r in rows] == list(range(100)), "A2 steps incomplete"
    assert all(r["pick"] == r["recorded_pick"] for r in rows), "A2 replay deviates from the recorded trajectory"
    return np.concatenate([[0.0], np.cumsum([r["decision_s"] for r in rows])])


def timeline_rt(scene, start, method):
    """real-time version (user 2026-11-21; ~40 s, proportional speed-up): one shared clock; each method advances by ITS OWN measured planning time (the camera moves
    from pose n to n+1 while step n is planned), so the faster planner finishes earlier, holds 0.8 s, flies out and keeps orbiting
    its final map while the other one is still exploring. Video ends one orbit + 20 frames after the slower method's fly-out.
    Per frame: (phase, cam_s, vis_s, u, clock_s)."""
    Ts = {m: step_times(scene, start, m) for m in A2DIR}
    steps_frames = TARGET_FRAMES - (INTRO + HOLD + FLY + ORBIT + END)
    speed = float(np.ceil(max(T[100] for T in Ts.values()) / (steps_frames / FPS)))   # same factor for both methods (proportional)
    fin = {m: INTRO + int(np.ceil(Ts[m][100] / speed * FPS)) for m in Ts}
    n_tot = max(fin.values()) + HOLD + FLY + ORBIT + END
    T, f_fin = Ts[method], fin[method]
    fr = []
    for f in range(n_tot):
        clock = max(0.0, (f - INTRO) / FPS * speed)
        if f < INTRO:
            fr.append(("intro", 0.0, -0.2 + 0.7 * f / (INTRO - 1), 0.0, 0.0))
        elif f < f_fin:
            cs = float(np.interp(clock, T, np.arange(101)))
            fr.append(("steps", cs, max(cs, 0.5), 0.0, clock))
        elif f < f_fin + HOLD:
            fr.append(("hold", 100.0, 100.0 + 0.7 * min(1.0, (f - f_fin + 1) / 6), 0.0, clock))
        elif f < f_fin + HOLD + FLY:
            fr.append(("fly", 100.0, 101.0, (f - f_fin - HOLD + 1) / FLY, clock))
        else:
            fr.append(("orbit", 100.0, 101.0, ((f - f_fin - HOLD - FLY + 1) % ORBIT) / ORBIT, clock))
    return fr, {m: Ts[m].tolist() for m in Ts}, speed


def free_dist(mesh, origin, direction, dev, n=9, fov=6.0):
    """distance from origin along direction to the first surface (any face, no culling): narrow 9 x 9 depth render."""
    R, T = look_at_view_transform(eye=(tuple(map(float, origin)),), at=(tuple(map(float, origin + direction)),), up=((0.0, 1.0, 0.0),), device=dev)
    cam = FoVPerspectiveCameras(R=R, T=T, fov=fov, znear=0.05, zfar=1e4, device=dev)
    rs = RasterizationSettings(image_size=(n, n), blur_radius=0.0, faces_per_pixel=1, cull_backfaces=False, bin_size=0)
    with torch.no_grad():
        z = MeshRasterizer(cameras=cam, raster_settings=rs)(mesh, cameras=cam).zbuf[0, ..., 0]
    z = z[z > 0]
    return float(z.min()) if z.numel() else np.inf


def back_share(mesh, fn, eye, tgt, fov, dev, H=96, W=128):
    """share of visible pixels showing BACK faces (no culling): ~0 inside a closed interior, large behind / outside its walls."""
    cam = make_cam(eye, tgt, fov, 1e4, dev)
    rs = RasterizationSettings(image_size=(H, W), blur_radius=0.0, faces_per_pixel=1, cull_backfaces=False)
    with torch.no_grad():
        p2f = MeshRasterizer(cameras=cam, raster_settings=rs)(mesh, cameras=cam).pix_to_face[0, ..., 0]
    fi = p2f[p2f >= 0]
    if not fi.numel():
        return 0.0
    v, f = mesh.verts_packed(), mesh.faces_packed()
    vc = v[f[fi, 0]] - torch.as_tensor(eye, dtype=torch.float32, device=dev)
    return float(((fn[fi] * vc).sum(1) > 0).float().mean())


def min_filter(a, w):
    r = w // 2
    p = np.concatenate([np.repeat(a[:1], r), a, np.repeat(a[-1:], r)])
    return np.array([p[j:j + w].min() for j in range(len(a))])


def fresh(path):
    """unlink an existing frame before writing: frames of an earlier run may be hard links shared with other frames."""
    if os.path.lexists(path):
        os.remove(path)
    return path


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def gauss_smooth(a, sigma):
    if sigma <= 0:
        return a
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.concatenate([np.repeat(a[:1], r, 0), a, np.repeat(a[-1:], r, 0)])
    return np.stack([np.convolve(p[:, j], k, mode="valid") for j in range(a.shape[1])], 1)


def path_pos(cp, ct, s):
    """position on the smoothed display path at step s (path parameter = step, interpolated along arc length, see sweep_path)."""
    s = np.atleast_1d(np.asarray(s, np.float64))
    return np.stack([np.interp(s, ct, cp[:, j]) for j in range(3)], 1)


def forward_at(Fw, s):
    """executed viewing direction (pose-table R[:, 2]) interpolated between steps (normalised lerp)."""
    s = np.clip(np.atleast_1d(s), 0, 100)
    n0 = np.floor(s).astype(int).clip(0, 100)
    n1 = np.minimum(n0 + 1, 100)
    w = (s - n0)[:, None]
    f = (1 - w) * Fw[n0] + w * Fw[n1]
    return f / np.linalg.norm(f, axis=1, keepdims=True).clip(1e-9)


def frustum_edges(p, f, L, n=24):
    """8 edges (apex -> 4 corners, 4 base sides) of the agent camera frustum glyph, sampled n points each: [8, n, 3]."""
    up = np.array([0.0, 1.0, 0.0])
    r = np.cross(f, up)
    r = r / max(np.linalg.norm(r), 1e-9)
    u = np.cross(r, f)
    tv = np.tan(np.deg2rad(SENSOR_V))
    th = tv * SENSOR_HW[1] / SENSOR_HW[0]
    cs = [p + L * (f + a * th * r + b * tv * u) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    segs = [(p, c) for c in cs] + [(cs[i], cs[(i + 1) % 4]) for i in range(4)]
    w = np.linspace(0, 1, n)[:, None]
    return np.stack([a + (b - a) * w for a, b in segs])


def make_cam(eye, tgt, fov, zfar, dev):
    R, T = look_at_view_transform(eye=(tuple(map(float, eye)),), at=(tuple(map(float, tgt)),), up=((0.0, 1.0, 0.0),), device=dev)
    return FoVPerspectiveCameras(R=R, T=T, fov=float(fov), znear=0.3, zfar=float(zfar), device=dev)


class Raster:
    def __init__(self, mesh, H, W, K, cull, amb, contrast, dev):
        self.mesh, self.H, self.W, self.K, self.cull, self.amb, self.contrast, self.dev = mesh, H, W, K, cull, amb, contrast, dev
        self.nf = int(mesh.faces_packed().shape[0])

    def __call__(self, cam):
        """K layers: texel colour (simulator ambient shading + contrast), world point, view depth, hit."""
        for bs, mf in ((None, max(20000, self.nf // 3)), (128, self.nf)):
            rs = RasterizationSettings(image_size=(self.H, self.W), blur_radius=0.0, faces_per_pixel=self.K, bin_size=bs,
                                       max_faces_per_bin=mf, cull_backfaces=self.cull)
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter("always")
                with torch.no_grad():
                    frag = MeshRasterizer(cameras=cam, raster_settings=rs)(self.mesh, cameras=cam)
            if not any("overflow" in str(w_.message).lower() or "bin size" in str(w_.message).lower() for w_ in wl):
                break
        with torch.no_grad():
            tex = self.mesh.textures.sample_textures(frag)[0]                      # H W K 3
            col = (self.amb * tex).permute(2, 3, 0, 1)                             # K 3 H W
            col = adjust_contrast(col.clamp(0, 1), self.contrast).clamp(0, 1).permute(2, 3, 0, 1)   # H W K 3
            p2f = frag.pix_to_face[0]
            hit = p2f >= 0
            v, f = self.mesh.verts_packed(), self.mesh.faces_packed()
            world = (frag.bary_coords[0][..., None] * v[f[p2f.clamp(min=0)]]).sum(-2)  # H W K 3
            zb = torch.where(hit, frag.zbuf[0], torch.zeros_like(frag.zbuf[0]))
        del frag
        return col, world, zb, hit


def first_seen(pts, obs, upto, dev):
    t1 = torch.full((pts.shape[0],), -1, dtype=torch.long, device=dev)
    for t in range(min(upto, 100) + 1):
        zb, mk, Rt, Tt = obs[t]
        sn = SK.seen(pts, zb, mk, Rt, Tt, dev)
        t1 = torch.where((t1 < 0) & sn, torch.full_like(t1, t), t1)
    return t1


def skin(col, tf, alpha=0.78):
    """f1_compose_v34.skin4 on torch tensors (col in 0..1, tf >= 0)."""
    lum = (col * torch.tensor([0.299, 0.587, 0.114], device=col.device)).sum(-1, keepdim=True)
    b = (torch.bucketize(tf, torch.tensor(EDGES, device=tf.device), right=True) - 1).clamp(0, 3)
    tint = torch.as_tensor(PAL4, device=col.device)[b]
    return ((1 - alpha) * col + alpha * tint * (0.50 + 0.70 * lum)).clamp(0, 1)


def reveal_alpha(tf, vis_s):
    a = ((vis_s - tf.float()) / 0.5).clamp(0, 1)
    return torch.where(tf >= 0, a, torch.zeros_like(a))


def down(img, ss):
    if ss == 1:
        return img
    H, W = img.shape[:2]
    return img.reshape(H // ss, ss, W // ss, ss, -1).mean((1, 3))


def project(cam, q, H, W, dev):
    q = torch.as_tensor(np.asarray(q, np.float64).reshape(-1, 3), dtype=torch.float32, device=dev)
    s = cam.transform_points_screen(q, image_size=((H, W),))[:, :2].cpu().numpy()
    zz = cam.get_world_to_view_transform().transform_points(q)[:, 2].cpu().numpy()
    return s, zz


def visible(xy, zz, zb, tol=0.01):
    """visible = in front of the camera and not behind the displayed surface (empty pixels never occlude)."""
    H, W = zb.shape
    u = np.clip(np.floor(xy[:, 0]).astype(int), 0, W - 1)
    v = np.clip(np.floor(xy[:, 1]).astype(int), 0, H - 1)
    z_ = zb[v, u]
    return (zz > 0) & ((z_ <= 0) | (zz <= z_ * (1 + tol)))


def fit_fov(cam_eye, tgt, pts, aspect_hw, margin=1.06):
    """smallest fov (short side, degrees) that keeps pts in frame for a camera at cam_eye looking at tgt."""
    f = tgt - cam_eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 1.0, 0.0]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    d = pts - cam_eye
    z = d @ f
    ok = z > 1e-3
    x, y = np.abs(d[ok] @ r) / z[ok], np.abs(d[ok] @ u) / z[ok]
    short_is_h = aspect_hw <= 1.0
    tx = x.max() * (aspect_hw if short_is_h else 1.0)
    ty = y.max() * (1.0 if short_is_h else 1.0 / aspect_hw)
    return float(np.rad2deg(2 * np.arctan(margin * max(tx, ty))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--method", required=True, choices=("V3-T0-D1", "MAG-B"))
    ap.add_argument("--version", required=True, choices=("v1", "v2"))
    ap.add_argument("--size", type=int, nargs=2, default=[880, 940], help="panel H W (display px)")
    ap.add_argument("--ss", type=int, default=2)
    ap.add_argument("--K", type=int, default=4, help="v1: rasterised layers (unobserved front layers are skipped)")
    ap.add_argument("--chase", type=float, nargs=4, default=[0.6, 0.45, 0.8, 70.0], help="v1: back, up, look-ahead (x the agent's viewing distance), fov")
    ap.add_argument("--frames", type=int, nargs=2, default=None, help="render frame range [a, b) only (tests)")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--clock", default="rt", choices=("rt", "step"), help="v1: rt = real planning-time clock (default), step = pilot")
    a = ap.parse_args()
    if a.version == "v2":
        a.clock = "step"
    dev = torch.device("cuda")
    tag = f"{a.scene}_s{a.start}"
    out = os.path.join(OUT, tag, a.version + ("_rt" if a.clock == "rt" else ""), a.method)
    os.makedirs(out, exist_ok=True)
    f3 = np.load(os.path.join(FIG3, f"f3_{tag}.npz"))
    m3 = json.loads(str(f3["meta"]))
    cull = bool(m3["cull"])
    params, sj, mesh = FL.load_scene(a.scene, dev)
    FL.pad_texture(mesh, 0.75)
    amb, contrast = params.ambient_light_intensity, float(sj["camera"]["contrast_factor"])
    lo_t, hi_t = (torch.as_tensor(10.0 * np.asarray(sj["scene"][b]), dtype=torch.float32, device=dev) for b in ("x_min", "x_max"))
    mesh_roi, kept = F3.roi_mesh(mesh, lo_t, hi_t)
    pt = F3.pose_table(a.scene)
    lut = {tuple(int(x) for x in r): j for j, r in enumerate(pt["idx"])}
    # both methods' paths (shared unit and orbit framing); this run renders a.method
    recs, Cs, sms, Fws = {}, {}, {}, {}
    for lab, src in F3.METHODS:
        rec = RC.load_record(F3.record_dir(a.scene, src), a.scene, a.start)
        js = [lut[tuple(int(x) for x in key)] for key in rec["keys"]]
        recs[src], Cs[src] = rec, np.array([pt["C"][j] for j in js], np.float64)
        sms[src] = F3.smooth(Cs[src])
        Fws[src] = np.array([np.asarray(pt["R"][j])[:, 2] for j in js], np.float64)
    unit = min(sms[s][5] for s in sms)
    ctr = 0.5 * (10.0 * np.asarray(sj["scene"]["x_min"]) + 10.0 * np.asarray(sj["scene"]["x_max"]))
    for s in Fws:                                                       # sanity: executed cameras look towards the object
        d = ctr - Cs[s]
        print("forward . (box centre - C) > 0 share", s, round(float(((Fws[s] * d).sum(1) > 0).mean()), 3), "unit", round(unit, 3), flush=True)
    rec, cp, ct, Fw = recs[a.method], sms[a.method][0], sms[a.method][1], Fws[a.method]
    obs, _, guard = RC.observations(rec, a.scene, a.start, mesh, pt, lut, dev)
    Hd, Wd = a.size
    H, W = Hd * a.ss, Wd * a.ss
    if a.clock == "rt":
        frames, Tsteps, speed = timeline_rt(a.scene, a.start, a.method)
    else:
        frames, Tsteps, speed = [f_ + (None,) for f_ in timeline(a.version)], None, None
    rng = range(len(frames)) if a.frames is None else range(a.frames[0], min(a.frames[1], len(frames)))
    # ROI sample (vertices inside the box) for framing
    v_all = mesh_roi.verts_packed()
    inb = ((v_all >= lo_t) & (v_all <= hi_t)).all(-1)
    vs = v_all[inb].cpu().numpy()
    vs = vs[np.random.default_rng(0).choice(len(vs), min(20000, len(vs)), replace=False)]
    lo_np, hi_np = lo_t.cpu().numpy(), hi_t.cpu().numpy()
    zfar = 4 * float(np.linalg.norm(hi_np - lo_np)) + 2 * params.zfar
    # overview camera = Fig. 3 frozen direction (az / el), fitted to the ROI + both smoothed paths for the panel aspect
    eye0, tgt0, dist0, rad0, _, _ = F3.camera(sj, [Cs[s] for s in Cs], m3["az"], m3["el"], m3["margin"], m3["focus"], m3["shift"], m3["fov"], dev)
    fitpts = np.concatenate([vs] + [sms[s][0] for s in sms])
    fov0 = fit_fov(eye0, tgt0, fitpts, Hd / Wd, 1.04)
    meta = {"scene": a.scene, "start": a.start, "method": a.method, "version": a.version, "size": [Hd, Wd], "ss": a.ss, "K": a.K, "cull": cull,
            "unit": unit, "chase": a.chase, "overview": {"az": m3["az"], "el": m3["el"], "eye": eye0.tolist(), "tgt": tgt0.tolist(), "fov": fov0},
            "fps": FPS, "per_step": PER_STEP, "cov": rec["cov"].tolist(), "final": rec["final"], "record": rec["record"], "guard": guard,
            "roi_mesh_face_share": kept, "clock": {"mode": a.clock, "speed": speed, "T_steps": Tsteps,
                                                  "source": "A2 decision_s, work_dirs/cvpr_results/supplementary/a2_time/runs"},
            "frames": [{"phase": p, "cam_s": cs, "vis_s": vs_, "u": u, "clock": c} for p, cs, vs_, u, c in frames]}
    json.dump(meta, open(os.path.join(out, "timeline.json"), "w"))
    t0 = time.time()
    if a.version == "v2":
        cam = make_cam(eye0, tgt0, fov0, zfar, dev)
        rgb, hit, world, zb, _ = RC.render_view(mesh_roi, amb, contrast, cam, H, W, dev, cull)
        roi = hit & ((world >= lo_t) & (world <= hi_t)).all(-1)
        tf = torch.full(roi.shape, -1, dtype=torch.long, device=dev)
        tf[roi] = first_seen(world[roi], obs, 100, dev)
        lum = (rgb * torch.tensor([0.299, 0.587, 0.114], device=dev)).sum(-1, keepdim=True)
        ghost = (0.80 + 0.15 * lum).expand(-1, -1, 3)
        sk = skin(rgb, tf.clamp(min=0))
        zb_np = zb.cpu().numpy()
        cxy, cz = project(cam, cp, H, W, dev)
        cvis = visible(cxy, cz, zb_np)
        for i in rng[::a.every]:
            ph, cs, vs_, u = frames[i][:4]
            al = (reveal_alpha(tf, vs_) * roi)[..., None]
            img = torch.where(roi[..., None], ghost * (1 - al) + sk * al, torch.ones_like(rgb))
            Image.fromarray((down(img.cpu().numpy(), a.ss) * 255).round().astype(np.uint8)).save(fresh(os.path.join(out, f"f_{i:05d}.png")), compress_level=1)
            p = path_pos(cp, ct, cs)[0]
            fe = frustum_edges(p, forward_at(Fw, cs)[0], 0.9 * unit)
            fxy, fz = project(cam, fe.reshape(-1, 3), H, W, dev)
            np.savez_compressed(fresh(os.path.join(out, f"f_{i:05d}.npz")), path_xy=cxy / a.ss, path_t=ct, path_vis=cvis, path_z=cz,
                                fr_xy=fxy.reshape(8, -1, 2) / a.ss, fr_vis=visible(fxy, fz, zb_np).reshape(8, -1), fr_z=fz.reshape(8, -1),
                                pos_xy=project(cam, p, H, W, dev)[0][0] / a.ss)
            if i % 100 == 0:
                print("v2 frame", i, "of", len(frames), round(time.time() - t0, 1), "s", flush=True)
    else:
        rast = Raster(mesh_roi, H, W, a.K, cull, amb, contrast, dev)
        back, upo, ahead, fov_c = a.chase
        # chase camera track over all frames (smoothed); fly-out + orbit after step 100
        cs_all = np.array([f_[1] for f_ in frames])
        P = path_pos(cp, ct, cs_all)
        Fd = gauss_smooth(forward_at(Fw, cs_all), 10.0)
        Fd /= np.linalg.norm(Fd, axis=1, keepdims=True)
        Fh = Fd * np.array([1.0, 0.0, 1.0])                               # horizontal heading: the camera stays behind and ABOVE the agent
        nh = np.linalg.norm(Fh, axis=1)
        for j in range(len(Fh)):
            Fh[j] = Fh[j] / nh[j] if nh[j] > 0.2 else (Fh[j - 1] if j else np.array([1.0, 0.0, 0.0]))
        # viewing distance of the agent = median stored depth of its observation (< 70); the follow camera scales with it, so it pulls
        # back when the agent looks at far surfaces and comes close in tight interiors
        dv = np.array([float(np.median(o[0][o[1] & (o[0] < 70)])) if (o[1] & (o[0] < 70)).any() else 2.0 * unit for o in obs])
        diag = float(np.linalg.norm(hi_np - lo_np))
        dvf = np.maximum(gauss_smooth(np.interp(np.clip(cs_all, 0, 100), np.arange(101), dv)[:, None], 8.0), 0.12 * diag)  # floor: 12 % of the box
        eye_des = P - back * dvf * Fh + upo * dvf * np.array([0.0, 1.0, 0.0])
        tgt_c = gauss_smooth(P + ahead * dvf * Fd, 4.0)
        if cull:
            # interiors (user 2026-11-21: the pilot's follow camera left the room in 53-72 % of the Barts frames): keep the camera inside
            # free space -- cast a ray from the agent to the wanted eye and stop `margin` before the first surface; the ratio is
            # min-filtered (+-12 frames) before a narrower Gaussian, so the camera comes in BEFORE a wall and never passes through it
            off = eye_des - P
            L = np.linalg.norm(off, axis=1).clip(1e-6)
            margin = 0.3 * unit
            r, cache = np.ones(len(P)), {}
            for j in range(len(P)):
                key = tuple(np.round(np.r_[P[j], off[j]], 4))
                if key not in cache:
                    cache[key] = free_dist(mesh_roi, P[j], off[j] / L[j], dev)
                r[j] = np.clip((cache[key] - margin) / L[j], 0.0, 1.0)
            rs_ = gauss_smooth(min_filter(r, 25)[:, None], 3.0)[:, 0]
            eye_c = P + rs_[:, None] * off
            fn = torch.cross(mesh_roi.verts_packed()[mesh_roi.faces_packed()[:, 1]] - mesh_roi.verts_packed()[mesh_roi.faces_packed()[:, 0]],
                             mesh_roi.verts_packed()[mesh_roi.faces_packed()[:, 2]] - mesh_roi.verts_packed()[mesh_roi.faces_packed()[:, 0]], dim=1)
            chk = [j for j, f_ in enumerate(frames) if f_[0] in ("intro", "steps", "hold")][::6]
            bsh = np.array([back_share(mesh_roi, fn, eye_c[j], tgt_c[j], fov_c, dev) for j in chk])
            bsh_old = np.array([back_share(mesh_roi, fn, gauss_smooth(eye_des, 4.0)[j], tgt_c[j], fov_c, dev) for j in chk])
            meta["follow_camera_check"] = {"frames_checked": len(chk), "back_share_gt_0.3_without_clamp": float((bsh_old > 0.3).mean()),
                                           "back_share_gt_0.3": float((bsh > 0.3).mean()), "back_share_max": float(bsh.max()),
                                           "clamp_ratio_median": float(np.median(rs_)), "clamp_ratio_p10": float(np.percentile(rs_, 10))}
            print("follow camera check", json.dumps(meta["follow_camera_check"]), flush=True)
        else:
            eye_c = gauss_smooth(eye_des, 4.0)
        meta["view_dist_by_step"] = dv.round(3).tolist()
        # orbit: around the ROI centre at the overview elevation; distance / fov fixed so the ROI fits at every azimuth
        tgt_o = tgt0
        d_o = float(np.linalg.norm(eye0 - tgt0))
        el = np.deg2rad(m3["el"])
        az0 = np.arctan2(eye0[2] - tgt0[2], eye0[0] - tgt0[0])
        orbit_eye = lambda u: tgt_o + d_o * np.array([np.cos(el) * np.cos(az0 + 2 * np.pi * u), np.sin(el), np.cos(el) * np.sin(az0 + 2 * np.pi * u)])  # noqa: E731
        fov_o = max(fit_fov(orbit_eye(u), tgt_o, vs, Hd / Wd, 1.06) for u in np.linspace(0, 1, 37))
        meta["orbit"] = {"dist": d_o, "fov": fov_o, "el": m3["el"], "az0_deg": float(np.rad2deg(az0))}
        json.dump(meta, open(os.path.join(out, "timeline.json"), "w"))
        i_fly0 = next(j for j, f_ in enumerate(frames) if f_[0] == "fly")
        e_end, t_end = eye_c[i_fly0 - 1], tgt_c[i_fly0 - 1]
        done = {}
        for i in rng[::a.every]:
            ph, cs, vs_, u = frames[i][:4]
            if ph == "fly":
                w = smoothstep(u)
                eye, tgt, fov = (1 - w) * e_end + w * orbit_eye(0.0), (1 - w) * t_end + w * tgt_o, (1 - w) * fov_c + w * fov_o
            elif ph in ("orbit", "end") and i >= i_fly0:
                uu = (u if a.clock == "rt" else smoothstep(u)) if ph == "orbit" else 1.0
                eye, tgt, fov = orbit_eye(uu), tgt_o, fov_o
            else:
                eye, tgt, fov = eye_c[i], tgt_c[i], fov_c
            fkey = tuple(np.round(np.r_[eye, tgt, fov, min(vs_, 101.0), cs, Fd[i] if i < i_fly0 else 0.0, dvf[i, 0] if i < i_fly0 else 0.0], 5))
            if fkey in done:                                                   # identical frame (hold, orbit loop): hard link
                for ext in ("png", "npz"):
                    dst = os.path.join(out, f"f_{i:05d}.{ext}")
                    if os.path.exists(dst):
                        os.remove(dst)
                    os.link(os.path.join(out, f"f_{done[fkey]:05d}.{ext}"), dst)
                continue
            done[fkey] = i
            cam = make_cam(eye, tgt, fov, zfar, dev)
            col, world, zb, hit = rast(cam)
            inroi = hit & ((world >= lo_t) & (world <= hi_t)).all(-1)
            tf = torch.full(hit.shape, -1, dtype=torch.long, device=dev)
            if inroi.any():
                tf[inroi] = first_seen(world[inroi], obs, int(np.floor(vs_)), dev)
            al = reveal_alpha(tf, vs_) * inroi                                     # H W K
            sk = skin(col, tf.clamp(min=0))
            img = torch.zeros(H, W, 3, device=dev)
            trans = torch.ones(H, W, device=dev)
            dz = torch.zeros(H, W, device=dev)
            for k in range(a.K):
                img += (trans * al[..., k])[..., None] * sk[:, :, k]
                dz = torch.where((dz <= 0) & (al[..., k] >= 0.5), zb[..., k], dz)
                trans = trans * (1 - al[..., k])
            img += trans[..., None]                                                # white background
            Image.fromarray((down(img.cpu().numpy(), a.ss) * 255).round().astype(np.uint8)).save(fresh(os.path.join(out, f"f_{i:05d}.png")), compress_level=1)
            dz_np = dz.cpu().numpy()
            cxy, cz = project(cam, cp, H, W, dev)
            p = path_pos(cp, ct, cs)[0]
            # glyph size follows the actual camera distance (the wall clamp can bring the camera right behind the agent)
            Lg = min(0.07 * float(dvf[i, 0]), 0.12 * float(np.linalg.norm(eye_c[i] - P[i])))
            fe = frustum_edges(p, Fd[i], max(Lg, 1e-3)) if i < i_fly0 else frustum_edges(p, forward_at(Fw, cs)[0], 0.5 * unit)
            fxy, fz = project(cam, fe.reshape(-1, 3), H, W, dev)
            pxy, pz = project(cam, p, H, W, dev)
            np.savez_compressed(fresh(os.path.join(out, f"f_{i:05d}.npz")), path_xy=cxy / a.ss, path_t=ct, path_vis=visible(cxy, cz, dz_np), path_z=cz,
                                fr_xy=fxy.reshape(8, -1, 2) / a.ss, fr_vis=visible(fxy, fz, dz_np).reshape(8, -1), fr_z=fz.reshape(8, -1), pos_xy=pxy[0] / a.ss,
                                pos_front=bool(pz[0] > 0))
            if i % 50 == 0:
                print("v1 frame", i, "of", len(frames), ph, "cam_s", round(cs, 2), round(time.time() - t0, 1), "s", flush=True)
    if a.frames is None and a.every == 1:                                  # full run: drop stale frames of a longer earlier timeline
        for fn_ in os.listdir(out):
            if fn_.startswith("f_") and int(fn_[2:7]) >= len(frames):
                os.remove(os.path.join(out, fn_))
    print("done", out, len(rng), "frames", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
