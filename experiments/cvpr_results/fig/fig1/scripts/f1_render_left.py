"""Fig. 1 (teaser), left panel: real textured render of one Macarons++ scene + the executed 100-step trajectory of our system
(V3-T0-D1, Table 1 episode; poses read from the stored svc records, nothing is re-simulated).
magician env, light GPU rasterisation only, read-only.

Per azimuth it writes work_dirs/cvpr_results/figs/fig1/left/<scene>_s<k>_<tag>_az<az>.npz with
  rgb [H,W,3] uint8, alpha [H,W] bool (mesh hit), zbuf [H,W] (view depth, 0 = background),
  traj_xy [101,2] / traj_z [101] (projected camera centres, view depth), traj_vis [101] (centre in front of the surface),
  seg_xy [100,S,2] / seg_vis [100,S] (densely sampled segments + per-sample visibility vs zbuf),
  frus_xy [101,5,2] / frus_vis [101,5] (camera centre + 4 image corners of every executed pose), cov [101] (official coverage)
and a quick preview jpg next to it (fig1/assets/left_preview/).
Usage: f1_render_left.py --scene redeemer --start 3 --az 0 45 90 ... [--elev 25] [--fov 35] [--margin 1.15] [--size 540 960] [--ss 1]"""
import argparse, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
sys.path.insert(0, os.path.join(REPO, "experiments", "exp3b_macaronspp_transfer"))
import m_magician_replay as RP  # noqa: E402
np, torch, P = RP.np, RP.torch, RP.P
from macarons.utility.macarons_utils import adjust_contrast, transpose_channels  # noqa: E402
from pytorch3d.renderer import (FoVPerspectiveCameras, look_at_view_transform, RasterizationSettings, MeshRasterizer,  # noqa: E402
                                MeshRendererWithFragments, SoftPhongShader, AmbientLights)
from PIL import Image  # noqa: E402

OUT = os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig1", "left")
PREV = os.path.join(os.path.dirname(HERE), "assets", "left_preview")
RUN = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "g3", "closed_loop", "outdoor", "V3-T0-D1", "V2M")
EPI = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "episodes", "V3-T0-D1")


def load_scene(scene, dev):
    params = RP.load_params(os.path.join(P.MAGICIAN_CLEAN_ROOT, "configs", "macarons", "macarons_default_training_config.json"))
    sdir = P.scene_dir(scene)
    sj = json.load(open(os.path.join(sdir, "settings.json")))
    obj = sorted(glob.glob(os.path.join(sdir, "*.obj")))[0]
    mesh = RP.load_scene(obj, params.scene_scale_factor, dev, mirror=False, mirrored_axis=None)
    return params, sj, mesh


def pad_texture(mesh, texels=0.75):
    """display only: UV inset against atlas seams. The photogrammetry atlas packs every triangle as its own small patch separated by
    dark lines; bilinear sampling at a triangle's edge picks those separators up and draws dark lines along every mesh edge at high
    resolution. Each face corner's UV is moved `texels` texels towards the face's UV centroid (per-corner copies, so faces stay
    independent); the texture image and the geometry are unchanged. Returns the median inset as a fraction of the corner-centroid distance."""
    from pytorch3d.renderer import TexturesUV
    tx = mesh.textures
    if not isinstance(tx, TexturesUV):
        return 0.0
    fu = tx.faces_uvs_padded()[0]                                    # [F,3]
    vu = tx.verts_uvs_padded()[0]                                    # [V,2]
    Ht, Wt = tx.maps_padded().shape[1:3]
    uv = vu[fu]                                                      # [F,3,2]
    c = uv.mean(1, keepdim=True)
    d = uv - c
    px = d * torch.tensor([Wt, Ht], device=d.device, dtype=d.dtype)
    n = px.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    s = (1 - texels / n).clamp(min=0.0)
    uv2 = (c + d * s).reshape(-1, 2)
    F = fu.shape[0]
    fu2 = torch.arange(3 * F, device=fu.device).reshape(F, 3)
    mesh.textures = TexturesUV(maps=tx.maps_padded(), faces_uvs=fu2[None], verts_uvs=uv2[None], padding_mode=tx.padding_mode,
                               align_corners=tx.align_corners, sampling_mode=tx.sampling_mode)
    return float((1 - s).median())


def crop_mesh(mesh, sj, scale, seed=0, floor=None):
    """V4.1 'island' (display only): keep the faces whose centroid lies inside an organic blob around the evaluation box in x-z
    (ellipse with the box's half extents x scale, radius modulated by two low-frequency harmonics). Texture / UVs unchanged."""
    from pytorch3d.renderer import TexturesUV
    from pytorch3d.structures import Meshes
    lo, hi = 10.0 * np.asarray(sj["scene"]["x_min"]), 10.0 * np.asarray(sj["scene"]["x_max"])
    cx, cz = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[2] + hi[2])
    rx, rz = scale * 0.5 * (hi[0] - lo[0]), scale * 0.5 * (hi[2] - lo[2])
    v, f = mesh.verts_packed(), mesh.faces_packed()
    c = v[f].mean(1)
    dx, dz = (c[:, 0] - cx) / rx, (c[:, 2] - cz) / rz
    th = torch.atan2(dz, dx)
    rng = np.random.default_rng(seed)
    p1, p2 = rng.uniform(0, 2 * np.pi, 2)
    r = 1.0 + 0.07 * torch.sin(3 * th + float(p1)) + 0.04 * torch.sin(5 * th + float(p2))
    keep = (dx ** 2 + dz ** 2).sqrt() <= r
    if floor is not None:                                                # optional: drop everything lower than box bottom - floor
        keep &= c[:, 1] >= lo[1] - floor
    tx = mesh.textures
    out = Meshes(verts=[v], faces=[f[keep]],
                 textures=TexturesUV(maps=tx.maps_padded(), faces_uvs=[tx.faces_uvs_padded()[0][keep]], verts_uvs=[tx.verts_uvs_padded()[0]],
                                     padding_mode=tx.padding_mode, align_corners=tx.align_corners, sampling_mode=tx.sampling_mode))
    return out, float(keep.float().mean())


def trajectory(scene, k):
    """R [101,3,3], T [101,3], centre [101,3] of the executed poses t = 0..100 (t = 100 from the legal set stored at t = 99)."""
    ep = json.load(open(os.path.join(EPI, f"{scene}_s{k}.json")))
    keys = [json.loads(x) if isinstance(x, str) else x for x in ep["executed_keys"]]
    Rs, Ts, Cs = [], [], []
    for t in range(100):
        z = np.load(os.path.join(RUN, "svc", f"V2M_{scene}_s{k}_r0", f"svc_{scene}_s{k}_t{t}.npz"))
        assert list(z["pose_idx"]) == list(keys[t]), (t, z["pose_idx"], keys[t])
        Rs.append(z["R"]); Ts.append(z["T"]); Cs.append(z["cam_center"])
    j = [i for i, li in enumerate(z["legal_idx"]) if list(li) == list(keys[100])]
    assert len(j) == 1, "t = 100 pose not in the legal set of t = 99"
    Rs.append(z["legal_R"][j[0]]); Ts.append(z["legal_T"][j[0]]); Cs.append(z["legal_center"][j[0]])
    return np.array(Rs, np.float64), np.array(Ts, np.float64), np.array(Cs, np.float64), np.array(ep["coverage_official"], np.float64)


def smooth_path(C, n=24, alpha=0.5):
    """Display curve of the executed trajectory: centripetal Catmull-Rom (alpha 0.5: no cusps, no self-intersection within a span)
    through the DISTINCT consecutive camera positions (in-place rotations collapse). Every executed position lies on the curve.
    Returns points [M,3] and the episode step of each point [M] (for the time colouring: a span from position j to j+1 runs from
    the last step spent at j to the first step at j+1)."""
    keep = [0] + [i for i in range(1, len(C)) if np.linalg.norm(C[i] - C[i - 1]) > 1e-6]
    P = C[keep]
    t_in = np.array(keep, np.float64)
    t_out = np.array([keep[j + 1] - 1 if j + 1 < len(keep) else len(C) - 1 for j in range(len(keep))], np.float64)
    Q = np.concatenate([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])               # reflected end points
    pts, ts = [], []
    for j in range(len(P) - 1):
        p0, p1, p2, p3 = Q[j], Q[j + 1], Q[j + 2], Q[j + 3]
        k0 = 0.0
        k1 = k0 + np.linalg.norm(p1 - p0) ** alpha
        k2 = k1 + np.linalg.norm(p2 - p1) ** alpha
        k3 = k2 + np.linalg.norm(p3 - p2) ** alpha
        u = np.linspace(k1, k2, n, endpoint=(j == len(P) - 2))[:, None]
        A1 = (k1 - u) / (k1 - k0) * p0 + (u - k0) / (k1 - k0) * p1
        A2 = (k2 - u) / (k2 - k1) * p1 + (u - k1) / (k2 - k1) * p2
        A3 = (k3 - u) / (k3 - k2) * p2 + (u - k2) / (k3 - k2) * p3
        B1 = (k2 - u) / (k2 - k0) * A1 + (u - k0) / (k2 - k0) * A2
        B2 = (k3 - u) / (k3 - k1) * A2 + (u - k1) / (k3 - k1) * A3
        pts.append((k2 - u) / (k2 - k1) * B1 + (u - k1) / (k2 - k1) * B2)
        f = ((u - k1) / (k2 - k1))[:, 0]
        ts.append(t_out[j] + f * (t_in[j + 1] - t_out[j]))
    return np.concatenate(pts), np.concatenate(ts)


def chaikin_path(C, it=5):
    """Display curve of the executed trajectory: Chaikin corner cutting (-> quadratic B-spline) of the polyline through the DISTINCT
    consecutive camera positions, end points kept. The curve stays inside the convex hull of every 3 consecutive positions (no
    overshoot, no loops at back-and-forth moves); it rounds each corner instead of passing exactly through it. Time (episode step)
    is cut the same way, so the colour still follows the step (each position carries the middle of the steps spent there; a repeated
    control point would bring the sharp corner back, so positions are not duplicated)."""
    keep = [0] + [i for i in range(1, len(C)) if np.linalg.norm(C[i] - C[i - 1]) > 1e-6]
    t_in = np.array(keep, np.float64)
    t_out = np.array([keep[j + 1] - 1 if j + 1 < len(keep) else len(C) - 1 for j in range(len(keep))], np.float64)
    T = 0.5 * (t_in + t_out)
    T[0], T[-1] = 0.0, float(len(C) - 1)
    X = np.concatenate([C[keep], T[:, None]], 1)
    for _ in range(it):
        q = 0.75 * X[:-1] + 0.25 * X[1:]
        r = 0.25 * X[:-1] + 0.75 * X[1:]
        X = np.concatenate([X[:1], np.stack([q, r], 1).reshape(-1, X.shape[1]), X[-1:]])
    return X[:, :3], X[:, 3]


def fillet_path(C, frac=0.38, n=14, tol=1e-3, sharp_steps=()):
    """Display curve of the executed trajectory.
    1. distinct consecutive camera positions (in-place rotations collapse into one position);
    2. one-step out-and-back moves A -> B -> A are not drawn (the curve stays at A; 4 such moves on redeemer s3): on the 6-neighbour
       pose grid they would be a spur whose round end sticks out of the band;
    3. every remaining corner is rounded by a quadratic Bezier (cut points at `frac` x the shorter adjacent segment, control point =
       the camera position), except positions holding a step in `sharp_steps` (kept exact, e.g. the highlighted decision camera).
    Straight-through positions and the end points lie exactly on the curve; rounded corners pass ~0.15 segment inside the position.
    Each position carries the middle of the steps spent there (time colouring).
    Returns points [M,3], step per point [M], and per run (position, first step, last step, on_curve)."""
    runs = []
    for i in range(len(C)):
        if runs and np.linalg.norm(C[i] - runs[-1][0]) <= tol:
            runs[-1][2] = i
        else:
            runs.append([C[i], i, i])
    removed = 0
    j = 1
    while j < len(runs) - 1:
        if np.linalg.norm(runs[j - 1][0] - runs[j + 1][0]) <= tol and not any(runs[j][1] <= s <= runs[j][2] for s in sharp_steps):
            runs[j - 1][2] = runs[j + 1][2]
            del runs[j:j + 2]
            removed += 1
            j = max(1, j - 1)
        else:
            j += 1
    P = np.array([r[0] for r in runs])
    T = np.array([0.5 * (r[1] + r[2]) for r in runs], np.float64)
    T[0], T[-1] = 0.0, float(len(C) - 1)
    on = [True] * len(runs)
    pts, ts = [P[0]], [T[0]]
    for j in range(1, len(P) - 1):
        a, b = P[j - 1] - P[j], P[j + 1] - P[j]
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        cos = float(a @ b / (la * lb))
        sharp = any(runs[j][1] <= s <= runs[j][2] for s in sharp_steps)
        if cos < -0.985 or sharp:                                       # a, b point away from P[j]: straight on = cos -1
            pts.append(P[j]); ts.append(T[j])
            continue
        on[j] = False
        cut = frac * min(la, lb)
        A, B = P[j] + a / la * cut, P[j] + b / lb * cut
        tA, tB = T[j] + (T[j - 1] - T[j]) * cut / la, T[j] + (T[j + 1] - T[j]) * cut / lb
        u = np.linspace(0, 1, n)[:, None]
        pts += list((1 - u) ** 2 * A + 2 * u * (1 - u) * P[j] + u ** 2 * B)
        ts += list(((1 - u) ** 2 * tA + 2 * u * (1 - u) * T[j] + u ** 2 * tB)[:, 0])
    pts.append(P[-1]); ts.append(T[-1])
    pts, ts = np.array(pts), np.array(ts)
    out_p, out_t = [pts[0]], [ts[0]]                                   # densify straight runs (smooth colour)
    for i in range(1, len(pts)):
        m = max(1, int(np.ceil(np.linalg.norm(pts[i] - pts[i - 1]) / 0.5)))
        f = np.linspace(0, 1, m + 1)[1:, None]
        out_p += list(pts[i - 1] + (pts[i] - pts[i - 1]) * f)
        out_t += list(ts[i - 1] + (ts[i] - ts[i - 1]) * f[:, 0])
    info = [(int(r[1]), int(r[2]), bool(o)) for r, o in zip(runs, on)]
    return np.array(out_p), np.array(out_t), info, removed


def sweep_path(C, frac=0.5, rmax_steps=2.0, n=24, tol=1e-3, sharp_steps=()):
    """V4.3 display curve (user 2026-11-14: rounder corners). Same input clean-up as fillet_path (distinct positions, one-step
    out-and-back spurs not drawn), then
    1. straight-through positions are dropped, so a straight run of several grid steps is ONE segment of the corner polygon;
    2. every corner is rounded by a cubic Bezier from A (on the incoming segment) to B (on the outgoing one); the cut on each side is
       `frac` x THAT segment (not the shorter one), capped at `rmax_steps` grid steps, so long runs meet in wide arcs and one-step
       staircases become a smooth wave; with frac 0.5 neighbouring arcs meet at segment midpoints (tangent-continuous);
       inner control points at 0.55 of the way to the corner (close to a circular arc for equal cuts);
    3. positions holding a step in `sharp_steps` stay exact corners.
    The display curve no longer passes through rounded corners: the per-position distance to the curve is returned (in grid steps).
    Time colour: the step of a curve point is interpolated along the arc length of the cleaned polyline (cuts mapped 1:1).
    Returns points [M,3], step [M], run info (first step, last step, on_curve), n spurs removed, dev [len(C)] (grid steps), step size."""
    runs = []
    for i in range(len(C)):
        if runs and np.linalg.norm(C[i] - runs[-1][0]) <= tol:
            runs[-1][2] = i
        else:
            runs.append([C[i], i, i])
    removed = 0
    j = 1
    while j < len(runs) - 1:
        if np.linalg.norm(runs[j - 1][0] - runs[j + 1][0]) <= tol and not any(runs[j][1] <= s <= runs[j][2] for s in sharp_steps):
            runs[j - 1][2] = runs[j + 1][2]
            del runs[j:j + 2]
            removed += 1
            j = max(1, j - 1)
        else:
            j += 1
    P = np.array([r[0] for r in runs])
    T = np.array([0.5 * (r[1] + r[2]) for r in runs], np.float64)
    T[0], T[-1] = 0.0, float(len(C) - 1)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    step = float(np.median(seg)) if len(seg) else 1.0
    S = np.concatenate([[0.0], np.cumsum(seg)])                          # arc length of the cleaned polyline at each position
    keep = [0]
    for j in range(1, len(P) - 1):
        a, b = P[j - 1] - P[j], P[j + 1] - P[j]
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        sharp = any(runs[j][1] <= s <= runs[j][2] for s in sharp_steps)
        if cos >= -0.985 or sharp:
            keep.append(j)
    keep.append(len(P) - 1)
    V, SV = P[keep], S[keep]
    sharpV = [any(runs[j][1] <= s <= runs[j][2] for s in sharp_steps) for j in keep]
    pts, ss = [V[0]], [SV[0]]
    rmax = rmax_steps * step
    for j in range(1, len(V) - 1):
        if sharpV[j]:
            pts.append(V[j]); ss.append(SV[j])
            continue
        a, b = V[j - 1] - V[j], V[j + 1] - V[j]
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        ca = min(frac * la * (1.0 if not sharpV[j - 1] else 2.0), rmax, 0.999 * la)
        cb = min(frac * lb * (1.0 if not sharpV[j + 1] else 2.0), rmax, 0.999 * lb)
        A, B = V[j] + a / la * ca, V[j] + b / lb * cb
        k = 0.55
        c1, c2 = A + k * (V[j] - A), B + k * (V[j] - B)
        u = np.linspace(0, 1, n)[:, None]
        pts += list((1 - u) ** 3 * A + 3 * u * (1 - u) ** 2 * c1 + 3 * u ** 2 * (1 - u) * c2 + u ** 3 * B)
        ss += list(SV[j] - ca + (ca + cb) * u[:, 0])
    pts.append(V[-1]); ss.append(SV[-1])
    pts, ss = np.array(pts), np.array(ss)
    out_p, out_s = [pts[0]], [ss[0]]                                     # densify straight parts (smooth colour)
    for i in range(1, len(pts)):
        m = max(1, int(np.ceil(np.linalg.norm(pts[i] - pts[i - 1]) / 0.5)))
        f = np.linspace(0, 1, m + 1)[1:, None]
        out_p += list(pts[i - 1] + (pts[i] - pts[i - 1]) * f)
        out_s += list(ss[i - 1] + (ss[i] - ss[i - 1]) * f[:, 0])
    out_p, out_s = np.array(out_p), np.array(out_s)
    out_t = np.interp(out_s, S, T)
    # V4.4 fix (user 2026-11-15): distance / snap point of a position are taken on ITS OWN part of the curve (arc length within the
    # largest corner cut of the run's polyline position), not on the whole curve: the path revisits places, and the nearest curve point
    # can belong to a much later step (Alhambra s1 step 33 snapped onto the step-95 band in V4.3).
    run_of = np.zeros(len(C), int)
    for j, r in enumerate(runs):
        run_of[r[1]:r[2] + 1] = j
    win = (rmax_steps + 0.6) * step
    snap = np.zeros_like(C)
    for i in range(len(C)):
        m = np.abs(out_s - S[run_of[i]]) <= win
        q = out_p[m]
        snap[i] = q[np.argmin(np.linalg.norm(q - C[i], axis=1))]
    dev_ = np.linalg.norm(snap - C, axis=1) / step
    on = [bool(dev_[r[1]] <= 0.02) for r in runs]
    info = [(int(r[1]), int(r[2]), o) for r, o in zip(runs, on)]
    sweep_path.snap = snap                                               # local snap points [len(C),3] (read by f1_render_cams --snap)
    return out_p, out_t, info, removed, dev_, step


def camera_glyph(R, T, size):
    """A small 3D camera model at pose (R, T) (PyTorch3D: view = world @ R + T; camera axes in world = columns of R; +z = viewing
    direction): body box behind the optical centre, a viewfinder on top, a flared lens barrel along +z with a glass front.
    Returns faces (list of [k,3] world polygons, outward winding not assumed) and kinds (0 body, 1 viewfinder, 2 lens, 3 glass) and
    the part centre of each face (for orienting normals outwards)."""
    R = np.asarray(R, np.float64)
    C = -np.asarray(T, np.float64) @ R.T
    X, Y, Z = R[:, 0], R[:, 1], R[:, 2]
    w = lambda p: C + size * (p[0] * X + p[1] * Y + p[2] * Z)  # noqa: E731

    def box(x0, x1, y0, y1, z0, z1):
        v = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
        idx = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
        cen = w(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
        return [np.array([w(v[i]) for i in f]) for f in idx], cen
    faces, kinds, cens = [], [], []
    for (f, c), kd in ((box(-0.56, 0.56, -0.32, 0.32, -0.46, -0.02), 0), (box(-0.16, 0.16, 0.32, 0.46, -0.38, -0.16), 1)):
        faces += f; kinds += [kd] * len(f); cens += [c] * len(f)
    n, z0, z1, r0, r1 = 12, -0.02, 0.30, 0.20, 0.25
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring0 = [w((r0 * np.cos(t), r0 * np.sin(t), z0)) for t in a]
    ring1 = [w((r1 * np.cos(t), r1 * np.sin(t), z1)) for t in a]
    lc = w((0, 0, (z0 + z1) / 2))
    for i in range(n):
        j = (i + 1) % n
        faces.append(np.array([ring0[i], ring0[j], ring1[j], ring1[i]])); kinds.append(2); cens.append(lc)
    faces.append(np.array(ring1)); kinds.append(3); cens.append(w((0, 0, 0)))
    return faces, kinds, cens


def glyph_data(proj, eye, poses, size, offsets=None):
    """Project camera_glyph models with the figure camera. proj(points [N,3]) -> (xy [N,2], view z [N]).
    Returns xy [Ncam,Nf,12,2] (polygons padded with their last vertex), nv [Nf], kind [Nf], depth [Ncam,Nf] (mean view z),
    vis [Ncam,Nf] (front-facing), shade [Ncam,Nf] (Lambert, light from the viewer and above, 0.45 ambient)."""
    out_xy, out_d, out_v, out_s = [], [], [], []
    eye = np.asarray(eye, np.float64)
    for i, (R, T) in enumerate(poses):
        f, kd, cn = camera_glyph(R, T, size)
        if offsets is not None:
            f = [q + offsets[i] for q in f]; cn = [c + offsets[i] for c in cn]
        pts = np.concatenate(f)
        xy, zz = proj(pts)
        k = 0
        XY, D, V, S = np.zeros((len(f), 12, 2)), np.zeros(len(f)), np.zeros(len(f), bool), np.zeros(len(f))
        for j, q in enumerate(f):
            m = len(q)
            XY[j, :m] = xy[k:k + m]; XY[j, m:] = xy[k + m - 1]
            D[j] = zz[k:k + m].mean()
            fc = q.mean(0)
            nrm = np.cross(q[1] - q[0], q[2] - q[0]) if np.linalg.norm(np.cross(q[1] - q[0], q[2] - q[0])) > 1e-12 else np.cross(q[2] - q[0], q[3] - q[0])
            nrm = nrm / max(np.linalg.norm(nrm), 1e-12)
            if nrm @ (fc - cn[j]) < 0:
                nrm = -nrm
            to_eye = (eye - fc) / np.linalg.norm(eye - fc)
            V[j] = nrm @ to_eye > 0
            light = to_eye + np.array([0.0, 0.9, 0.0]); light /= np.linalg.norm(light)
            S[j] = 0.45 + 0.55 * max(0.0, float(nrm @ light))
            k += m
        out_xy.append(XY); out_d.append(D); out_v.append(V); out_s.append(S)
    nv = np.array([len(q) for q in camera_glyph(poses[0][0], poses[0][1], size)[0]])
    kind = np.array(camera_glyph(poses[0][0], poses[0][1], size)[1])
    return {"xy": np.array(out_xy), "nv": nv, "kind": kind, "depth": np.array(out_d), "vis": np.array(out_v), "shade": np.array(out_s)}


def frustum_world(R, T, size, aspect=456 / 256, fov=60.0):
    """camera centre + 4 image corners at depth `size` (PyTorch3D: view = world @ R + T, +x left, +y up, +z forward)."""
    h = size * np.tan(np.deg2rad(fov) / 2)
    w = h * aspect
    v = np.array([[0, 0, 0], [w, h, size], [-w, h, size], [-w, -h, size], [w, -h, size]], np.float64)
    return (v - np.asarray(T)[None]) @ np.asarray(R).T


def render(mesh, amb, contrast, cam, H, W, dev, bin_size, mfpb):
    bin_size = max(bin_size, -(-max(H, W) // 20))          # pytorch3d: < 22 bins per side
    mfpb = max(mfpb, int(mesh.faces_packed().shape[0]))  # never overflow (memory = bins x faces x 4 B)
    rs = RasterizationSettings(image_size=(H, W), blur_radius=0.0, faces_per_pixel=1, bin_size=bin_size, max_faces_per_bin=mfpb)
    rnd = MeshRendererWithFragments(rasterizer=MeshRasterizer(cameras=cam, raster_settings=rs),
                                    shader=SoftPhongShader(device=dev, cameras=cam,
                                                           lights=AmbientLights(ambient_color=((amb, amb, amb),), device=dev)))
    with torch.no_grad():
        images, frag = rnd(mesh, cameras=cam)
        rgb = transpose_channels(adjust_contrast(transpose_channels(images[..., :3], True), contrast), False)[0].clamp(0, 1)
        hit = frag.pix_to_face[0, ..., 0] >= 0
        zb = frag.zbuf[0, ..., 0]
    out = (rgb.cpu().numpy() * 255).round().astype(np.uint8), hit.cpu().numpy(), torch.where(hit, zb, torch.zeros_like(zb)).cpu().numpy()
    del rnd, images, frag
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="redeemer")
    ap.add_argument("--start", type=int, default=3)
    ap.add_argument("--az", type=float, nargs="+", default=[0, 45, 90, 135, 180, 225, 270, 315])
    ap.add_argument("--elev", type=float, default=25.0, help="camera elevation above the target, degrees")
    ap.add_argument("--fov", type=float, default=35.0)
    ap.add_argument("--margin", type=float, default=1.15, help="distance factor (1 = bounding sphere just fits)")
    ap.add_argument("--focus", default="union", choices=("union", "traj", "scene"))
    ap.add_argument("--shift", type=float, nargs=3, default=[0, 0, 0], help="target offset in scene units (x y z)")
    ap.add_argument("--size", type=int, nargs=2, default=[540, 960])
    ap.add_argument("--ss", type=int, default=1, help="supersampling factor (render ss x size, then Lanczos down)")
    ap.add_argument("--frustum", type=float, default=0.035, help="frustum depth as a fraction of the focus diameter")
    ap.add_argument("--bin", type=int, default=32)
    ap.add_argument("--mfpb", type=int, default=150000)
    ap.add_argument("--tag", default="prev")
    ap.add_argument("--pad_tex", type=float, default=0.75, help="display-only UV inset in texels against atlas seams (0 = off; see pad_texture)")
    ap.add_argument("--smooth", type=int, default=24, help="samples per span of the display curve (catmull)")
    ap.add_argument("--smooth_mode", default="fillet", choices=("fillet", "chaikin", "catmull", "sweep"))
    ap.add_argument("--sweep_frac", type=float, default=0.5, help="sweep: corner cut as a fraction of EACH adjacent segment")
    ap.add_argument("--sweep_rmax", type=float, default=2.0, help="sweep: cap of the corner cut in grid steps")
    ap.add_argument("--fillet", type=float, default=0.38, help="corner cut as a fraction of the shorter adjacent segment")
    ap.add_argument("--sharp_steps", type=int, nargs="*", default=[], help="steps whose position is kept exact (no rounding, no spur removal)")
    ap.add_argument("--chaikin", type=int, default=5, help="corner-cutting iterations")
    ap.add_argument("--reuse", default="", help="name of an earlier npz with the same camera: recompute the overlays only (no mesh)")
    ap.add_argument("--cand_step", type=int, default=-1, help="also project the legal candidate frustums of this step")
    ap.add_argument("--cand_scale", type=float, default=1.0, help="candidate frustum size relative to the trajectory frustums")
    ap.add_argument("--glyph", type=float, default=0.0, help="size (scene units) of the solid camera models; 0 = none")
    ap.add_argument("--crop", type=float, default=0.0, help="V4.1: island crop, blob = evaluation box half extents x this (0 = full mesh)")
    ap.add_argument("--crop_seed", type=int, default=0)
    ap.add_argument("--crop_floor", type=float, default=None, help="island: also drop faces below the box bottom minus this (scene units)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(PREV, exist_ok=True)
    if a.reuse:                                                    # overlays only: image / zbuf of an earlier render with the same camera
        R0 = np.load(os.path.join(OUT, a.reuse + ".npz"))
        m0 = json.loads(str(R0["meta"]))
        for kk in ("scene", "start", "elev", "fov", "margin", "focus", "shift", "size", "frustum"):
            assert m0[kk] == getattr(a, kk), (kk, m0[kk], getattr(a, kk))
        a.az, a.ss = [m0["az_this"]], 1
        params = RP.load_params(os.path.join(P.MAGICIAN_CLEAN_ROOT, "configs", "macarons", "macarons_default_training_config.json"))
        sj = json.load(open(os.path.join(P.scene_dir(a.scene), "settings.json")))
        mesh, padded = None, m0["tex_padded_share"]
    else:
        params, sj, mesh = load_scene(a.scene, dev)
        padded = pad_texture(mesh, a.pad_tex) if a.pad_tex > 0 else 0.0
        if a.crop > 0:                                                 # V4.1 island
            mesh, kept = crop_mesh(mesh, sj, a.crop, a.crop_seed, a.crop_floor)
            print('island crop: kept face share', round(kept, 3), flush=True)
    print("texture UV inset: median relative inset", round(padded, 4), flush=True)
    Rs, Ts, Cs, cov = trajectory(a.scene, a.start)
    lo, hi = 10.0 * np.asarray(sj["scene"]["x_min"]), 10.0 * np.asarray(sj["scene"]["x_max"])
    if a.focus == "traj":
        pts = Cs
    elif a.focus == "scene":
        pts = np.stack([lo, hi])
    else:
        pts = np.concatenate([Cs, np.stack([lo + 0.25 * (hi - lo), hi - 0.25 * (hi - lo)])])
    blo, bhi = pts.min(0), pts.max(0)
    tgt = 0.5 * (blo + bhi) + np.asarray(a.shift)
    rad = 0.5 * float(np.linalg.norm(bhi - blo))
    dist = a.margin * rad / np.sin(np.deg2rad(a.fov) / 2)
    fsz = a.frustum * 2 * rad
    H, W = a.size[0] * a.ss, a.size[1] * a.ss
    for az in a.az:
        el, th = np.deg2rad(a.elev), np.deg2rad(az)
        eye = tgt + dist * np.array([np.cos(el) * np.cos(th), np.sin(el), np.cos(el) * np.sin(th)])
        R, T = look_at_view_transform(eye=(tuple(eye),), at=(tuple(tgt),), up=((0.0, 1.0, 0.0),), device=dev)
        cam = FoVPerspectiveCameras(R=R, T=T, fov=a.fov, znear=0.5, zfar=4 * dist + 2 * params.zfar, device=dev)
        if a.reuse:
            rgb, hit, zbuf = R0["rgb"], R0["alpha"] > 0, R0["zbuf"]
        else:
            rgb, hit, zbuf = render(mesh, params.ambient_light_intensity, float(sj["camera"]["contrast_factor"]), cam, H, W, dev, a.bin, a.mfpb)

        def proj(p):
            p = torch.as_tensor(np.asarray(p, np.float64).reshape(-1, 3), dtype=torch.float32, device=dev)
            s = cam.transform_points_screen(p, image_size=((H, W),))[:, :2].cpu().numpy()
            z = cam.get_world_to_view_transform().transform_points(p)[:, 2].cpu().numpy()
            return s, z

        def visible(xy, z, tol=0.01):
            u = np.clip(np.floor(xy[:, 0]).astype(int), 0, W - 1)
            v = np.clip(np.floor(xy[:, 1]).astype(int), 0, H - 1)
            inside = (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
            zb = zbuf[v, u]
            return inside & ((zb <= 0) | (z <= zb * (1 + tol)))

        txy, tz = proj(Cs)
        S = 12
        seg = np.stack([Cs[:-1] + (Cs[1:] - Cs[:-1]) * f for f in np.linspace(0, 1, S)], 1)       # [100,S,3]
        sxy, sz = proj(seg.reshape(-1, 3))
        svis = visible(sxy, sz).reshape(100, S)
        fw = np.stack([frustum_world(Rs[t], Ts[t], fsz) for t in range(101)])                   # [101,5,3]
        fxy, fz = proj(fw.reshape(-1, 3))
        fvis = visible(fxy, fz).reshape(101, 5)
        # display curve (see smooth_path / chaikin_path)
        runs_info, n_spur, sweep_extra = [], 0, {}
        if a.smooth_mode == "fillet":
            cp, ct, runs_info, n_spur = fillet_path(Cs, a.fillet, sharp_steps=tuple(a.sharp_steps))
        elif a.smooth_mode == "sweep":
            cp, ct, runs_info, n_spur, dev_steps, gstep = sweep_path(Cs, a.sweep_frac, a.sweep_rmax, sharp_steps=tuple(a.sharp_steps))
            sweep_extra = {"curve_dev_steps": dev_steps, "grid_step": gstep}
            print("sweep: grid step", round(gstep, 3), "position-to-curve distance (grid steps) median", round(float(np.median(dev_steps)), 3),
                  "p90", round(float(np.percentile(dev_steps, 90)), 3), "max", round(float(dev_steps.max()), 3), flush=True)
        else:
            cp, ct = chaikin_path(Cs, a.chaikin) if a.smooth_mode == "chaikin" else smooth_path(Cs, a.smooth)
        cxy, cz = proj(cp)
        cvis = visible(cxy, cz)
        on_curve = np.zeros(101, bool)                                   # executed position lies exactly on the display curve
        for t0_, t1_, o in runs_info:                                    # a merged run also holds the hidden spur tips: test the position
            for t_ in range(t0_, t1_ + 1):
                on_curve[t_] = o and np.linalg.norm(Cs[t_] - Cs[t0_]) <= 1e-3
        extra = {"smooth_xy": cxy, "smooth_t": ct, "smooth_vis": cvis, "on_curve": on_curve, "n_spurs_hidden": n_spur,
                 "runs": np.array(runs_info, np.int64).reshape(-1, 3), **sweep_extra}
        if a.cand_step >= 0:                                                                     # candidates of one decision step
            z = np.load(os.path.join(RUN, "svc", f"V2M_{a.scene}_s{a.start}_r0", f"svc_{a.scene}_s{a.start}_t{a.cand_step}.npz"))
            cw = np.stack([frustum_world(z["legal_R"][j], z["legal_T"][j], fsz * a.cand_scale) for j in range(len(z["legal_R"]))])
            qxy, qz = proj(cw.reshape(-1, 3))
            extra.update(cand_xy=qxy.reshape(len(cw), 5, 2), cand_vis=visible(qxy, qz).reshape(len(cw), 5), cand_step=a.cand_step,
                         cand_cur_xy=proj(frustum_world(z["R"], z["T"], fsz * a.cand_scale))[0])
        sc = 1.0 / a.ss
        for kk in ("smooth_xy", "cand_xy", "cand_cur_xy"):
            if kk in extra:
                extra[kk] = extra[kk] * sc
        if a.glyph > 0:                                                  # solid camera models (v3.3)
            g = glyph_data(proj, eye, list(zip(Rs, Ts)), a.glyph)
            extra.update({f"glyph_traj_{kk}": (v * sc if kk == "xy" else v) for kk, v in g.items()})
            if a.cand_step >= 0:
                g = glyph_data(proj, eye, list(zip(z["legal_R"], z["legal_T"])), a.glyph)
                extra.update({f"glyph_cand_{kk}": (v * sc if kk == "xy" else v) for kk, v in g.items()})
        if a.ss > 1:
            rgbA = np.dstack([rgb, (hit * 255).astype(np.uint8)])
            im = Image.fromarray(rgbA).resize((a.size[1], a.size[0]), Image.LANCZOS)
            rgb_s, alpha_s = np.asarray(im)[..., :3], np.asarray(im)[..., 3]
            zb_s = zbuf[::a.ss, ::a.ss]
        else:
            rgb_s, alpha_s, zb_s = rgb, (R0["alpha"] if a.reuse else (hit * 255).astype(np.uint8)), zbuf
        name = f"{a.scene}_s{a.start}_{a.tag}_az{int(az):03d}"
        np.savez_compressed(os.path.join(OUT, name + ".npz"), rgb=rgb_s, alpha=alpha_s, zbuf=zb_s,
                            traj_xy=txy * sc, traj_z=tz, traj_vis=visible(txy, tz), seg_xy=sxy.reshape(100, S, 2) * sc, seg_vis=svis,
                            frus_xy=fxy.reshape(101, 5, 2) * sc, frus_vis=fvis, cov=cov, cam_R=R.cpu().numpy(), cam_T=T.cpu().numpy(),
                            eye=eye, tgt=tgt, fov=a.fov, **extra,
                            meta=json.dumps(vars(a) | {"az_this": az, "dist": dist, "rad": rad, "fsz": fsz, "tex_padded_share": padded}))
        # quick preview: white background, trajectory coloured by time, occluded samples faded
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        h, w = rgb_s.shape[:2]
        bg = np.full((h, w, 3), 255, np.uint8)
        al = (alpha_s.astype(np.float32) / 255)[..., None]
        img = (rgb_s * al + bg * (1 - al)).astype(np.uint8)
        fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img); ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.axis("off")
        cm = plt.get_cmap("plasma")
        segs = np.stack([sxy.reshape(100, S, 2)[:, :-1], sxy.reshape(100, S, 2)[:, 1:]], 2).reshape(-1, 2, 2) * sc
        cols = np.repeat(cm(np.linspace(0, 1, 100)), S - 1, 0)
        vis = (svis[:, :-1] & svis[:, 1:]).reshape(-1)
        cols[~vis, 3] = 0.3
        ax.add_collection(LineCollection(segs, colors="white", linewidths=3.0, alpha=0.8))
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=1.6))
        for t in range(0, 101, 10):
            p = fxy.reshape(101, 5, 2)[t] * sc
            for i in range(1, 5):
                ax.plot([p[0, 0], p[i, 0]], [p[0, 1], p[i, 1]], color=cm(t / 100), lw=0.8)
                ax.plot([p[i, 0], p[i % 4 + 1, 0]], [p[i, 1], p[i % 4 + 1, 1]], color=cm(t / 100), lw=0.8)
        ax.text(8, 20, f"{a.scene} s{a.start} az {az:.0f} el {a.elev:.0f} | traj visible {svis.mean():.2f} | in frame "
                f"{((txy[:, 0] >= 0) & (txy[:, 0] < W) & (txy[:, 1] >= 0) & (txy[:, 1] < H)).mean():.2f}", fontsize=9, color="k")
        fig.savefig(os.path.join(PREV, name + ".jpg"), dpi=100)
        plt.close(fig)
        print(name, "mesh px", round(float(hit.mean()), 3), "traj sample visibility", round(float(svis.mean()), 3), flush=True)


if __name__ == "__main__":
    main()
