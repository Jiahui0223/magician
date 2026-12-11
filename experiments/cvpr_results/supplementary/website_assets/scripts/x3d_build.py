"""Website '3D exploration' viewer -- CPU export of 3 indoor (MP3D) + 3 outdoor (Macarons++) Seen2Map episodes (seen2scene env).

Episodes = the six episodes of website Video 2 v2 (fig/video2/selection_v2.csv, chosen there by a fixed rule; reused so the
viewer and the videos show the same runs). Inputs (all read-only, real records):
  service records 0..T (depth, mask, executed pose; outdoor step 100 = sensor render at the executed pose, x3d_render.py),
  RGB of every observation (x3d_render.py, textured mesh, sensor camera, depth-aligned with the records),
  model predictions of the planner at the keyframes (x3d_replay.py, every guard bitwise equal to the planner log),
  coverage of the run's evaluation (Table 1 sources), GT surface points of the evaluators (context only).
Output: experiments/cvpr_results/supplementary/website_assets/3d_exploration/ (deployable) and
        work_dirs/cvpr_results/supplementary/website_assets/3d_exploration/validation.json (research)
Usage: python x3d_build.py"""
import csv
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
sys.path[:0] = [os.path.join(REPO, "experiments", "exp5_future_view", "task3_full_depth_p1", "scripts"),
                os.path.join(REPO, "experiments", "exp3b_macaronspp_transfer"), os.path.join(REPO, "experiments", "cvpr_results", "fig", "scripts")]
sys.path.append(REPO)
import p1_full as PF  # noqa: E402  (full_points = the exact point set the D100 fusion integrates)
import m_common as MC  # noqa: E402  (frozen camera model of the map fusion)
import cvpr_lib as L  # noqa: E402  (Table 1 outdoor records)

ASSET = os.path.join(REPO, "experiments", "cvpr_results", "supplementary", "website_assets", "3d_exploration")
RES = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "website_assets", "3d_exploration")
RUN_OUT = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "g3", "closed_loop", "outdoor", "V3-T0-D1", "V2M")
MET_OUT = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "g3", "metrics", "outdoor", "V3-T0-D1", "V2M")
IN_RAW = os.path.join(REPO, "work_dirs", "cvpr_results", "exp7", "episodes", "mp3d150", "raw", "OURS", "V2M")
IN_REC = os.path.join(REPO, "work_dirs", "cvpr_results", "exp7", "episodes", "mp3d150", "OURS")
CARD = os.path.join(REPO, "work_dirs", "exp5_future_view", "task0", "preprocessing", "scenes", "{}.json")
IN_GT = os.path.join(REPO, "work_dirs", "exp5_future_view", "task0", "preprocessing", "coverage", "{}.npz")
OUT_GT = os.path.join(REPO, "work_dirs", "cvpr_results", "geometry_roi_audit", "a1", "{}.npz")
MACARONS = "/bsuscratch/jiahuizhang/projects/occupancy/MAGICIAN/data/Macarons++/"
V2SEL = os.path.join(REPO, "experiments", "cvpr_results", "supplementary", "fig", "video2", "selection_v2.csv")
V2REN = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "video2", "v2in_{}.npz")
CKPT_PUB = os.path.join(REPO, "work_dirs", "checkpoints", "seen2map.pt")
CKPT_SHA = "7ed0ddd72bb91d1e8c6563f3192201c24a49fe862b49d2387ea8770915145ab6"

S_RT, RANGE, H_IMG, W_IMG, FOV_V, K = 7.0, 70.0, 256, 456, 60.0, 4
MAX_OBS, MAX_PRED, MAX_GT = 300_000, 40_000, 100_000
CUT_M = 2.0                       # indoor ceiling cut = floor + min(2.0 m, 0.8 x level height) (rule of Fig. 6 / FOP / Looking Ahead / Video 2)
VOX_IN = [0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.08]               # metres
VOX_OUT = [0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]              # scene units
DEFAULT_FOV = 45.0
CASES = [
    {"domain": "indoor", "id": "scene_1", "key": "oLBMNvg9in8_L1", "start": 36},
    {"domain": "indoor", "id": "scene_2", "key": "oLBMNvg9in8_L2", "start": 50},
    {"domain": "indoor", "id": "scene_3", "key": "TbHJrupSAjP_L1", "start": 114},
    {"domain": "outdoor", "id": "scene_1", "key": "neuschwanstein", "start": 1},
    {"domain": "outdoor", "id": "scene_2", "key": "eiffel", "start": 3},
    {"domain": "outdoor", "id": "scene_3", "key": "bridge", "start": 1}]
OUT_NAME = {"neuschwanstein": "Neuschwanstein Castle", "eiffel": "Eiffel Tower", "bridge": "Manhattan Bridge"}


def rel(p):
    return os.path.relpath(p, REPO)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def setup(c):
    c["steps"] = 100 if c["domain"] == "outdoor" else 150
    c["scale"] = 1.0 if c["domain"] == "outdoor" else 1.0 / S_RT                 # runtime -> export frame (indoor: metres)
    if c["domain"] == "outdoor":
        c["name"] = OUT_NAME[c["key"]]
        c["dataset"] = "MACARONS++"
        c["tag_rep"] = c["tag_ren"] = f"outdoor_{c['key']}_s{c['start']}"
        sj = json.load(open(MACARONS + c["key"] + "/settings.json"))
        lo, hi = 10.0 * np.asarray(sj["scene"]["x_min"], np.float64), 10.0 * np.asarray(sj["scene"]["x_max"], np.float64)
        c["box"] = (lo, hi)                                                      # evaluation ROI (= P1 domain), runtime = export frame
        c["cut"] = None
    else:
        scan, lv = c["key"].rsplit("_L", 1)
        c["name"] = f"{scan[:5]} L{int(lv)}"
        c["dataset"] = "MP3D"
        c["tag_rep"] = c["tag_ren"] = f"indoor_{c['key']}_S{c['start']}"
        card = json.load(open(CARD.format(c["key"])))
        b = np.asarray(card["box_m"], np.float64)                                # z-up metres
        C = np.array([[x, y, z] for x in b[:, 0] for y in b[:, 1] for z in b[:, 2]])
        C = np.stack([C[:, 0], C[:, 2], -C[:, 1]], 1)                            # -> export frame (y-up metres) = runtime / 7
        c["box"] = (C.min(0), C.max(0))
        c["floor_m"], c["height_m"] = float(card["floor_m"]), float(card["height_m"])
        c["cut"] = c["floor_m"] + min(CUT_M, 0.8 * c["height_m"])
    lo, hi = c["box"]
    m = 0.02 * float(np.linalg.norm(hi - lo))
    c["keep_lo"], c["keep_hi"] = lo - m, hi + m                                  # evaluation box + 2 % of its diagonal


def svc_path(c, t):
    if c["domain"] == "outdoor":
        s, k = c["key"], c["start"]
        return os.path.join(RUN_OUT, "svc", f"V2M_{s}_s{k}_r0", f"svc_{s}_s{k}_t{t}.npz")
    return os.path.join(IN_RAW, f"{c['key']}_S{c['start']}", "svc", f"svc_t{t}.npz")


def keep_mask(c, X):
    k = ((X >= c["keep_lo"]) & (X <= c["keep_hi"])).all(1)
    if c["cut"] is not None:
        k &= X[:, 1] <= c["cut"]
    return k


# ------------------------------------------------------------------------------------------------ cameras
def cam_axes(R):
    """PyTorch3D world -> view: X_view = X_world R + T (+x left, +y up, +z forward). three.js camera-to-world rotation: columns
    (right, up, back) = (-R[:, 0], R[:, 1], -R[:, 2]); the camera looks along its -Z."""
    R = np.asarray(R, np.float64)
    return np.stack([-R[:, 0], R[:, 1], -R[:, 2]], 1)


def quat(M):
    """Rotation matrix -> quaternion (x, y, z, w), w >= 0."""
    tr = np.trace(M)
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = [(M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s, 0.25 * s]
    elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
        s = 2.0 * math.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2])
        q = [0.25 * s, (M[0, 1] + M[1, 0]) / s, (M[0, 2] + M[2, 0]) / s, (M[2, 1] - M[1, 2]) / s]
    elif M[1, 1] > M[2, 2]:
        s = 2.0 * math.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2])
        q = [(M[0, 1] + M[1, 0]) / s, 0.25 * s, (M[1, 2] + M[2, 1]) / s, (M[0, 2] - M[2, 0]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1])
        q = [(M[0, 2] + M[2, 0]) / s, (M[1, 2] + M[2, 1]) / s, 0.25 * s, (M[1, 0] - M[0, 1]) / s]
    q = np.asarray(q)
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ------------------------------------------------------------------------------------------------ data
def coverage_of(c):
    if c["domain"] == "outdoor":
        r = L.load("V3-T0-D1")[(c["key"], c["start"])]
        cov = [float(x) for x in r["coverage_official"]]
        m = json.load(open(os.path.join(MET_OUT, f"V2M_{c['key']}_s{c['start']}_r0.json")))
        return cov, {"source": "Table 1 record coverage_official (official MAGICIAN coverage)", "log_final": float(m["cov_official_final"]),
                     "log_file": rel(os.path.join(MET_OUT, f"V2M_{c['key']}_s{c['start']}_r0.json")), "log_curve_equal": m["cov_official"] == cov}
    r = json.load(open(os.path.join(IN_REC, f"{c['key']}_S{c['start']}.json")))
    e = json.load(open(os.path.join(IN_RAW, f"{c['key']}_S{c['start']}", "episode.json")))
    cov = [float(x) for x in r["coverage"]]
    assert r["valid"] is True and r["checkpoint_sha"] == CKPT_SHA
    return cov, {"source": "EXP7 MP3D-150 record coverage (C_obs)", "log_final": float(r["metrics"]["Final"]), "raw_episode_final": float(e["cov_final"]),
                 "log_file": rel(os.path.join(IN_REC, f"{c['key']}_S{c['start']}.json")), "log_curve_equal": e["coverage"] == cov}


def observed(c, rend):
    """All observed surface points (runtime frame) with their step and the RGB of their pixel."""
    T = c["steps"]
    X_all, C_all, S_all, per = [], [], [], []
    cam_err = 0.0
    for t in range(T + 1):
        rgb = rend["rgb"][t].reshape(-1, 3)
        f = svc_path(c, t)
        if os.path.exists(f):
            r = np.load(f)
            X, nv = PF.full_points(r)
            depth = np.clip(np.asarray(r["zbuf"], np.float64), 0.5, 750.0).reshape(-1)
            valid = np.asarray(r["mask"], bool).reshape(-1) & (depth < MC.SENSOR_RANGE)
            sf = np.asarray(r["sample_pixel_flat"], np.int64)
            rest = valid.copy()
            rest[sf] = False
            pix = np.concatenate([sf, np.flatnonzero(rest)])                       # = full_points order: stored sample points, then the rest
            assert len(pix) == len(X) == nv, (t, len(pix), len(X), nv)
            if len(sf):
                d_y, dz, cc = MC.pixel_rays(r["R"], r["T"], (sf % MC.W).astype(np.float64), (sf // MC.W).astype(np.float64))
                q = cc[None] + d_y * (depth[sf] / dz)[:, None]
                cam_err = max(cam_err, float(np.abs(q - np.asarray(r["sample_points"], np.float64)).max()))
            src = "record"
        else:
            assert c["domain"] == "outdoor" and t == T and int(rend["final_t"]) == T, (c["key"], t)
            depth = np.clip(np.asarray(rend["final_zbuf"], np.float64), 0.5, 750.0).reshape(-1)
            valid = np.asarray(rend["final_mask"], bool).reshape(-1) & (depth < RANGE)
            pix = np.flatnonzero(valid)
            d_y, dz, cc = MC.pixel_rays(rend["R"][t], rend["T"][t], (pix % MC.W).astype(np.float64), (pix // MC.W).astype(np.float64))
            X = (cc[None] + d_y * (depth[pix] / dz)[:, None]).astype(np.float32)
            src = "sensor render at the executed pose (no record after the last move)"
        X_all.append(np.asarray(X, np.float64) * c["scale"])
        C_all.append(rgb[pix])
        S_all.append(np.full(len(X), t, np.int16))
        per.append({"t": t, "n": int(len(X)), "source": src})
    return np.concatenate(X_all), np.concatenate(C_all), np.concatenate(S_all), {"camera_check_max_err_runtime": cam_err, "per_step": per}


def lin_keys(P, vs):
    k = np.floor(P / vs).astype(np.int64)
    k -= k.min(0)
    d = k.max(0) + 1
    return (k[:, 0] * d[1] + k[:, 1]) * d[2] + k[:, 2]


def voxelize(P, vs, first=None, rgb=None):
    u, inv, cnt = np.unique(lin_keys(P, vs), return_inverse=True, return_counts=True)
    n = len(u)
    pos = np.stack([np.bincount(inv, weights=P[:, a], minlength=n) for a in range(3)], 1) / cnt[:, None]
    out = {"pos": pos, "count": cnt}
    if first is not None:
        fs = np.full(n, 1 << 14, np.int32)
        np.minimum.at(fs, inv, first.astype(np.int32))
        out["first"] = fs
    if rgb is not None:
        out["rgb"] = np.round(np.stack([np.bincount(inv, weights=rgb[:, a].astype(np.float64), minlength=n) for a in range(3)], 1) / cnt[:, None]).astype(np.uint8)
    return out


def n_voxels(P, vs):
    return len(np.unique(lin_keys(P, vs)))


def predicted(c, rep, t, obs_pos, obs_first, edge):
    """New geometry predicted at keyframe t: every predicted first hit the planner counts as new (view x sample), grouped into
    cells of the planner's coverage cell size; confidence = share of the K = 4 samples that predict the cell new; cells within
    one cell of the map observed up to t are removed."""
    P = rep[f"t{t:03d}_pts"].astype(np.float64) * c["scale"]
    sid = rep[f"t{t:03d}_sid"].astype(np.int64)
    n_raw = len(P)
    k = keep_mask(c, P)
    P, sid = P[k], sid[k]
    if len(P) == 0:
        return np.zeros((0, 3)), np.zeros(0, np.uint8), {"n_raw": n_raw, "n_cells": 0, "n_removed_near_observed": 0}
    key = np.floor(P / edge).astype(np.int64)
    u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    n = len(u)
    pos = np.stack([np.bincount(inv, weights=P[:, a], minlength=n) for a in range(3)], 1) / cnt[:, None]
    bits = np.zeros(n, np.int64)
    np.bitwise_or.at(bits, inv, 1 << sid)
    ns = sum(((bits >> q) & 1) for q in range(K))
    conf = np.round(255.0 * ns / K).astype(np.uint8)
    tree = cKDTree(obs_pos[obs_first <= t])
    d, _ = tree.query(pos, k=1, distance_upper_bound=edge)
    near = np.isfinite(d)
    return pos[~near], conf[~near], {"n_raw": n_raw, "n_in_box": int(k.sum()), "n_cells": int(n), "n_removed_near_observed": int(near.sum()),
                                     "samples_per_cell_hist": [int((ns[~near] == q).sum()) for q in range(1, K + 1)]}


def gt_points(c):
    if c["domain"] == "outdoor":
        z = np.load(OUT_GT.format(c["key"]))
        P = np.asarray(z["mesh_sample"], np.float64)[np.asarray(z["mesh_sample_in_box"], bool) & np.asarray(z["mesh_sample_target_face"], bool)]
        src = "area-weighted samples of the evaluation-ROI mesh faces (geometry_roi_audit a1: mesh_sample, in box and on target faces)"
    else:
        z = np.load(IN_GT.format(c["key"]))
        P = np.asarray(z["pts"], np.float64)[np.asarray(z["visible"], bool)] * c["scale"]
        src = "the C_obs evaluator's GT surface points that are visible from some pose (mp3d_sim.Coverage cache)"
    return P[keep_mask(c, P)], src


# ------------------------------------------------------------------------------------------------ preview renderer
def look_at(pos, tgt, fov, W, H):
    f = tgt - pos
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 1.0, 0.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return {"pos": pos, "r": r, "u": u, "f": f, "foc": (H / 2) / math.tan(math.radians(fov / 2)), "W": W, "H": H}


def project(cam, X):
    v = X - cam["pos"]
    z = v @ cam["f"]
    x, y = v @ cam["r"], v @ cam["u"]
    zz = np.maximum(z, 1e-9)
    return cam["W"] / 2 + x / zz * cam["foc"], cam["H"] / 2 - y / zz * cam["foc"], z


def splat(cam, layers, bg=255):
    W, H = cam["W"], cam["H"]
    zb = np.full((H, W), np.inf)
    img = np.full((H, W, 3), bg, np.uint8)
    items = []
    for X, col, rad in layers:
        u, v, z = project(cam, X)
        ok = z > 1e-6
        items.append((np.round(u[ok]).astype(int), np.round(v[ok]).astype(int), z[ok], col[ok], rad))
    for pass_ in (0, 1):
        for ui, vi, z, col, rad in items:
            for dx in range(-rad, rad + 1):
                for dy in range(-rad, rad + 1):
                    x, y = ui + dx, vi + dy
                    m = (x >= 0) & (x < W) & (y >= 0) & (y < H)
                    if pass_ == 0:
                        np.minimum.at(zb, (y[m], x[m]), z[m])
                    else:
                        w = m.copy()
                        w[m] = z[m] <= zb[y[m], x[m]]
                        img[y[w], x[w]] = col[w]
    return img


def font(sz):
    try:
        import matplotlib.font_manager as fm
        return ImageFont.truetype(fm.findfont("DejaVu Sans"), sz)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def preview(c, sc, obs, pred_last, kf_last, traj, W, H, legend):
    cam = look_at(np.asarray(sc["default_view"]["position"]), np.asarray(sc["default_view"]["target"]), DEFAULT_FOV, W, H)
    _, _, zo = project(cam, obs["pos"])
    sp = c["voxel"] * cam["foc"] / max(float(np.median(zo[zo > 0])), 1e-6)
    r_o = int(np.clip(math.ceil(sp / 2), 1, 4))
    layers = [(obs["pos"], obs["rgb"], r_o)]
    if legend and len(pred_last[0]):
        sp2 = c["pred_edge"] * cam["foc"] / max(float(np.median(zo[zo > 0])), 1e-6)
        layers.append((pred_last[0], np.tile(np.array([[230, 0, 126]], np.uint8), (len(pred_last[0]), 1)), int(np.clip(math.ceil(sp2 / 2), 1, 5))))
    img = Image.fromarray(splat(cam, layers))
    d = ImageDraw.Draw(img)
    u, v, z = project(cam, traj)
    pts = [(float(a), float(b)) for a, b, zz in zip(u, v, z) if zz > 0]
    lw = max(2, W // 400)
    d.line(pts, fill=(255, 140, 0), width=lw, joint="curve")
    rr = max(4, W // 200)
    for (a, b), colr in ((pts[0], (0, 170, 80)), (pts[-1], (220, 30, 30))):
        d.ellipse([a - rr, b - rr, a + rr, b + rr], fill=colr, outline=(0, 0, 0))
    if legend:
        f1, f2 = font(max(14, H // 40)), font(max(12, H // 52))
        d.text((16, 12), f"{sc['dataset']} · {sc['scene_name']} · step {sc['steps']} · coverage {100 * sc['coverage'][-1]:.1f} %", fill=(0, 0, 0), font=f1)
        y = 12 + max(14, H // 40) + 8
        for col, txt in (((120, 120, 120), "observed points (RGB of the observations)"),
                         ((230, 0, 126), f"predicted not-yet-observed geometry (keyframe step {kf_last}, the last planning keyframe)"),
                         ((255, 140, 0), "camera trajectory (green = start, red = end)")):
            d.rectangle([16, y + 3, 30, y + 15], fill=col)
            d.text((38, y), txt, fill=(0, 0, 0), font=f2)
            y += max(12, H // 52) + 8
    return img


# ------------------------------------------------------------------------------------------------ main
def build(c):
    t_start = time.time()
    setup(c)
    rep = np.load(os.path.join(RES, "replay", f"{c['tag_rep']}.npz"))
    rmeta = json.load(open(os.path.join(RES, "replay", f"{c['tag_rep']}.json")))
    rend = np.load(os.path.join(RES, "render", f"{c['tag_ren']}.npz"))
    rchk = json.load(open(os.path.join(RES, "render", f"{c['tag_ren']}.json")))["summary"]
    assert rmeta["all_ok"] is True, rmeta["tag"]
    T = c["steps"]
    keys = [int(x) for x in rmeta["keyframes"]]
    cov, covinfo = coverage_of(c)
    # ---- trajectory (export frame)
    Rs, Ts = np.asarray(rend["R"], np.float64), np.asarray(rend["T"], np.float64)
    assert len(Rs) == T + 1
    C = np.stack([-(R @ t_) for R, t_ in zip(Rs, Ts)]) * c["scale"]
    traj, cerr = [], 0.0
    for t in range(T + 1):
        M = cam_axes(Rs[t])
        q = quat(M)
        assert abs(np.linalg.det(M) - 1) < 1e-6 and np.abs(quat_to_mat(q) - M).max() < 1e-6
        f = svc_path(c, t)
        if os.path.exists(f):
            r = np.load(f)
            assert np.array_equal(r["R"], Rs[t]) and np.array_equal(r["T"], Ts[t])
            cerr = max(cerr, float(np.abs(np.asarray(r["cam_center"], np.float64) * c["scale"] - C[t]).max()))
        traj.append({"step": t, "position": [round(float(x), 5) for x in C[t]], "quaternion": [round(float(x), 6) for x in q]})
    # ---- observed
    X, RGB, ST, oinfo = observed(c, rend)
    n_obs_raw = len(X)
    # frame check: every point of step t lies inside the camera frustum of the exported pose of step t
    tx, ty = math.tan(math.radians(FOV_V / 2)) * W_IMG / H_IMG, math.tan(math.radians(FOV_V / 2))
    inside = []
    for t in range(T + 1):
        m = ST == t
        q = np.asarray(traj[t]["quaternion"])
        Mq = quat_to_mat(q)
        pc = (X[m] - np.asarray(traj[t]["position"])) @ Mq                     # camera coordinates (three.js: looks along -Z)
        ok = (pc[:, 2] < 0) & (np.abs(pc[:, 0]) <= -pc[:, 2] * tx * 1.01) & (np.abs(pc[:, 1]) <= -pc[:, 2] * ty * 1.01)
        inside.append(float(ok.mean()) if m.any() else 1.0)
    k = keep_mask(c, X)
    X, RGB, ST = X[k], RGB[k], ST[k]
    vlist = VOX_IN if c["domain"] == "indoor" else VOX_OUT
    vs = next(v for v in vlist if n_voxels(X, v) <= MAX_OBS)
    c["voxel"] = vs
    obs = voxelize(X, vs, ST, RGB)
    obs["pos"], obs["first"], obs["rgb"] = obs["pos"], obs["first"].astype(np.int64), obs["rgb"]
    # ---- predicted
    edge = float(rmeta["pc"]["cell_size"]) * c["scale"]
    assert float(rmeta["pc"]["eps_cov"]) == float(rmeta["pc"]["cell_size"]) == 1.0
    c["pred_edge"] = edge
    pred, pinfo = {}, {}
    for t in keys:
        p, cf, inf = predicted(c, rep, t, obs["pos"], obs["first"], edge)
        if len(p) > MAX_PRED:
            raise RuntimeError(f"{c['tag_rep']} t{t}: {len(p)} predicted cells > {MAX_PRED}")
        pred[t] = (p, cf)
        pinfo[t] = dict(inf, n_exported=int(len(p)), n_views=rmeta["per_keyframe"][str(t)]["n_views"],
                        n_legal_views=rmeta["per_keyframe"][str(t)]["n_legal_views"])
    # ---- gt context
    G, gsrc = gt_points(c)
    gvs = next(m * vs for m in (1, 1.5, 2, 3, 4, 6, 8, 12) if n_voxels(G, m * vs) <= MAX_GT)
    gt = voxelize(G, gvs)["pos"]
    # ---- bbox
    allp = [obs["pos"], gt, C] + [p for p, _ in pred.values() if len(p)]
    lo, hi = np.min([a.min(0) for a in allp], 0), np.max([a.max(0) for a in allp], 0)
    mg = 0.01 * float((hi - lo).max())
    bmin, bmax = lo - mg, hi + mg
    ext = bmax - bmin

    def qz(P):
        return np.clip(np.round((P - bmin) / ext * 65535.0), 0, 65535).astype("<u2")

    def dq(Q):
        return bmin + Q.astype(np.float64) / 65535.0 * ext
    # ---- write
    od = os.path.join(ASSET, c["domain"], c["id"])
    os.makedirs(od, exist_ok=True)
    for f in os.listdir(od):
        os.unlink(os.path.join(od, f))
    rec = np.zeros(len(obs["pos"]), dtype=[("q", "<u2", 3), ("c", "u1", 3), ("s", "<u2")])
    rec["q"], rec["c"], rec["s"] = qz(obs["pos"]), obs["rgb"], obs["first"].astype("<u2")
    rec.tofile(os.path.join(od, "observed.bin"))
    for t, (p, cf) in pred.items():
        r2 = np.zeros(len(p), dtype=[("q", "<u2", 3), ("c", "u1")])
        r2["q"], r2["c"] = qz(p), cf
        r2.tofile(os.path.join(od, f"predicted_s{t:03d}.bin"))
    qz(gt).tofile(os.path.join(od, "gt_context.bin"))
    # ---- default view (= the Video 2 overview direction of the episode; perspective, fov 45, framing the observed map)
    if c["domain"] == "outdoor":
        row = next(r for r in csv.DictReader(open(V2SEL)) if r["case"] == f"{c['key']}:{c['start']}")
        az, el = float(row["az"]), float(row["el"])
        vsrc = "Video 2 v2 hand-picked overview direction"
    else:
        meta = json.loads(str(np.load(V2REN.format(f"{c['key']}_S{c['start']}"))["meta"]))
        az, el = float(meta["view"]["az"]), float(meta["view"]["el"])
        vsrc = "Video 2 overview direction (fill x path-visibility rule)"
    olo, ohi = obs["pos"].min(0), obs["pos"].max(0)
    tgt = 0.5 * (olo + ohi)
    rad = 0.5 * float(np.linalg.norm(ohi - olo))
    dist = rad / math.sin(math.radians(DEFAULT_FOV / 2))
    e, th = math.radians(el), math.radians(az)
    pos = tgt + dist * np.array([math.cos(e) * math.cos(th), math.sin(e), math.cos(e) * math.sin(th)])
    counts = {"observed": int(len(obs["pos"])), "predicted": {str(t): int(len(p)) for t, (p, _) in pred.items()}, "gt_context": int(len(gt))}
    unit = "m" if c["domain"] == "indoor" else "scene units"
    frame_note = ("native Macarons++ runtime frame (mesh OBJ x 10, +Y up, right-handed), non-metric scene units" if c["domain"] == "outdoor" else
                  "MP3D z-up metres rotated to +Y up: (x, y, z)_export = (x, z, -y)_MP3D (rotation of -90 deg about X, right-handed)")
    sc = {"dataset": c["dataset"], "scene_name": c["name"], "steps": T, "units": unit, "frame": "right-handed, +Y up",
          "bbox_min": [round(float(x), 5) for x in bmin], "bbox_max": [round(float(x), 5) for x in bmax],
          "ceiling_cut_y": None if c["cut"] is None else round(float(c["cut"]), 4),
          "default_view": {"position": [round(float(x), 4) for x in pos], "target": [round(float(x), 4) for x in tgt], "fov_deg": DEFAULT_FOV, "up": [0, 1, 0]},
          "camera_fov_deg": FOV_V, "camera_fov_axis": "vertical", "camera_aspect": round(W_IMG / H_IMG, 6),
          "camera_range": RANGE * c["scale"], "coverage": cov, "keyframes": keys, "trajectory": traj, "counts": counts,
          "voxel_size": vs, "predicted_cell_size": round(edge, 6), "gt_context_voxel_size": round(gvs, 6),
          "files": {"observed": "observed.bin", "predicted": {str(t): f"predicted_s{t:03d}.bin" for t in keys}, "gt_context": "gt_context.bin"},
          "binary_format": {"quantization": "q = round((p - bbox_min) / (bbox_max - bbox_min) * 65535), uint16 little-endian",
                            "observed": "x, y, z uint16; r, g, b uint8; first_step uint16 (11 bytes)",
                            "predicted": "x, y, z uint16; confidence uint8 (7 bytes)", "gt_context": "x, y, z uint16 (6 bytes)"},
          "notes": (f"Seen2Map paper model (checkpoint seen2map.pt) with its planner, episode of the paper's evaluation ({'Table 1 outdoor closed loop' if c['domain'] == 'outdoor' else 'MP3D-150 benchmark'}, "
                    f"start {c['start']}). Frame: {frame_note}. Quaternion = camera-to-world rotation, camera looks along -Z, +Y up (three.js). "
                    f"Sensor: 256 x 456 px, vertical FoV {FOV_V:g} deg, range {RANGE * c['scale']:g} {unit}. "
                    f"coverage = {covinfo['source']}. Observed points: depth of every observation, kept inside the evaluation box "
                    f"(+2 % of its diagonal){', below ceiling_cut_y' if c['cut'] is not None else ''}, voxel {vs:g} {unit}. "
                    f"Predicted points exist only at planning keyframes {keys[0]}..{keys[-1]} every 10 steps: the planner makes no decision at the final step "
                    f"{T}, so there is no predicted_s{T:03d}.bin; show the latest keyframe <= the current step. Confidence = share of the 4 generated samples "
                    "that predict the cell as new (64, 128, 191 or 255).")}
    json.dump(sc, open(os.path.join(od, "scene.json"), "w"), indent=1, allow_nan=False)
    # ---- previews
    kf_last = keys[-1]
    preview(c, sc, obs, pred[kf_last], kf_last, C, 1600, 1000, True).save(os.path.join(od, "preview_final.png"), optimize=True)
    preview(c, sc, obs, pred[kf_last], kf_last, C, 640, 400, False).convert("RGB").save(os.path.join(od, "thumb.jpg"), quality=88)
    # ---- validation
    v = {}
    sz = lambda f: os.path.getsize(os.path.join(od, f))  # noqa: E731
    v["observed_size_eq_N_x_11"] = sz("observed.bin") == counts["observed"] * 11
    v["predicted_sizes_eq_n_x_7"] = all(sz(f"predicted_s{t:03d}.bin") == counts["predicted"][str(t)] * 7 for t in keys)
    v["gt_size_eq_M_x_6"] = sz("gt_context.bin") == counts["gt_context"] * 6
    R2 = np.fromfile(os.path.join(od, "observed.bin"), dtype=rec.dtype)
    fs = R2["s"].astype(np.int64)
    v["first_step_in_0_steps"] = bool(fs.min() >= 0 and fs.max() <= T)
    cum = [int((fs <= t).sum()) for t in range(T + 1)]
    v["count_first_step_le_t_nondecreasing"] = all(a <= b for a, b in zip(cum, cum[1:]))
    v["len_coverage_eq_len_trajectory_eq_steps_plus_1"] = len(cov) == len(traj) == T + 1
    v["coverage_final_eq_log"] = cov[-1] == covinfo["log_final"] and covinfo.get("raw_episode_final", cov[-1]) == cov[-1]
    v["coverage_curve_eq_log"] = bool(covinfo["log_curve_equal"])
    qerr = 0.5 * ext / 65535.0 + 1e-9
    dec = {"observed": float((np.abs(dq(R2["q"]) - obs["pos"]) / qerr).max())}
    for t, (p, _) in pred.items():
        if len(p):
            r2 = np.fromfile(os.path.join(od, f"predicted_s{t:03d}.bin"), dtype=[("q", "<u2", 3), ("c", "u1")])
            dec[f"predicted_s{t:03d}"] = float((np.abs(dq(r2["q"]) - p) / qerr).max())
    g2 = np.fromfile(os.path.join(od, "gt_context.bin"), dtype="<u2").reshape(-1, 3)
    dec["gt_context"] = float((np.abs(dq(g2) - gt) / qerr).max())
    v["decode_within_quantization_error"] = all(x <= 1.0 + 1e-6 for x in dec.values())
    v["rgb_bitwise_roundtrip"] = bool(np.array_equal(R2["c"], obs["rgb"]))
    v["points_inside_bbox"] = bool(all(((a >= bmin) & (a <= bmax)).all() for a in allp))
    v["no_point_above_ceiling_cut"] = c["cut"] is None or bool((obs["pos"][:, 1] <= c["cut"]).all() and (gt[:, 1] <= c["cut"]).all()
                                                                and all((p[:, 1] <= c["cut"]).all() for p, _ in pred.values() if len(p)))
    v["trajectory_eq_record_camera_centres"] = cerr < 1e-4
    v["observations_inside_exported_camera_frustum_min_share"] = min(inside)
    v["replay_guards_all_ok"] = rmeta["all_ok"]
    v["rgb_render_depth_aligned"] = rchk["min_hit_mask_equal_share"] >= 0.999 and rchk["poses_equal_record"]
    files = os.listdir(od)
    folder_mb = sum(os.path.getsize(os.path.join(od, f)) for f in files) / 2 ** 20
    v["folder_mb"] = round(folder_mb, 3)
    v["folder_le_10mb"] = folder_mb <= 10.0
    txt = open(os.path.join(od, "scene.json")).read()
    v["scene_json_no_internal_paths"] = not any(s_ in txt for s_ in ("/bsu", "/home", "jiahui", "scratch", "work_dirs"))
    summary = {"domain": c["domain"], "id": c["id"], "dataset": c["dataset"], "scene_name": c["name"], "scene_id": c["key"], "start": c["start"],
               "run": rmeta["run"], "checkpoint": "seen2map.pt", "checkpoint_sha256": CKPT_SHA, "voxel_size": vs, "unit": unit,
               "predicted_cell_size": edge, "gt_voxel_size": gvs, "counts": counts, "final_coverage": cov[-1], "keyframes": keys,
               "coverage_info": covinfo, "observed_points_before_crop": n_obs_raw, "observed_points_in_box": int(k.sum()),
               "observed_info": {"camera_check_max_err_runtime": oinfo["camera_check_max_err_runtime"],
                                 "final_step_source": oinfo["per_step"][-1]["source"]},
               "predicted_info": pinfo, "gt_source": gsrc, "render_check": rchk, "replay_wall_s": rmeta["wall_s"],
               "noise_key_example": rmeta["per_keyframe"][str(keys[0])]["noise_key"], "decode_max_err_over_half_step": dec,
               "frustum_inside_share_per_step_min": min(inside), "default_view": {"azimuth_deg": az, "elevation_deg": el, "source": vsrc},
               "validation": v, "wall_s": time.time() - t_start}
    print(json.dumps({"scene": f"{c['domain']}/{c['id']} {c['name']}", "voxel": vs, "counts_obs": counts["observed"],
                      "pred": counts["predicted"], "gt": counts["gt_context"], "mb": v["folder_mb"],
                      "validation_failed": [k_ for k_, x in v.items() if x is False]}), flush=True)
    return sc, summary


def readme(out, glob_v):
    def f3(x):
        return f"{x:.3f}"
    rows = []
    for s in out:
        n_pred = s["counts"]["predicted"]
        rows.append(f"| {s['domain']}/{s['id']} | {s['dataset']} | {s['scene_name']} | `{s['scene_id']}` | start {s['start']}; {s['run']} | "
                    f"{s['voxel_size']:g} {s['unit']} | {s['counts']['observed']:,} | {min(n_pred.values()):,}–{max(n_pred.values()):,} "
                    f"({len(n_pred)} files) | {s['counts']['gt_context']:,} | {f3(s['final_coverage'])} | {s['validation']['folder_mb']:.2f} MB |")
    vk = [k for k in out[0]["validation"] if k != "folder_mb"]
    vrows = []
    for k in vk:
        vals = [s["validation"][k] for s in out]
        vrows.append(f"| `{k}` | " + " | ".join(("pass" if x is True else "FAIL" if x is False else f"{x:.4f}" if isinstance(x, float) else str(x)) for x in vals) + " |")
    hdr = " | ".join(f"{s['domain'][:2]}/{s['id'][-1]}" for s in out)
    ex = out[0]
    txt = f"""# 3D exploration viewer data (Seen2Map)

Real episodes of the paper model, exported for the 3D web viewer: 3 indoor scenes (MP3D, 150 steps) and 3 outdoor scenes
(MACARONS++, 100 steps).
- **Model:** checkpoint `seen2map.pt`, sha256 `{CKPT_SHA[:12]}…`, with the paper planner (two-step Joint-Coverage Replanning, K = 4).
- **Episodes:** the logged evaluation runs of the paper. Nothing was retrained, tuned or edited.
- **Predicted geometry:** regenerated by an inference-only GPU replay. The replay reproduces the logged planner decisions bitwise.

## Deploy

Copy `index.json` and the six `indoor/scene_k/` and `outdoor/scene_k/` folders.
- `preview_final.png` is for checking only.
- `thumb.jpg` (640×400) is for a scene selector.
- This README is documentation; do not deploy it.

## Scenes

The episodes are the six of the website Exploration videos (Video 2 v2), so the viewer and the videos show the same runs.

| folder | dataset | name | scene id | run | voxel | observed | predicted per keyframe | gt_context | final coverage | size |
|---|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

**Run and seed**
- **Outdoor:** the Table 1 closed loop (official MAGICIAN start k, repetition 0).
- **Indoor:** the MP3D-150 benchmark run of the paper.
- **Generator noise:** fixed per step by the logged seed keys, e.g. `{ex['noise_key_example']}`.

## Coordinate frames (per scene, every file of the scene uses the same frame)

- **Frame:** right-handed, +Y up.
- **MP3D (`units: m`):** the native frame is z-up metres. It is converted as (x, y, z)_export = (x, z, −y)_MP3D, a rotation of −90° about X. The planner's runtime frame is the same frame × 7.
- **MACARONS++ (`units: scene units`):** the native runtime frame of the benchmark (mesh OBJ × 10), already +Y up. It is non-metric and is not converted.
- **`trajectory[i].quaternion`:** camera-to-world rotation (x, y, z, w), camera looking along −Z with +Y up (three.js convention).
  - It was derived from the simulator's PyTorch3D pose: X_view = X_world R + T, view +X left / +Y up / +Z forward.
  - Columns of the camera-to-world rotation: (right, up, back) = (−R[:,0], R[:,1], −R[:,2]).
  - `position` = −R·T = the recorded camera centre.
- **Sensor:** 456 × 256 px, `camera_fov_deg` = 60° vertical (`camera_aspect` 1.78125), range `camera_range` (10 m indoors, 70 scene units outdoors).
- **`ceiling_cut_y` (indoor):** floor height + min(2.0 m, 0.8 × level height), the rule of the other website and paper figures. No point above it is exported, in any file.

## Files (little-endian, no header, interleaved records)

Positions are quantized inside the scene bbox: `q = round((p − bbox_min) / (bbox_max − bbox_min) × 65535)`.

| file | record | content |
|---|---|---|
| `observed.bin` | x, y, z uint16; r, g, b uint8; first_step uint16 (11 B) | everything observed by the end of the episode |
| `predicted_sXXX.bin` | x, y, z uint16; confidence uint8 (7 B) | what the model predicts as not yet observed at step XXX |
| `gt_context.bin` | x, y, z uint16 (6 B) | ground-truth surface, for faint context |

### `observed.bin`
- **Points:** every depth pixel within the sensor range of every observation, steps 0…T.
  - Steps with a service record use exactly the point set the map fusion integrates (`p1_full.full_points`).
  - Outdoor step 100 has no record, because the planner is not called after the last move. Its depth is the sensor render at the executed pose; the same render reproduces the stored depth of steps 0–99 exactly.
- **Kept region:** points inside the evaluation box (+2 % of its diagonal) and, indoors, below `ceiling_cut_y`.
- **Voxel downsampling:**
  - Size: the smallest of 2.5 / 3 / 3.5 / 4 / 5 cm (indoor) or 0.1–0.5 scene units (outdoor) that gives ≤ 300k points.
  - Position: the centroid of the voxel's points.
  - RGB: the mean colour of the voxel's points.
  - `first_step`: the earliest step that observed the voxel.
- **RGB:** a render of the textured scene mesh with the simulator's sensor camera at the executed pose.
  - The rendered depth equals the stored depth of every record bitwise (hit masks 100 % equal, max |Δz| = 0), so every colour belongs to the pixel its depth came from.
  - Outdoor: MAGICIAN textures, ambient light and contrast of the scene settings. Indoor: the MP3D texture atlas.

### `predicted_sXXX.bin`

**Keyframes:** XXX = 000, 010, …, 090 (outdoor) or 140 (indoor).
- These are the planning steps that are multiples of 10, when the model also refreshes its latent scene representation.
- The final step (100 / 150) has no planner decision, so there is **no `predicted_s100.bin` / `predicted_s150.bin`**. Show the latest keyframe ≤ the current step; `scene.json.keyframes` lists the files.

**How each keyframe was computed:**
1. **Replay.** The planner state of step XXX was rebuilt from the logged records and the model was run on the GPU with the logged noise.
   - Guards, all bitwise equal to the planner log: coarse map hash, per-sample one-step values, two-step scores, best paths and the executed pick (outdoor); scores, picks and refresh box at every step 0…140 (indoor).
2. **Views.** All views the planner predicted at that step were used:
   - the legal next views (6–9);
   - the second views of its two-step lookahead (about 30–45 views in total).
   - Each view has K = 4 generated samples of the first-surface depth on a 64 × 114 ray grid.
3. **Back-projection.** Each predicted hit was back-projected. It was kept when the planner counts it as new coverage: within the sensor range, inside the planning domain, and farther than 1 runtime unit (1 scene unit / 1/7 m) from every observed sample point (`value_cov`, the representation the planner scores).
4. **Cells.** The kept hits were grouped into cells of the planner's coverage-cell size (1 runtime unit = {out[3]['predicted_cell_size']:g} scene unit outdoors, 1/7 m ≈ {out[0]['predicted_cell_size']:.3f} m indoors).
   - Position: the cell's centroid.
   - **confidence** = 255 × (number of the 4 samples that predict the cell as new) / 4, i.e. 64 / 128 / 191 / 255.
5. **Filtering.** Cells within one cell of the observed map up to step XXX (exported observed points with `first_step` ≤ XXX) were removed, as were cells outside the kept region.

### `gt_context.bin`
- **Indoor:** the C_obs evaluator's GT surface points that are visible from some pose.
- **Outdoor:** area-weighted samples of the evaluation-region mesh faces.
- **Kept region:** same as `observed.bin`. Voxel-downsampled to ≤ 100k points.

## `scene.json`

- **Spec fields:** all present.
  - `coverage` is the run's evaluation, steps 0…T: official MAGICIAN coverage outdoors (the paper's Table 1 numbers), C_obs indoors.
  - `default_view` uses the overview direction of the matching Video 2 episode and a 45° camera that frames the whole observed map.
- **Additional fields:** `camera_fov_axis`, `camera_aspect`, `camera_range`, `voxel_size`, `predicted_cell_size`, `gt_context_voxel_size`, `files`, `binary_format`, `default_view.up`.

## Validation

Validation ran for every scene; `pass` means the check holds. The numeric row is the smallest share of a step's observed points that falls inside the camera frustum of that step's exported pose (1.0 = all).

| check | {hdr} |
|---|{'---|' * len(out)}
{chr(10).join(vrows)}
| folder size (MB) | {' | '.join(f"{s['validation']['folder_mb']:.2f}" for s in out)} |

Additional checks:
- **Total size:** {glob_v['total_mb_without_readme']:.1f} MB without this README (limit 60 MB).
- **Published checkpoint:** `seen2map.pt` has the sha256 of the paper checkpoint.
- **No internal paths:** no JSON file contains an absolute or internal path.

### What the checks mean
- **Decode check:** every file was read back. Every decoded position is within half a quantization step of the exported float position. The RGB values round-trip bitwise.
- **Coverage check:** `coverage` equals the evaluation log curve element by element, and `coverage[-1]` equals the logged final coverage.

## Generation (scripts in `../scripts/`, read-only on all inputs)
1. `x3d_replay.py` / `x3d_replay.sh` / `x3d_replay.sbatch`: inference-only GPU replay (seen2scene env, 1 L40S per job, 2 threads).
2. `x3d_render.py` / `x3d_render.sbatch`: RGB renders of the observations (magician env, 1 GPU).
3. `x3d_build.py`: CPU export, previews, validation, this README.

Research files (replay outputs, renders, `validation.json`) are in `work_dirs/cvpr_results/supplementary/website_assets/3d_exploration/`.
"""
    open(os.path.join(ASSET, "README.md"), "w").write(txt)


def main():
    os.makedirs(ASSET, exist_ok=True)
    pub_sha = sha_file(CKPT_PUB)
    assert pub_sha == CKPT_SHA, pub_sha
    out = []
    for c in CASES:
        sc, summ = build(c)
        out.append(summ)
    idx = {"indoor": [], "outdoor": []}
    for s in out:
        idx[s["domain"]].append({"id": s["id"], "dataset": s["dataset"], "scene_name": s["scene_name"], "steps": 150 if s["domain"] == "indoor" else 100})
    json.dump(idx, open(os.path.join(ASSET, "index.json"), "w"), indent=1)
    total = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(ASSET) for f in fs if not f.endswith(".md")) / 2 ** 20
    glob_v = {"total_mb_without_readme": round(total, 3), "total_le_60mb": total <= 60.0, "checkpoint_published_sha256_equal": pub_sha == CKPT_SHA,
              "index_json_no_internal_paths": not any(s_ in open(os.path.join(ASSET, "index.json")).read() for s_ in ("/bsu", "/home", "jiahui"))}
    os.makedirs(RES, exist_ok=True)
    json.dump({"scenes": out, "global": glob_v}, open(os.path.join(RES, "validation.json"), "w"), indent=1, default=float)
    readme(out, glob_v)
    print(json.dumps(glob_v), flush=True)


if __name__ == "__main__":
    main()
