"""Website section 'Looking Ahead: Predicting Before Planning' -- CPU builder (seen2scene env, 2 threads).

Input: the read-only GPU replays of la_replay.py (work_dirs/.../looking_ahead/replay/<tag>.npz + .json): for every legal candidate of
the state the planner's own K = 4 samples, and for every root the second view of its best two-step path.
Output (website): experiments/cvpr_results/supplementary/website_assets/looking_ahead/
  manifest.json, README.md, <domain>/state_00N/{scene_base.png, scene_all.png, c<k>_new_layer.png, c<k>_next_new_layer.png,
  c<k>_pred_depth.png, c<k>_new_in_view.png, c<pick>_gt_depth.png, depth_colorbar.png, state.json}
Review only (not deployed): looking_ahead/previews/, GENERATION_REPORT.md.  Research only: work_dirs/.../looking_ahead/check/.

Rules: the scores and the pick are the planner's logged values (bitwise guards in the replay); images show sample k = 0; candidate ids
are the planner's 0-based indices (c0 ... c<N-1>, = the FOP candidate_id convention); no future record is read except the executed
view's record t + 1 for the evaluation-only ground truth of the selected candidate.
Usage: python la_build.py render | export | validate   (render writes RES/check/, export copies to the website folder)"""
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fop_common as C  # noqa: E402
import fop_build as B  # noqa: E402

FS, FP, R6 = C.FS, C.FP, C.R6
SECTION = "looking_ahead"
ASSET = C.REPO + f"experiments/cvpr_results/supplementary/website_assets/{SECTION}/"
RES = C.REPO + f"work_dirs/cvpr_results/supplementary/website_assets/{SECTION}/"
REPLAY, CHECK = RES + "replay/", RES + "check/"
STATES = [
    {"id": "outdoor_state_001", "domain": "outdoor", "group": "alhambra", "start": 0, "t": 10, "fop_case": "outdoor_case_002"},
    {"id": "outdoor_state_002", "domain": "outdoor", "group": "bridge", "start": 0, "t": 10, "fop_case": "outdoor_case_003"},
    {"id": "indoor_state_001", "domain": "indoor", "group": "QUCTc6BB5sX_L1", "start": 34, "t": 40, "fop_case": "indoor_case_004"},
    {"id": "indoor_state_002", "domain": "indoor", "group": "TbHJrupSAjP_L1", "start": 112, "t": 10, "fop_case": "indoor_case_002"},
]
W, H = 1600, 900
SEL, OTHER, NEW, NEXT, NONEW = C.CAND, "#9AA1AB", "#269D7B", "#8CCFB8", "#E3E6EA"
HIDDEN_ALPHA = 0.35                 # new points behind observed surfaces (x-ray), visible ones opaque
FR_FRAC_OV = C.FR_FRAC / 2         # drawn frustum depth / larger crop extent: FOP draws 0.17 x 800 px = 136 px; the 1600 px overview keeps ~136 px
AZ_OFFSETS = (70.0, -70.0)          # = FOP side views of the selected candidate camera; the side where the frustums are least hidden


def tag_of(s):
    return f"outdoor_{s['group']}_s{s['start']}_t{s['t']}" if s["domain"] == "outdoor" else f"indoor_{s['group']}_S{s['start']}_t{s['t']}"


def dirs(s):
    n = s["id"].split("_")[-1]
    return f"{s['domain']}/state_{n}/"


def load_replay(s):
    tag = tag_of(s)
    meta = json.load(open(REPLAY + tag + ".json"))
    z = np.load(REPLAY + tag + ".npz")
    V = {}
    for key in z.files:
        if "__" not in key:
            continue
        name, f = key.split("__", 1)
        V.setdefault(name, {})[f] = z[key]
    return meta, V, {k: z[k] for k in z.files if "__" not in k}


def scene_name(s):
    return C.NAMES[s["group"]] if s["domain"] == "outdoor" else f"MP3D {C.HOUSE(s['group'])} L{s['group'].split('_L')[1]}"


# ------------------------------------------------------------------------------------------------------------- per-ray images
def depth_of(v, k_M, q=0):
    return v["t"][q].astype(np.float64) * k_M * v["dz"].astype(np.float64)               # z-depth, runtime units (inf = no hit)


def ray_canvas(rgb_rows):
    up = np.repeat(np.repeat(rgb_rows, C.UP, 0), C.UP, 1)
    can = np.zeros((C.CANVAS_H, C.CANVAS_W, 4), np.uint8)
    can[C.Y0:C.Y0 + C.GH * C.UP, C.X0:C.X0 + C.GW * C.UP, :3] = up
    can[C.Y0:C.Y0 + C.GH * C.UP, C.X0:C.X0 + C.GW * C.UP, 3] = 255
    return can


def new_in_view_rgba(v):
    fin = np.isfinite(v["t"][0])
    nov = v["novel"][0]
    assert not (nov & ~fin).any()
    rgb = np.zeros((len(fin), 3), np.uint8)
    rgb[:] = np.round(np.asarray(matplotlib.colors.to_rgb(C.NOHIT)) * 255)
    rgb[fin] = np.round(np.asarray(matplotlib.colors.to_rgb(NONEW)) * 255)
    rgb[nov] = np.round(np.asarray(matplotlib.colors.to_rgb(NEW)) * 255)
    return ray_canvas(rgb.reshape(C.GH, C.GW, 3))


def ray_stats(v, k_M):
    unk = v["cls"] == FS.CLS_UNKNOWN
    dep = depth_of(v, k_M)
    known = v["t_known"].astype(np.float64) * k_M * v["dz"].astype(np.float64)
    same = np.isclose(dep, known, rtol=0, atol=1e-6) & np.isfinite(known)
    fin = np.isfinite(dep)
    gen = unk & fin & ~same
    return {"unknown_ray_share": float(unk.mean()), "generated_hit_share": float(gen.mean()), "hit_share": float(fin.mean()),
            "new_ray_share": float(v["novel"][0].mean()), "new_ray_share_mean_k": float(v["novel"].mean())}


# ------------------------------------------------------------------------------------------------------------- 3D overview
def frustum_cams(meta):
    cams = [("c", m, np.asarray(R), np.asarray(T)) for m, (R, T) in enumerate(zip(meta["legal_R"], meta["legal_T"]))]
    seen = set()
    for p in meta["paths"]:
        if p.get("second_view") and p.get("second_is_legal_candidate") is None and tuple(p["second_view"]) not in seen:
            seen.add(tuple(p["second_view"]))
            cams.append(("p", tuple(p["second_view"]), np.asarray(p["second_R"]), np.asarray(p["second_T"])))
    return cams


def overview(s, meta, P, Xnew):
    """Fixed overview camera of the state: elevation 35 (outdoor) / 60 (indoor); azimuth = the selected candidate's backward direction
    +70 or -70 deg (FOP side views), the side where the candidate frustums are least hidden behind observed points (ties: +70).
    Framed so that every candidate frustum, every best-path second view, the current camera and the bulk (0.5-99.5 percentile box) of
    the drawn new points of all candidates fit (layers are not clipped). The view itself does not depend on the prediction."""
    pick = meta["pick"]
    cams = frustum_cams(meta)
    cur_c = FP.cam_center(meta["cur_R"], meta["cur_T"])
    best, tried = None, []
    for off in AZ_OFFSETS:
        view = B.view_for(s["domain"], meta["legal_R"][pick], off)
        u, v, _ = R6.project(P, view)
        ctr = np.stack([FP.cam_center(R, T) for _, _, R, T in cams] + [cur_c])
        ex = np.stack(R6.project(ctr, view)[:2], 1)
        if len(Xnew):
            nu, nv_, _ = R6.project(Xnew, view)
            lo, hi = np.percentile(nu, [0.5, 99.5]), np.percentile(nv_, [0.5, 99.5])
            ex = np.concatenate([ex, [[lo[0], hi[0]], [lo[1], hi[1]]]])
        cr0 = R6.crop_for(u, v, ex, W, H)
        size = FR_FRAC_OV * max(cr0["wpp"] * W, cr0["wpp"] * H)
        F = {(kind, key): FP.frustum_world(R, T, size, aspect=C.SENSOR_W / C.SENSOR_H, fov=C.FOV) for kind, key, R, T in cams}
        fu = np.concatenate([np.stack(R6.project(f, view)[:2], 1) for f in F.values()])
        crop = R6.crop_for(u, v, np.concatenate([ex, fu]), W, H)
        Pt = FP.voxel_thin(P, crop["wpp"])
        u, v, dd = R6.project(Pt, view)
        nn = R6.nn3d_median(Pt) if len(Pt) > 2 else crop["wpp"]
        r_px = R6.splat_radius_px(nn, crop)
        win, D = R6.zbuffer(u, v, dd, crop, r_px, R6.SS)
        hid = []
        for (kind, key), f in F.items():
            if kind != "c":
                continue
            su, sv, sd = R6.project(B.frustum_samples(f), view)
            ix = np.clip(np.floor((su - crop["u0"]) / crop["wpp"] * R6.SS).astype(int), 0, D.shape[1] - 1)
            iy = np.clip(np.floor((sv - crop["v0"]) / crop["wpp"] * R6.SS).astype(int), 0, D.shape[0] - 1)
            hid.append(float((sd > D[iy, ix] + 2 * crop["wpp"]).mean()))
        tried.append({"az_offset_deg": off, "mean_frustum_hidden_share": float(np.mean(hid))})
        if best is None or tried[-1]["mean_frustum_hidden_share"] < best["hidden"] - 1e-9:
            best = {"view": view, "crop": crop, "Pt": Pt, "win": win, "D": D, "r_px": r_px, "F": F, "size": size, "hidden": tried[-1]["mean_frustum_hidden_share"]}
    view, crop = best["view"], best["crop"]
    edl, fog, valid = R6.shading(best["D"], crop["wpp"] / R6.SS, C.VIEW[s["domain"]]["fog"])
    img = R6.compose(best["win"], edl, fog, valid, np.tile(R6.rgb(C.OBS), (len(best["Pt"]), 1)), R6.SS)[::-1]
    base = np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)
    to_px = lambda X: np.stack([(R6.project(X, view)[0] - crop["u0"]) / crop["wpp"], H - (R6.project(X, view)[1] - crop["v0"]) / crop["wpp"]], 1)  # noqa: E731
    fpx = {k: to_px(f) for k, f in best["F"].items()}
    info = {"view": view, "view_candidates": tried, "crop": {k: (float(x) if isinstance(x, (float, np.floating)) else x) for k, x in crop.items()},
            "splat_radius_px": float(best["r_px"]), "n_points_drawn": int(len(best["Pt"])), "frustum_depth_world": float(best["size"]),
            "supersampling": R6.SS, "fog_max": C.VIEW[s["domain"]]["fog"], "current_camera_px": to_px(cur_c[None])[0].tolist()}
    return base, fpx, info, {"view": view, "crop": crop, "D": best["D"], "r_px": best["r_px"], "to_px": to_px}


def ceiling_keep(s, X):
    if s["domain"] != "indoor":
        return np.ones(len(X), bool)
    card = json.load(open(FP.CARD.format(key=s["group"])))
    cut = min(C.CUT_M, 0.8 * float(card["height_m"]))
    return (X[:, 1] / FS.S_RT - float(card["floor_m"])) < cut


def points_layer(s, X, colour, ov):
    """RGBA W x H layer of the points X in the overview camera; pixels where the points are in front of the observed map are opaque,
    pixels behind it get alpha HIDDEN_ALPHA (x-ray), so the layer stacks on scene_base.png."""
    lay = np.zeros((H, W, 4), np.uint8)
    X = X[ceiling_keep(s, X)]
    if len(X) == 0:
        return lay, {"n_points": 0, "visible_share": None}
    view, crop, Db = ov["view"], ov["crop"], ov["D"]
    u, v, dd = R6.project(X, view)
    nn = R6.nn3d_median(X) if len(X) > 2 else crop["wpp"]
    r_px = max(ov["r_px"], R6.splat_radius_px(nn, crop))
    win, D = R6.zbuffer(u, v, dd, crop, r_px, R6.SS)
    valid = np.isfinite(D)
    edl, fog, _ = R6.shading(np.where(valid, D, np.inf), crop["wpp"] / R6.SS, C.VIEW[s["domain"]]["fog"])
    col = R6.rgb(colour)[None, None] * edl[..., None]
    col = col * (1 - fog[..., None]) + fog[..., None]
    vis = valid & (~np.isfinite(Db) | (D <= Db + 2 * crop["wpp"]))
    a = np.where(vis, 1.0, np.where(valid, HIDDEN_ALPHA, 0.0))
    hh, ww = H, W
    a4 = a.reshape(hh, R6.SS, ww, R6.SS)
    c4 = (col * a[..., None]).reshape(hh, R6.SS, ww, R6.SS, 3)
    A = a4.mean((1, 3))
    Cp = c4.sum((1, 3)) / np.maximum(a4.sum((1, 3)), 1e-9)[..., None]                     # un-premultiplied colour of the covered sub-pixels
    lay[..., :3] = np.round(np.clip(Cp, 0, 1) * 255).astype(np.uint8)[::-1]
    lay[..., 3] = np.round(A * 255).astype(np.uint8)[::-1]
    lay[lay[..., 3] == 0, :3] = 0
    pv = np.isfinite(D) & valid
    return lay, {"n_points": int(len(X)), "splat_radius_px": float(r_px), "visible_share": float(vis.sum() / max(1, pv.sum()))}


def frustums_layer(fpx_list, colours, lw=2.4, apex_ms=9):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.patch.set_alpha(0)
    for f, c in zip(fpx_list, colours):
        sel = c == SEL
        ax.fill(f[1:5, 0], f[1:5, 1], color=c, alpha=0.25 if sel else 0.08, lw=0, zorder=1 + 2 * sel)
        for j in range(1, 5):
            ax.plot([f[0, 0], f[j, 0]], [f[0, 1], f[j, 1]], color=c, lw=lw * (1.1 if sel else 0.75), solid_capstyle="round", zorder=2 + 2 * sel)
        ring = [1, 2, 3, 4, 1]
        ax.plot(f[ring, 0], f[ring, 1], color=c, lw=lw * (1.1 if sel else 0.75), solid_joinstyle="round", zorder=2 + 2 * sel)
        ax.plot([f[0, 0]], [f[0, 1]], marker="o", ms=apex_ms * (1.2 if sel else 1), mfc=c, mec="white", mew=1.6, zorder=3 + 2 * sel)
    fig.canvas.draw()
    lay = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return lay


def over(base, lay):
    a = lay[..., 3:4].astype(np.float64) / 255
    return np.round(base[..., :3] * (1 - a) + lay[..., :3] * a).astype(np.uint8)


def novel_points(v, q=0):
    return v["novel_pts"][v["novel_sid"] == q].astype(np.float64)


def cell_keys(X, cell=1.0):
    c = np.floor(X / cell).astype(np.int64) + (1 << 19)
    return (c[:, 0] << 40) | (c[:, 1] << 20) | c[:, 2]


def value_from_points(v, k_M, z0, q=0):
    """Recompute the one-step value of sample q from the stored novel rays / points (cells of value_cov, weight min((z / z0)^2, 1))."""
    nov = v["novel"][q]
    z = v["t"][q][nov].astype(np.float64) * k_M * v["dz"][nov].astype(np.float64)
    w = np.minimum((z / float(z0)) ** 2, 1.0)
    keys = cell_keys(novel_points(v, q))
    ids, inv = np.unique(keys, return_inverse=True)
    wv = np.zeros(len(ids))
    np.maximum.at(wv, inv, w)
    return float(wv.sum()), int(len(ids))


# ------------------------------------------------------------------------------------------------------------- render
def render_state(s):
    meta, V, X = load_replay(s)
    assert meta["checks"]["all_ok"], meta["checks"]
    out = CHECK + dirs(s)
    os.makedirs(out, exist_ok=True)
    d = {"domain": s["domain"], "group": s["group"], "start": s["start"], "t": s["t"]}
    S = {"box_m": np.asarray(meta["box_m"], np.float64)} if s["domain"] == "indoor" else {}
    P, pinfo = C.observed_points(d, S)
    Xnew = [novel_points(V[f"c{m}"]) for m in range(len(meta["legal_idx"]))] + [novel_points(v) for k, v in V.items() if k.startswith("p_")]
    Xnew = np.concatenate(Xnew)
    Xnew = Xnew[ceiling_keep(s, Xnew)]
    base, fpx, oinfo, ov = overview(s, meta, P, Xnew)
    N, pick, k_M, z0 = len(meta["legal_idx"]), meta["pick"], meta["k_M"], meta["z0"]
    B.save_png(base, out + "scene_base.png")
    order = [m for m in range(N) if m != pick] + [pick]
    lay = frustums_layer([fpx[("c", m)] for m in order], [OTHER if m != pick else SEL for m in order])
    B.save_png(over(base, lay), out + "scene_all.png")
    chk = {"frustum_check": [], "values_from_points": []}
    cands = []
    for m in range(N):
        v = V[f"c{m}"]
        dep = depth_of(v, k_M) * C.DISPLAY[s["domain"]]["fac"]
        B.save_png(B.depth_rgba(dep.reshape(C.GH, C.GW), np.isfinite(dep).reshape(C.GH, C.GW), s["domain"]), out + f"c{m}_pred_depth.png")
        B.save_png(new_in_view_rgba(v), out + f"c{m}_new_in_view.png")
        Xn = novel_points(v)
        assert len(Xn) == int(v["novel"][0].sum()), "new points and new rays differ"
        L1, li = points_layer(s, Xn, NEW, ov)
        B.save_png(L1, out + f"c{m}_new_layer.png")
        val0, nc = value_from_points(v, k_M, z0)
        chk["values_from_points"].append({"c": m, "planner_value_k0": float(meta["one_step_value_k"][m][0]), "from_images_k0": val0,
                                          "rel_diff": abs(val0 - meta["one_step_value_k"][m][0]) / max(1e-9, abs(meta["one_step_value_k"][m][0])),
                                          "n_cells_replay": int(v["n_cells_k"][0]), "n_cells_points": nc})
        p = meta["paths"][m]
        nxt = None
        if p.get("second_view"):
            key = ("c", p["second_is_legal_candidate"]) if p.get("second_is_legal_candidate") is not None else ("p", tuple(p["second_view"]))
            v2 = V[f"c{key[1]}"] if key[0] == "c" else V["p_" + "_".join(str(x) for x in key[1])]
            X2 = novel_points(v2)
            extra = ~np.isin(cell_keys(X2), cell_keys(Xn))                         # cells the second view adds to this candidate (sample 0)
            L2, li2 = points_layer(s, X2[extra], NEXT, ov)
            B.save_png(L2, out + f"c{m}_next_new_layer.png")
            nxt = {"key": key, "layer": li2, "frustum_px": fpx[key]}
        st = ray_stats(v, k_M)
        cands.append({"m": m, "stats": st, "layer": li, "next": nxt})
    if "gt" in V:
        gd = V["gt"]["real_depth"].astype(np.float64) * C.DISPLAY[s["domain"]]["fac"]
        gv = V["gt"]["real_valid"].astype(bool)
        B.save_png(B.depth_rgba(gd.reshape(C.GH, C.GW), gv.reshape(C.GH, C.GW), s["domain"]), out + f"c{pick}_gt_depth.png")
    B.colorbar_png(s["domain"], out + "depth_colorbar.png")
    # frustum projection check image (research only): projected apex / corners over scene_base with labels
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(base)
    for m in range(N):
        f = fpx[("c", m)]
        ax.plot(f[[1, 2, 3, 4, 1], 0], f[[1, 2, 3, 4, 1], 1], color="red", lw=1)
        for j in range(1, 5):
            ax.plot([f[0, 0], f[j, 0]], [f[0, 1], f[j, 1]], color="red", lw=0.8)
        ax.text(f[0, 0] + 6, f[0, 1] - 6, f"c{m}", color="black", fontsize=11, weight="bold")
    cc = oinfo["current_camera_px"]
    ax.plot([cc[0]], [cc[1]], marker="x", color="black", ms=12, mew=2.5)
    ax.axis("off")
    fig.savefig(out + "check_frustum_px.png", dpi=100)
    plt.close(fig)
    json.dump({"meta": meta, "overview": oinfo, "partial_scene": pinfo, "frustum_px": {f"{k[0]}:{k[1]}": v.tolist() for k, v in fpx.items()},
               "cands": cands, "checks_build": chk}, open(out + "build.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(s["id"], "N", N, "pick", pick, "view", oinfo["view"]["az_offset_deg"], "points", oinfo["n_points_drawn"],
          "max rel diff value", max(c["rel_diff"] for c in chk["values_from_points"]), flush=True)


# ------------------------------------------------------------------------------------------------------------- export
SCORE_DEF = ("D1 two-step lookahead score (lambda = 0), as computed by d_policy.py: Q(c) = max over second views c2 of "
             "mean over the K = 4 samples k of V_k({c, c2}); c2 ranges over the settings-grid neighbours of c (6 moves + 4 rotations; "
             "unvisited first; c itself and moves whose straight segment crosses the known surface band are excluded); if c has no "
             "admissible neighbour, Q(c) is its one-step mean value. V_k(S) = sum over the 1 x 1 x 1 runtime-unit cells that contain a "
             "predicted first hit of a view in S (sample k) lying inside the planning domain and farther than 1 runtime unit from every "
             "observed sample point (the stored 10 % depth samples of steps 0..t), each cell weighted by the max over its hits of "
             "min((z / z0)^2, 1), z = predicted z-depth, z0 = constant of the scene.")


def score_unit(s, z0):
    if s["domain"] == "outdoor":
        return f"depth-weighted count of new 1 x 1 x 1 scene-unit cells (weight <= 1; z0 = {z0:.2f} scene units)"
    return f"depth-weighted count of new cells of (1/7 m)^3 (weight <= 1; z0 = {z0 / FS.S_RT:.2f} m)"


def px(a):
    return [round(float(x), 1) for x in a]


def export_state(s):
    src = CHECK + dirs(s)
    b = json.load(open(src + "build.json"))
    meta, oinfo = b["meta"], b["overview"]
    dst = ASSET + dirs(s)
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    N, pick = len(meta["legal_idx"]), meta["pick"]
    sc = np.asarray(meta["scores_logged"], np.float64)
    order = sorted(range(N), key=lambda m: (-sc[m], m))
    rank = {m: r + 1 for r, m in enumerate(order)}
    for f in ["scene_base.png", "scene_all.png", "depth_colorbar.png", f"c{pick}_gt_depth.png"] + \
             [f"c{m}_{x}.png" for m in range(N) for x in ("pred_depth", "new_in_view", "new_layer", "next_new_layer")]:
        if os.path.exists(src + f):
            shutil.copy2(src + f, dst + f)
    fpx = b["frustum_px"]
    eligible = set(meta["eligible_for_selection"])
    visited = {tuple(x) for x in meta["executed_history"]}
    cands, paths = [], []
    for c in b["cands"]:
        m = c["m"]
        f = np.asarray(fpx[f"c:{m}"])
        p = meta["paths"][m]
        imgs = {"pred_depth": f"c{m}_pred_depth.png", "new_in_view": f"c{m}_new_in_view.png", "new_layer": f"c{m}_new_layer.png",
                "gt_depth": f"c{m}_gt_depth.png" if m == pick else None,
                "next_new_layer": f"c{m}_next_new_layer.png" if os.path.exists(dst + f"c{m}_next_new_layer.png") else None}
        cands.append({"id": f"c{m}", "index": m, "pose_idx": meta["legal_idx"][m],
                      "frustum_px": {"apex": px(f[0]), "corners": [px(x) for x in f[1:5]]},
                      "predicted_gain": float(sc[m]), "rank": rank[m], "is_selected": m == pick,
                      "eligible_for_selection": m in eligible, "visited_before": tuple(meta["legal_idx"][m]) in visited,
                      "one_step_gain": float(meta["one_step_mean"][m]), "one_step_gain_sample0": float(meta["one_step_value_k"][m][0]),
                      "unknown_ray_share": c["stats"]["unknown_ray_share"], "generated_hit_share": c["stats"]["generated_hit_share"],
                      "new_ray_share_sample0": c["stats"]["new_ray_share"],
                      "actual_gain": None,
                      "actual_one_step_gain_eval_only": float(meta["gt_actual_one_step_value_eval_only"]) if m == pick else None,
                      "images": imgs})
        if p.get("second_view"):
            sec = p["second_is_legal_candidate"]
            key = f"c:{sec}" if sec is not None else "p:" + str(tuple(p["second_view"]))
            g = np.asarray(fpx[key])
            paths.append({"root": f"c{m}", "second_view_pose_idx": p["second_view"], "second_view_is_candidate": f"c{sec}" if sec is not None else None,
                          "second_view_frustum_px": {"apex": px(g[0]), "corners": [px(x) for x in g[1:5]]},
                          "score": float(p["q_planner"]), "per_sample_union_value": p["union_value_k"],
                          "root_one_step_gain": float(p["s_one_planner"]), "nodes_scored": p["nodes"]})
        else:
            paths.append({"root": f"c{m}", "second_view_pose_idx": None, "score": float(p["q_planner"]) if p["q_planner"] is not None else float(sc[m]),
                          "note": "no admissible second view: the score is the one-step value"})
    D = C.DISPLAY[s["domain"]]
    st = {"id": s["id"], "domain": s["domain"], "dataset": "MACARONS++" if s["domain"] == "outdoor" else "Matterport3D",
          "scene_id": s["group"], "scene_name": scene_name(s), "start": s["start"], "step": s["t"], "views_observed": s["t"] + 1,
          "fop_case": s["fop_case"],
          "planner": {"name": "D1", "model": "Seen2Map (V3-T0 checkpoint, sha256 " + C.CKPT_SHA[:8] + "...)",
                      "score_definition": SCORE_DEF, "score_unit": score_unit(s, meta["z0"]),
                      "selection_rule": meta["selection_rule"], "lookahead_depth": 2, "samples_used_for_score": 4,
                      "sample_shown_in_images": 0, "candidate_index": "0-based planner index (c0 ... c" + str(N - 1) + ")"},
          "depth_visualization": {"unit": D["unit_short"], "unit_long": D["unit"], "min_depth": D["vmin"], "max_depth": D["vmax"],
                                  "colormap": C.CMAP, "nohit_color": C.NOHIT, "colorbar": "depth_colorbar.png"},
          "new_geometry_visualization": {"new_color": NEW, "next_view_new_color": NEXT, "no_new_color": NONEW, "nohit_color": C.NOHIT,
                                         "hidden_alpha": HIDDEN_ALPHA, "frustum_selected": SEL, "frustum_other": OTHER},
          "overview": {"width": W, "height": H, "base": "scene_base.png", "all": "scene_all.png",
                       "current_camera_px": px(oinfo["current_camera_px"]),
                       "view": {"azimuth_deg": oinfo["view"]["azimuth_deg"], "elevation_deg": oinfo["view"]["elevation_deg"]}},
          "selected_candidate": f"c{pick}",
          "candidates": cands,
          "combined": {"description": "D1 scores each candidate c together with its best next view c2 (two consecutive views, "
                                      "per-sample union of their new cells, mean over the 4 samples). predicted_gain = the score of this best "
                                      "pair; the planner executes only c (it re-plans at the next step).",
                       "paths": paths, "chosen": {"candidate": f"c{pick}", "second_view_pose_idx": meta["paths"][pick].get("second_view")}},
          "checks": {"scores_match_planner_log": True, "selected_matches_log": True, "next_pose_is_selected": bool(meta["checks"]["next_pose_is_pick"]),
                     "replay_checks": {k: v for k, v in meta["checks"].items() if isinstance(v, (bool, int))}}}
    json.dump(st, open(dst + "state.json", "w"), indent=1)
    return st


def cmd_export(_):
    os.makedirs(ASSET, exist_ok=True)
    groups = {"indoor": {"label": "Indoor", "dataset": "Matterport3D", "states": []}, "outdoor": {"label": "Outdoor", "dataset": "MACARONS++", "states": []}}
    for s in STATES:
        st = export_state(s)
        groups[s["domain"]]["states"].append({"id": s["id"], "label": f"{st['scene_name']} · step {s['t']}", "scene_id": s["group"],
                                              "step": s["t"], "n_candidates": len(st["candidates"]), "selected_candidate": st["selected_candidate"],
                                              "fop_case": s["fop_case"], "state_json": dirs(s) + "state.json"})
    man = {"schema_version": "1.0", "section": SECTION, "project": "Seen2Map",
           "description": "One planning step: Seen2Map predicts what each candidate view would see, the D1 planner scores the new "
                          "coverage of each candidate (with its best next view) and executes the best one.",
           "groups": groups}
    json.dump(man, open(ASSET + "manifest.json", "w"), indent=1)
    previews()
    print("exported", {g: len(v["states"]) for g, v in groups.items()})


def previews():
    os.makedirs(ASSET + "previews", exist_ok=True)
    for s in STATES:
        d = ASSET + dirs(s)
        st = json.load(open(d + "state.json"))
        N = len(st["candidates"])
        tw, th = 400, 300
        cols = min(N, 5)
        rows = -(-N // cols)
        top = 900 * 1000 // 1600
        Wp = cols * (tw * 2 + 10) + 10
        Hp = 50 + top + 10 + rows * (th + 40) + 20
        im = Image.new("RGB", (Wp, Hp), "white")
        dr = __import__("PIL.ImageDraw", fromlist=["ImageDraw"]).Draw(im)
        dr.text((10, 12), f"{st['id']}: {st['scene_name']} (start {st['start']}) · step {st['step']} · {N} candidates · selected "
                f"{st['selected_candidate']} · score = D1 predicted gain (two-step)", fill="black", font=B.font(22, True))
        a = Image.open(d + "scene_all.png").convert("RGB").resize((1000, top), Image.LANCZOS)
        nl = Image.open(d + f"{st['selected_candidate']}_new_layer.png").resize((1000, top), Image.LANCZOS)
        a.paste(nl, (0, 0), nl)
        im.paste(a, (10, 50))
        x0 = 1030
        for j, c in enumerate(sorted(st["candidates"], key=lambda c: c["rank"])):
            dr.text((x0, 60 + 26 * j), f"{c['id']}{' *' if c['is_selected'] else ''}  rank {c['rank']}  gain {c['predicted_gain']:.0f}  "
                    f"(one-step {c['one_step_gain']:.0f}){'' if c['eligible_for_selection'] else '  visited'}", fill="black", font=B.font(18, c["is_selected"]))
        for j, c in enumerate(st["candidates"]):
            r, q = divmod(j, cols)
            x, y = 10 + q * (tw * 2 + 10), 50 + top + 10 + r * (th + 40)
            dr.text((x, y), f"{c['id']}{' (selected)' if c['is_selected'] else ''} · gain {c['predicted_gain']:.0f} · rank {c['rank']}",
                    fill="black", font=B.font(17, c["is_selected"]))
            for i, f in enumerate(("pred_depth", "new_in_view")):
                t = Image.open(d + c["images"][f]).convert("RGBA")
                bg = Image.new("RGBA", t.size, "white")
                bg.alpha_composite(t)
                im.paste(bg.convert("RGB").resize((tw, th), Image.LANCZOS), (x + i * tw, y + 26))
        im.save(ASSET + f"previews/{s['id']}_preview.png", optimize=True)


# ------------------------------------------------------------------------------------------------------------- validate
def cmd_validate(_):
    res, bad = {}, []
    man = json.load(open(ASSET + "manifest.json"))
    txt = open(ASSET + "manifest.json").read()
    priv = ["/bsuscratch", "/bsuhome", "jiahui", "work_dirs", "/tmp/"]
    for s in STATES:
        d = ASSET + dirs(s)
        st = json.load(open(d + "state.json"))
        b = json.load(open(CHECK + dirs(s) + "build.json"))
        meta = b["meta"]
        r = {}
        sc = np.asarray([c["predicted_gain"] for c in st["candidates"]])
        r["1_scores_equal_log_bitwise"] = bool(np.array_equal(sc, np.asarray(meta["scores_logged"], np.float64))) and \
            meta["checks"].get("d1_scores_bitwise_equal_log", meta["checks"].get("d1_scores_bitwise_equal_log_0_to_t"))
        r["1_selection_equal_log"] = st["selected_candidate"] == f"c{meta['pick']}" and bool(meta["checks"].get("pick_is_argmax_lowest", meta["checks"].get("picks_equal_log_0_to_t")))
        r["1_best_path_q_recomputed_bitwise"] = bool(meta["checks"]["best_path_q_recomputed_bitwise"])
        r["2_next_pose_is_selected"] = bool(meta["checks"]["next_pose_is_pick"])
        ims = [Image.open(d + f) for f in ("scene_base.png", "scene_all.png")] + [Image.open(d + c["images"]["new_layer"]) for c in st["candidates"]]
        r["3_overview_sizes"] = all(i.size == (W, H) for i in ims)
        base = np.asarray(Image.open(d + "scene_base.png").convert("RGB")).astype(int)
        al = np.asarray(Image.open(d + "scene_all.png").convert("RGB")).astype(int)
        diff = (np.abs(base - al).sum(2) > 0)
        fr = np.zeros((H, W), bool)
        for c in st["candidates"]:                                      # pixels changed by scene_all must lie near a frustum
            f = np.asarray([c["frustum_px"]["apex"]] + c["frustum_px"]["corners"])
            x0, y0 = np.floor(f.min(0) - 12).astype(int)
            x1, y1 = np.ceil(f.max(0) + 12).astype(int)
            fr[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
        r["3_scene_all_differs_only_at_frustums"] = bool(diff.any() and not (diff & ~fr).any())
        r["3_frustum_px_inside_canvas"] = all(0 <= x <= W and 0 <= y <= H for c in st["candidates"] for x, y in [c["frustum_px"]["apex"]] + c["frustum_px"]["corners"])
        r["3_layers_rgba"] = all(Image.open(d + c["images"]["new_layer"]).mode == "RGBA" for c in st["candidates"])
        ok4 = True
        for c in st["candidates"]:
            for f in ("pred_depth", "new_in_view"):
                i = Image.open(d + c["images"][f])
                ok4 &= i.size == (C.CANVAS_W, C.CANVAS_H) and i.mode == "RGBA"
        _, V, X = load_replay(s)
        k_M, fac = meta["k_M"], C.DISPLAY[s["domain"]]["fac"]
        for c in st["candidates"]:                                       # depth PNG == arrays (same colormap / range as FOP)
            dep = depth_of(V[c["id"]], k_M).reshape(C.GH, C.GW) * fac
            ref = B.depth_rgba(dep, np.isfinite(dep), s["domain"])
            ok4 &= bool(np.array_equal(np.asarray(Image.open(d + c["images"]["pred_depth"])), ref))
        r["4_depth_images_reproduce_arrays_fop_colormap_range"] = bool(ok4)
        ok5 = all(cb["rel_diff"] < 1e-6 for cb in b["checks_build"]["values_from_points"])
        for c in st["candidates"]:
            v = V[c["id"]]
            ok5 &= int(v["novel"][0].sum()) == int((v["novel_sid"] == 0).sum())
            nv = np.asarray(Image.open(d + c["images"]["new_in_view"]))[C.Y0:C.Y0 + C.GH * C.UP:C.UP, C.X0:C.X0 + C.GW * C.UP:C.UP, :3]
            ok5 &= bool(np.array_equal((nv == np.round(np.asarray(matplotlib.colors.to_rgb(NEW)) * 255)).all(2), v["novel"][0].reshape(C.GH, C.GW)))
        r["5_new_in_view_and_new_layer_are_the_scored_new_hits"] = bool(ok5)
        r["5_max_rel_diff_value_from_points"] = max(cb["rel_diff"] for cb in b["checks_build"]["values_from_points"])
        files = [d + "state.json", d + "scene_base.png", d + "scene_all.png", d + st["depth_visualization"]["colorbar"]] + \
            [d + f for c in st["candidates"] for f in c["images"].values() if f]
        r["6_files_exist"] = all(os.path.exists(f) for f in files)
        r["7_no_future_input"] = meta["checks"]["next_pose_is_pick"] and b["partial_scene"]["records_used"] == f"0..{s['t']}"
        stx = open(d + "state.json").read()
        r["7_no_internal_paths"] = not any(p in stx for p in priv)
        res[s["id"]] = r
        bad += [f"{s['id']}:{k}" for k, v in r.items() if isinstance(v, bool) and not v]
    for g in man["groups"].values():
        for st in g["states"]:
            if not os.path.exists(ASSET + st["state_json"]):
                bad.append("manifest:" + st["state_json"])
    res["manifest_no_internal_paths"] = not any(p in txt for p in priv)
    if not res["manifest_no_internal_paths"]:
        bad.append("manifest_internal_paths")
    res["all_ok"] = not bad
    json.dump(res, open(RES + "validation.json", "w"), indent=1, default=float)
    print(json.dumps({"all_ok": res["all_ok"]}), "bad", bad)


def cmd_render(a):
    for s in STATES:
        if not a or s["id"] in a:
            render_state(s)


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    {"render": cmd_render, "export": cmd_export, "validate": cmd_validate}[cmd](rest)
