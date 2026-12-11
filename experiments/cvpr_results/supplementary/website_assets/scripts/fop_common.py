"""Website Task 01-A, Future Observation Prediction: shared constants, pool loaders and array builders (CPU only, seen2scene env).

Read-only on every input. Nothing here runs the model: the predictions are the stored, verified single-state replays of the
paper model (V3-T0 EMA@40K, sha256 7ed0ddd7..., planner D1) written for paper Fig. 4:
  outdoor  work_dirs/cvpr_results/overnight_20261110/intermediates/fig4/<scene>_s<k>.npz          (fig/scripts/fig4/fig4_scan.py)
           work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v7/states/<scene>_s<k>.npz       (same script, eiffel / bridge / ...)
  indoor   work_dirs/cvpr_results/exp9_ablation_qualitative/fig4/indoor/<level>_S<start>_t<t>.npz (fig4_indoor_replay.py)
Each state = one refresh step t of a stored closed-loop episode of the paper method + the EXECUTED candidate view (the planner's
pick); K = 4 samples of the planner's own noise maps; GT = the depth the agent really recorded after executing that view
(service record t + 1). The pool loaders, guards and inside-mesh exclusions are the Fig. 4 ones (fig4_select.py, fig4_v7.py),
imported unchanged."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5)) + "/"
FIG4 = REPO + "experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/fig4"
sys.path.insert(0, FIG4)
sys.path.append(REPO.rstrip("/"))                                                      # seen2scene package (rays: dz check only)
sys.path[:0] = [REPO + "experiments/exp5_future_view/task3_full_depth_p1/scripts", REPO + "experiments/exp3b_macaronspp_transfer"]
import fig4_select as FS  # noqa: E402
import fig4_v7 as V7  # noqa: E402  (import redirects FS.state_npz of eiffel / bridge / barts / sestino to the v7 states)
import fig4_panels as FP  # noqa: E402  (cam_center, frustum_world, view_of, voxel_thin; R6 = the Fig. 6 point renderer)
import m_common as MC  # noqa: E402  (frozen camera model of the map fusion: MAGICIAN back-projection)
import p1_full as PF  # noqa: E402  (frozen full_points = the exact point set the D100 fusion integrates into P_t)

R6 = FP.R6
SECTION = "future_observation_prediction"
ASSET = REPO + f"experiments/cvpr_results/supplementary/website_assets/{SECTION}/"      # deployable assets (website)
RES = REPO + f"work_dirs/cvpr_results/supplementary/website_assets/{SECTION}/"            # research-only diagnostics
CKPT_SHA = "7ed0ddd72bb91d1e8c6563f3192201c24a49fe862b49d2387ea8770915145ab6"

OUT_SCENES = ("neuschwanstein", "alhambra", "eiffel", "bridge")                      # Unseen-6 exteriors (no method trained on them)
NAMES = {"neuschwanstein": "Neuschwanstein Castle", "alhambra": "Alhambra", "eiffel": "Eiffel Tower", "bridge": "Manhattan Bridge"}
HOUSE = lambda level: level.split("_L")[0]                                             # noqa: E731
GH, GW, K, SAMPLE = FS.GH, FS.GW, FS.K, 0                                               # 64 x 114 scoring rays; sample k = 0 is shown
RANGE = FS.RANGE                                                                        # 70 runtime units = sensor range (indoor 10 m)
DISPLAY = {
    "outdoor": {"unit": "Macarons++ scene units (non-metric; runtime frame = mesh OBJ x 10)", "unit_short": "scene units", "fac": 1.0,
                "vmin": 0.0, "vmax": 70.0, "ticks": [0, 10, 20, 30, 40, 50, 60, 70]},
    "indoor": {"unit": "metres", "unit_short": "m", "fac": 1.0 / FS.S_RT, "vmin": 0.0, "vmax": 10.0, "ticks": [0, 2, 4, 6, 8, 10]}}
CMAP, NOHIT = "viridis_r", "#BFBFBF"                                                    # = paper Fig. 4 (v5+) colour map / no-surface grey
OBS, CAND = "#3878C5", "#9472CF"
CANVAS_W, CANVAS_H, UP = 800, 600, 7                                                    # 114 x 64 rays -> 798 x 448 px, integer nearest
X0, Y0 = (CANVAS_W - GW * UP) // 2, (CANVAS_H - GH * UP) // 2
VIEW = {"outdoor": {"elev": 35.0, "az_offset": 45.0, "fog": 0.30}, "indoor": {"elev": 60.0, "az_offset": 45.0, "fog": 0.15}}   # = Fig. 4
FR_FRAC = 0.17                                                                          # drawn frustum depth / larger crop extent (schematic)
CUT_M = FP.CUT_M                                                                        # indoor: hide points > min(2 m, 0.8 h) above floor
SENSOR_H, SENSOR_W, FOV = 256, 456, 60.0


def rel(p):
    return os.path.relpath(p, REPO)


def pool(domain):
    if domain == "outdoor":
        return [d for d in V7.pool() if d["group"] in OUT_SCENES]
    return FS.pool("indoor")


def context(domain):
    return V7.context() if domain == "outdoor" else None


def annotate(d, ctx):
    if d["domain"] == "outdoor":
        FS.annotate_outdoor(d, ctx)
    else:
        FS.annotate_indoor(d)


def load(d):
    S = FS.load_state(d)
    z = np.load(S["npz"])
    if d["domain"] == "indoor":
        S["box_m"] = np.asarray(z["box_m"], np.float64)
        S["meta"] = json.loads(str(z["meta_json"]))
    return S


def domain_box(d, S):
    """Runtime box of the space the model represents at this state: outdoor = scene ROI box = P1 domain (settings.json x 10);
    indoor = the refresh region box_m of step t (z-up metres -> runtime y-up x 7, = mp3d_sim.zup_m_to_rt)."""
    if d["domain"] == "outdoor":
        return FS.roi_box(d)
    b = S["box_m"]
    C = np.array([[x, y, z] for x in b[:, 0] for y in b[:, 1] for z in b[:, 2]])
    C = FS.S_RT * np.stack([C[:, 0], C[:, 2], -C[:, 1]], 1)
    return C.min(0), C.max(0)


def unproject(z, i, j, R, T):
    """Runtime world points of sensor pixels (row i, col j) with z-depth z (PyTorch3D: view = world @ R + T, NDC +x left / +y up,
    short side = [-1, 1], pixel centre + 0.5, FoV 60 on the short side) = fig4_select.gt_hit_points for any pixel set."""
    tn = np.tan(np.radians(FOV / 2))
    xn, yn = (SENSOR_W / 2 - (j + 0.5)) / (SENSOR_H / 2), (SENSOR_H / 2 - (i + 0.5)) / (SENSOR_H / 2)
    V = np.stack([xn * tn * z, yn * tn * z, z], 1)
    return (V - np.asarray(T, np.float64)[None]) @ np.asarray(R, np.float64).T


def unproject_pipeline(z, i, j, R, T):
    """Back-projection of the map-fusion pipeline (m_common.pixel_rays, MAGICIAN convention: NDC = W/m - 2u/(m-1)); it is
    256/255 = 0.39 % wider than the renderer's pixel-centre convention above (< 1 px at the image border)."""
    d_y, dz, c = MC.pixel_rays(R, T, np.asarray(j, np.float64), np.asarray(i, np.float64))
    return c[None] + d_y * (np.asarray(z, np.float64) / dz)[:, None]


def svc(d, t):
    return np.load(FS.svc_path(d, t))


def observed_points(d, S):
    """Partial scene P_t as points: p1_full.full_points of the service records 0..t = exactly the points the D100 fusion integrates
    into the model's map (stored 10 % sample points + pipeline back-projection of every other pixel with mask & zbuf < 70), kept
    inside the model's domain box. Indoor: points higher than min(2 m, 0.8 x level height) above the floor are hidden (ceiling;
    display only). Record t + 1 (the future) is never read here. Camera check: the pipeline back-projection of each record's stored
    sample pixels must reproduce its stored sample_points (recorded pose + camera model)."""
    lo, hi = domain_box(d, S)
    cut = None
    if d["domain"] == "indoor":
        card = json.load(open(FP.CARD.format(key=d["group"])))
        cut = (min(CUT_M, 0.8 * float(card["height_m"])), float(card["floor_m"]))
    P, n_rng, n_box, cam_err, used = [], 0, 0, 0.0, []
    for i in range(d["t"] + 1):
        r = svc(d, i)
        zb = np.clip(np.asarray(r["zbuf"], np.float64), 0.5, 750.0).reshape(-1)
        f = np.asarray(r["sample_pixel_flat"], np.int64)
        q = unproject_pipeline(zb[f], f // SENSOR_W, f % SENSOR_W, r["R"], r["T"])
        cam_err = max(cam_err, float(np.abs(q - np.asarray(r["sample_points"], np.float64)).max()) if len(f) else 0.0)
        X, nv = PF.full_points(r)
        X = X.astype(np.float64)
        assert len(X) == nv
        n_rng += len(X)
        X = X[((X >= lo) & (X <= hi)).all(1)]
        n_box += len(X)
        if cut is not None:
            X = X[(X[:, 1] / FS.S_RT - cut[1]) < cut[0]]
        P.append(X)
        used.append(int(np.asarray(r["t"])))
    assert used == list(range(d["t"] + 1)), used
    return np.concatenate(P), {"records_used": f"0..{d['t']}", "n_in_range": n_rng, "n_in_domain": n_box, "camera_check_max_err": cam_err,
                               "ceiling_cut_m_above_floor": None if cut is None else cut[0], "domain_lo": lo.tolist(), "domain_hi": hi.tolist()}


def depth_arrays(d, S):
    """Display-unit arrays [64, 114] (row 0 = top of the image). pred = decoded sample k = 0 (inf = no hit within the sensor range),
    gt = real z-depth of service record t + 1 at pixels (4r + 2, 4c + 2), valid = mask & zbuf < 70; unknown = rays the generative
    model predicts (cls UNKNOWN); on the other rays the decoder returns the partial map's known surface (t_known) or no hit."""
    fac = DISPLAY[d["domain"]]["fac"]
    pred_all = S["dep"].reshape(K, GH, GW) * fac
    gt = S["real_depth"].astype(np.float64).reshape(GH, GW) * fac
    gv = S["real_valid"].astype(bool).reshape(GH, GW)
    unk = (S["cls"] == FS.CLS_UNKNOWN).reshape(GH, GW)
    known = S["known_dep"].reshape(GH, GW) * fac
    return {"pred": pred_all[SAMPLE], "pred_valid": np.isfinite(pred_all[SAMPLE]), "pred_all": pred_all, "gt": np.where(gv, gt, np.nan),
            "gt_valid": gv, "unknown": unk, "known_depth": known}


def sample_metrics(A):
    """Quality of the shown sample (k = 0) against the GT on the rays the model predicts (UNKNOWN) and on all rays."""
    out = {}
    for name, m in (("unknown_rays", A["unknown"]), ("all_rays", np.ones_like(A["unknown"]))):
        if not m.any():
            out[name] = None
            continue
        pv, gv = A["pred_valid"][m], A["gt_valid"][m]
        both = A["pred_valid"] & A["gt_valid"] & m
        tp, fp, fn = int((pv & gv).sum()), int((pv & ~gv).sum()), int((~pv & gv).sum())
        out[name] = {"n": int(m.sum()), "hit_agreement": float((pv == gv).mean()), "hit_f1": float(2 * tp / max(1, 2 * tp + fp + fn)),
                     "pred_hit_share": float(pv.mean()), "gt_hit_share": float(gv.mean()),
                     "median_abs_depth_err_both_hit": float(np.median(np.abs(A["pred"][both] - A["gt"][both]))) if both.any() else None,
                     "n_both_hit": int(both.sum())}
    u = A["unknown"]
    same_known = np.isclose(A["pred"], A["known_depth"], rtol=0, atol=1e-6) & np.isfinite(A["known_depth"])
    gen = u & A["pred_valid"] & ~same_known                     # first hit placed by the model inside unobserved space
    kept = u & A["pred_valid"] & same_known                     # model left the unobserved segment empty -> known surface behind it
    gg = gen & A["gt_valid"]
    out["ray_outcome_shares"] = {"generated_hit_in_unobserved_space": float(gen.mean()), "unknown_segment_empty_known_surface_shown": float(kept.mean()),
                                 "unknown_ray_no_hit": float((u & ~A["pred_valid"]).mean()), "not_predicted_known_or_empty_ray": float((~u).mean())}
    out["generated_hits"] = {"n": int(gen.sum()), "gt_has_surface_share": float(A["gt_valid"][gen].mean()) if gen.any() else None,
                             "median_abs_depth_err": float(np.median(np.abs(A["pred"][gg] - A["gt"][gg]))) if gg.any() else None,
                             "median_gt_depth": float(np.median(A["gt"][gg])) if gg.any() else None}
    fin = np.isfinite(A["pred_all"])
    out["k4_hit_flip_share_on_unknown"] = float((fin.any(0) & ~fin.all(0))[u].mean()) if u.any() else 0.0
    return out
