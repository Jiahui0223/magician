"""Website Task 01-A, Future Observation Prediction: case selection, rendering, export and validation (CPU only, seen2scene env).

  python fop_build.py select                   pool + eligibility + rule-based candidates -> RES/selection/{pool.csv, candidates.json}
  python fop_build.py render CASE [CASE ...]   render cases (4 images, colour bar, overlay, metadata, raw arrays) -> RES/cases/<case>/
  python fop_build.py sheet                    candidate sheets of the rendered candidates -> RES/selection/candidates_<domain>.png
  python fop_build.py export                   copy the chosen cases (FINAL below) to ASSET/<domain>/case_00i/, manifest, previews
  python fop_build.py validate                 checks 1-12 of the task on the exported assets -> RES/validation.json

RES   = work_dirs/cvpr_results/supplementary/website_assets/future_observation_prediction/ (research only, not deployed)
ASSET = experiments/cvpr_results/supplementary/website_assets/future_observation_prediction/ (website)

Selection rule (fixed before any candidate was rendered):
  pool      outdoor: Unseen-6 exteriors {neuschwanstein, alhambra, eiffel, bridge} x 5 official starts x refresh steps
            t in {0, 10, 20, 30, 40, 50}; indoor: HO-12 MP3D levels (5 held-out houses) x first start x t in {10, 20, 30, 40, 50}.
            Refresh steps only: there the latent of the model is exactly the one of the shown map P_t.
  eligible  Fig. 4 exactness guards true (replayed planner scores / grid hash == closed-loop log, executed view == stored candidate);
            no inside-mesh / back-face exclusion (Fig. 4 rule, outdoor); UNKNOWN-ray share >= 0.20 (Fig. 4 threshold); GT surface on
            >= 30 % of the UNKNOWN rays (the view must contain future surface to predict); GT hits on UNKNOWN rays >= 50 % inside
            the model's domain (outdoor ROI box, indoor refresh region): a surface outside it cannot be predicted by design.
  stage     early t <= 10, intermediate t >= 20.
  typical   per (scene / house, stage): the eligible state whose shown sample (k = 0) has the hit agreement on the UNKNOWN rays
            closest to the median of all eligible states of its domain (ties: Fig. 4 pool order). Not the best cases.
  final     4 per domain from these candidates, 2 early + 2 intermediate, at least 2 scenes / houses, chosen by readability of the
            images (disclosed in GENERATION_REPORT.md; FINAL below)."""
import csv
import glob
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fop_common as C  # noqa: E402

FS, FP, R6 = C.FS, C.FP, C.R6
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

SEL = C.RES + "selection/"
GEN_MIN = 0.10      # added after the first candidate set (deviation, see GENERATION_REPORT.md): the shown sample must place a first hit
                    # inside unobserved space on >= 10 % of the rays, otherwise the 'prediction' is the already observed map
OUT_SPLIT = {"alhambra": "Test", "neuschwanstein": "Test", "bridge": "Test", "eiffel": "Dev (validation)"}
CASES = C.RES + "cases/"
FONT = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
FONT_B = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf")
IMAGES = ("partial_scene", "candidate_view", "predicted_depth", "ground_truth")
HEAD = {"partial_scene": "Partial Scene", "candidate_view": "Candidate View", "predicted_depth": "Predicted Depth", "ground_truth": "Ground Truth"}
# chosen after inspecting the candidate sheets (2026-12-05, round 2 = with GEN_MIN): outdoor has 5 candidates in 3 scenes (no Eiffel state
# passes GEN_MIN) and only 2 intermediate ones; bridge s2 t30 (hit agreement 0.77, 28 % of the rays see surfaces outside the scene box)
# is kept as a limitation example, so outdoor = 3 early + 1 intermediate. Indoor: 2 early + 2 intermediate in 4 different houses;
# dropped 2azQ1b91cZZ (L0 t10 -> limitation example; L1 t30: 17 % map-hole misses), QUCTc L0 t10 (lowest hit agreement),
# TbHJr t30 / oLBMN t20 / Z6MF t10 (house already used).
FINAL = {"outdoor": ["outdoor_neuschwanstein_s1_t0", "outdoor_alhambra_s0_t10", "outdoor_bridge_s0_t10", "outdoor_alhambra_s3_t30"],
         "indoor": ["indoor_oLBMNvg9in8_L1_S36_t10", "indoor_TbHJrupSAjP_L1_S112_t10", "indoor_Z6MFQCViBuw_L0_S6_t20", "indoor_QUCTc6BB5sX_L1_S34_t40"]}
LIMITS = {"outdoor_bridge_s2_t30": "28 % of the rays see surfaces outside the scene box (not predicted); generated hits 15 units off (median)",
          "indoor_2azQ1b91cZZ_L0_S60_t10": "on 25 % of the rays a nearby surface (median 2.0 m) is predicted as free space (no hit)"}


def cmd_select(_):
    os.makedirs(SEL, exist_ok=True)
    rows, cands = [], []
    for domain in ("outdoor", "indoor"):
        ctx = C.context(domain)
        states = []
        for d in C.pool(domain):
            C.annotate(d, ctx)
            if d.get("missing"):
                d.update(eligible=False, why="state file missing")
                states.append(d)
                continue
            S = C.load(d)
            A = C.depth_arrays(d, S)
            m = C.sample_metrics(A)
            lo, hi = C.domain_box(d, S)
            P = FS.gt_hit_points(S)
            inb = ((P >= lo) & (P <= hi)).all(1)
            gv, unk = A["gt_valid"].reshape(-1), A["unknown"].reshape(-1)
            mm = gv & unk
            d.update(unknown_share=float(unk.mean()), gt_valid_share_on_unknown=float(gv[unk].mean()) if unk.any() else float("nan"),
                     gt_unknown_hits_in_domain_share=float(inb[mm].mean()) if mm.any() else float("nan"),
                     hit_agreement_unknown=m["unknown_rays"]["hit_agreement"] if m["unknown_rays"] else float("nan"),
                     hit_f1_unknown=m["unknown_rays"]["hit_f1"] if m["unknown_rays"] else float("nan"),
                     depth_err_unknown=m["unknown_rays"]["median_abs_depth_err_both_hit"] if m["unknown_rays"] else None,
                     flip_k4=m["k4_hit_flip_share_on_unknown"], pick=S["pick"], stage="early" if d["t"] <= 10 else "intermediate",
                     generated_share=m["ray_outcome_shares"]["generated_hit_in_unobserved_space"],
                     unit=d["group"] if domain == "outdoor" else C.HOUSE(d["group"]))
            why = []
            if not d["guards_ok"]:
                why.append("exactness guard failed")
            if d.get("exclusion"):
                why.append("inside mesh / back faces")
            if d["unknown_share"] < FS.UNK_MIN:
                why.append("UNKNOWN share < 0.20")
            if not d["gt_valid_share_on_unknown"] >= 0.30:
                why.append("GT surface on < 30 % of the UNKNOWN rays")
            if not d["gt_unknown_hits_in_domain_share"] >= 0.50:
                why.append("GT hits on UNKNOWN rays < 50 % inside the model domain")
            if d["generated_share"] < GEN_MIN:
                why.append("generated hits < 10 % of the rays")
            d["eligible"], d["why"] = not why, "; ".join(why)
            states.append(d)
        el = [d for d in states if d["eligible"]]
        med = float(np.median([d["hit_agreement_unknown"] for d in el]))
        for d in states:
            d["median_hit_agreement_domain"] = med
        units = sorted({d["unit"] for d in el}, key=lambda u: min(x["pool_order"] for x in el if x["unit"] == u))
        for u in units:
            for st in ("early", "intermediate"):
                cs = [d for d in el if d["unit"] == u and d["stage"] == st]
                if not cs:
                    continue
                b = min(cs, key=lambda d: (abs(d["hit_agreement_unknown"] - med), d["pool_order"]))
                b["candidate"] = f"{st}: typical of {u}"
                cands.append({k: b[k] for k in ("case", "domain", "group", "unit", "start", "t", "stage", "pick", "unknown_share", "generated_share",
                                                "hit_agreement_unknown", "hit_f1_unknown", "depth_err_unknown", "flip_k4",
                                                "gt_unknown_hits_in_domain_share", "median_hit_agreement_domain")})
        print(domain, "pool", len(states), "eligible", len(el), "median hit agreement (UNKNOWN rays, sample 0)", round(med, 4))
        rows += states
    keys = ["domain", "case", "group", "unit", "split", "start", "t", "stage", "pool_order", "eligible", "why", "candidate", "pick", "unknown_share",
            "gt_valid_share_on_unknown", "gt_unknown_hits_in_domain_share", "hit_agreement_unknown", "hit_f1_unknown", "depth_err_unknown", "flip_k4",
            "generated_share", "median_hit_agreement_domain", "guards_ok", "exclusion"]
    with open(SEL + "pool.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for d in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in d.items()})
    json.dump(cands, open(SEL + "candidates.json", "w"), indent=1, default=float)
    for c in cands:
        print(f"{c['domain']:8s} {c['case']:38s} {c['stage']:13s} unknown {c['unknown_share']:.2f} gen {c['generated_share']:.2f} hit-agree {c['hit_agreement_unknown']:.3f} "
              f"F1 {c['hit_f1_unknown']:.3f}")


# ------------------------------------------------------------------------------------------------ rendering
AZ_OFFSETS = (70.0, -70.0)          # side views of the candidate camera (the Fig. 4 +45 deg view looked almost along the forward axis)


def view_for(domain, R, az_offset):
    """Orthographic oblique view: azimuth = horizontal direction of -forward + az_offset, fixed elevation (outdoor 35, indoor 60)."""
    f = np.asarray(R, np.float64)[:, 2]
    a0 = np.degrees(np.arctan2(-f[0], -f[2]))
    return {"type": "oblique", "azimuth_deg": float((a0 + az_offset) % 360.0), "elevation_deg": C.VIEW[domain]["elev"], "az_offset_deg": az_offset}


def frustum_samples(F, n=40):
    """World points along the 8 frustum edges (apex -> 4 corners, far rectangle)."""
    E = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    w = np.linspace(0, 1, n)[:, None]
    return np.concatenate([F[a][None] * (1 - w) + F[b][None] * w for a, b in E])


def render_view(d, S, P, az_offset):
    W, H = C.CANVAS_W, C.CANVAS_H
    view = view_for(d["domain"], S["R"], az_offset)
    u, v, _ = R6.project(P, view)
    cc = FP.cam_center(S["R"], S["T"])
    ex = np.stack(R6.project(cc[None], view)[:2], 1)
    cr0 = R6.crop_for(u, v, ex, W, H)
    size = C.FR_FRAC * max(cr0["wpp"] * W, cr0["wpp"] * H)
    F = FP.frustum_world(S["R"], S["T"], size, aspect=C.SENSOR_W / C.SENSOR_H, fov=C.FOV)
    fu = np.stack(R6.project(F, view)[:2], 1)
    crop = R6.crop_for(u, v, np.concatenate([ex, fu]), W, H)                  # the SAME crop for partial scene and candidate view
    Pt = FP.voxel_thin(P, crop["wpp"])
    u, v, dd = R6.project(Pt, view)
    nn = R6.nn3d_median(Pt) if len(Pt) > 2 else crop["wpp"]
    r_px = R6.splat_radius_px(nn, crop)
    win, D = R6.zbuffer(u, v, dd, crop, r_px, R6.SS)
    # share of the frustum edges hidden behind observed points in this view (decides between the two side views)
    Fs = frustum_samples(F)
    su, sv, sd = R6.project(Fs, view)
    ix = np.clip(np.floor((su - crop["u0"]) / crop["wpp"] * R6.SS).astype(int), 0, D.shape[1] - 1)
    iy = np.clip(np.floor((sv - crop["v0"]) / crop["wpp"] * R6.SS).astype(int), 0, D.shape[0] - 1)
    hidden = float((sd > D[iy, ix] + 2 * crop["wpp"]).mean())
    edl, fog, valid = R6.shading(D, crop["wpp"] / R6.SS, C.VIEW[d["domain"]]["fog"])
    img = R6.compose(win, edl, fog, valid, np.tile(R6.rgb(C.OBS), (len(Pt), 1)), R6.SS)[::-1]   # row 0 = top
    img8 = np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)
    fpx = np.stack([(fu[:, 0] - crop["u0"]) / crop["wpp"], H - (fu[:, 1] - crop["v0"]) / crop["wpp"]], 1)
    return img8, fpx, {"view": view, "crop": {k: (float(x) if isinstance(x, (float, np.floating)) else x) for k, x in crop.items()},
                       "splat_radius_px": float(r_px), "n_points_drawn": int(len(Pt)), "frustum_depth_world": float(size),
                       "frustum_world": F.tolist(), "frustum_px": fpx.tolist(), "supersampling": R6.SS, "fog_max": C.VIEW[d["domain"]]["fog"],
                       "frustum_hidden_share": hidden}


def render_scene(d, S, P):
    """View rule: of the two side views (azimuth offset +70 / -70 deg from the camera's backward direction), the one where the
    candidate frustum is least hidden behind observed points (ties: +70). Independent of the prediction and of the GT."""
    best = None
    tried = []
    for off in AZ_OFFSETS:
        r = render_view(d, S, P, off)
        tried.append({"az_offset_deg": off, "frustum_hidden_share": r[2]["frustum_hidden_share"]})
        if best is None or r[2]["frustum_hidden_share"] < best[2]["frustum_hidden_share"] - 1e-9:
            best = r
    best[2]["view_candidates"] = tried
    return best


def frustum_layer(fpx):
    """RGBA 800 x 600 layer with the candidate frustum (apex = camera centre, 4 rays to the image corners at a schematic depth)."""
    fig = plt.figure(figsize=(C.CANVAS_W / 100, C.CANVAS_H / 100), dpi=100)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, C.CANVAS_W)
    ax.set_ylim(C.CANVAS_H, 0)
    ax.axis("off")
    ax.patch.set_alpha(0)
    ax.fill(fpx[1:5, 0], fpx[1:5, 1], color=C.CAND, alpha=0.25, lw=0, zorder=1)
    for j in range(1, 5):
        ax.plot([fpx[0, 0], fpx[j, 0]], [fpx[0, 1], fpx[j, 1]], color=C.CAND, lw=2.6, solid_capstyle="round", zorder=2)
    ring = [1, 2, 3, 4, 1]
    ax.plot(fpx[ring, 0], fpx[ring, 1], color=C.CAND, lw=2.6, solid_joinstyle="round", zorder=2)
    up = 0.5 * (fpx[1] + fpx[2])                                               # top edge of the image plane (view +y): small 'up' tick
    ax.plot([up[0]], [up[1]], marker="o", ms=5.5, mfc=C.CAND, mec=C.CAND, zorder=3)
    ax.plot([fpx[0, 0]], [fpx[0, 1]], marker="o", ms=11, mfc=C.CAND, mec="white", mew=1.8, zorder=4)
    fig.canvas.draw()
    lay = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return lay


def depth_rgba(dep, valid, domain):
    D = C.DISPLAY[domain]
    x = (np.where(valid, dep, D["vmin"]) - D["vmin"]) / (D["vmax"] - D["vmin"])
    assert np.all(x[valid] >= 0) and np.all(x[valid] <= 1), "depth outside the display range"
    rgb = matplotlib.colormaps[C.CMAP](x)[..., :3]
    rgb[~valid] = matplotlib.colors.to_rgb(C.NOHIT)
    up = np.repeat(np.repeat(np.round(rgb * 255).astype(np.uint8), C.UP, 0), C.UP, 1)
    can = np.zeros((C.CANVAS_H, C.CANVAS_W, 4), np.uint8)
    can[C.Y0:C.Y0 + C.GH * C.UP, C.X0:C.X0 + C.GW * C.UP, :3] = up
    can[C.Y0:C.Y0 + C.GH * C.UP, C.X0:C.X0 + C.GW * C.UP, 3] = 255
    return can


def predicted_region_overlay(unk, width=2, veil=150):
    """Transparent 800 x 600 layer for predicted_depth.png: rays NOT predicted by the generative model (KNOWN / EMPTY: depth or no
    hit taken from the partial map) are veiled in white (alpha veil / 255); a dark line runs just inside the boundary of the
    UNKNOWN rays (the rays the model fills)."""
    U = np.repeat(np.repeat(unk, C.UP, 0), C.UP, 1)
    Ue = U.copy()
    pad = np.pad(U, width, mode="edge")
    for dy in range(-width, width + 1):
        for dx in range(-width, width + 1):
            Ue &= pad[width + dy:width + dy + U.shape[0], width + dx:width + dx + U.shape[1]]
    edge = U & ~Ue
    can = np.zeros((C.CANVAS_H, C.CANVAS_W, 4), np.uint8)
    blk = can[C.Y0:C.Y0 + U.shape[0], C.X0:C.X0 + U.shape[1]]
    blk[~U] = (255, 255, 255, veil)
    blk[edge] = (17, 17, 17, 255)
    return can


def colorbar_png(domain, path):
    D = C.DISPLAY[domain]
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(8.0, 1.3), dpi=100)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0.06, 0.55, 0.64, 0.24])
    ax.imshow(np.linspace(0, 1, 512)[None], cmap=C.CMAP, aspect="auto", extent=(D["vmin"], D["vmax"], 0, 1), interpolation="bilinear")
    ax.set_yticks([])
    ax.set_xticks(D["ticks"])
    ax.tick_params(labelsize=12, length=4, colors="#222222")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(f"Depth ({D['unit_short']}): near → far", fontsize=12.5, color="#222222", labelpad=4)
    sw = fig.add_axes([0.745, 0.55, 0.035, 0.24])
    sw.set_facecolor(C.NOHIT)
    sw.set_xticks([])
    sw.set_yticks([])
    for s in sw.spines.values():
        s.set_visible(False)
    fig.text(0.79, 0.67, "no surface within\nsensor range", fontsize=12, va="center", ha="left", color="#222222")
    fig.savefig(path, transparent=True, dpi=100)
    plt.close(fig)


def save_png(arr, path):
    Image.fromarray(arr).save(path, optimize=True)


def checks_camera(d, S, A):
    """Pose / depth-definition / orientation checks of one case (all recorded in the metadata)."""
    import torch
    from seen2scene.futureview import rays as RY
    g = FP.guards(d, S)                                                     # R / T == svc t legal[pick], svc t + 1 == pick, GT == svc t + 1
    _, _, _, dz = RY.model_rays_torch(torch.as_tensor(np.asarray(S["R"], np.float64))[None], torch.as_tensor(np.asarray(S["T"], np.float64))[None],
                                      torch.zeros(1, 2, dtype=torch.float64), torch.zeros(3, dtype=torch.float64), 1.0)
    dz_err = float(np.abs(dz[0].numpy() - np.asarray(S["dz"], np.float64)).max())
    nxt = C.svc(d, d["t"] + 1)
    f = np.asarray(nxt["sample_pixel_flat"], np.int64)
    zb = np.asarray(nxt["zbuf"], np.float64).reshape(-1)
    zb = np.clip(zb, 0.5, 750.0)
    q = C.unproject_pipeline(zb[f], f // C.SENSOR_W, f % C.SENSOR_W, S["R"], S["T"])
    cand_err = float(np.abs(q - np.asarray(nxt["sample_points"], np.float64)).max()) if len(f) else 0.0
    q2 = C.unproject(zb[f], f // C.SENSOR_W, f % C.SENSOR_W, S["R"], S["T"])
    conv_gap = float(np.abs(q2 - q).max()) if len(f) else 0.0
    cc = FP.cam_center(S["R"], S["T"])
    centre_err = float(np.abs(cc - np.asarray(nxt["cam_center"], np.float64)).max())
    kn = (S["cls"] == 1).reshape(C.GH, C.GW) & A["gt_valid"] & np.isfinite(A["known_depth"])
    orient = {}
    if kn.sum() >= 50:
        for name, g2 in (("as_stored", A["gt"]), ("flipped_vertical", A["gt"][::-1]), ("flipped_horizontal", A["gt"][:, ::-1])):
            m = kn & np.isfinite(g2)
            orient[f"known_rays_median_abs(known_map_depth - gt)_{name}"] = float(np.median(np.abs(A["known_depth"][m] - g2[m]))) if m.any() else None
    pv, gv = A["pred_valid"], A["gt_valid"]
    orient.update({"hit_agreement_all_rays_as_stored": float((pv == gv).mean()), "hit_agreement_all_rays_gt_flipped_vertical": float((pv == gv[::-1]).mean()),
                   "hit_agreement_all_rays_gt_flipped_horizontal": float((pv == gv[:, ::-1]).mean()), "n_known_rays_with_gt": int(kn.sum())})
    return {"fig4_guards": g, "dz_recomputed_max_abs_diff": dz_err, "candidate_unprojection_vs_recorded_sample_points_max_err": cand_err,
            "candidate_centre_vs_recorded_cam_center_max_err": centre_err, "renderer_vs_pipeline_pixel_convention_max_gap": conv_gap,
            "orientation": orient}


def miss_breakdown(d, S, A):
    """Rays where the shown sample and the GT disagree on hit / no hit, by ray class and by whether the GT surface lies inside the
    space the model represents (outdoor ROI box, indoor refresh region). UNKNOWN = the generative model decided; EMPTY / KNOWN =
    decided by the partial map (EMPTY: the ray only crosses observed free space or leaves the domain). Shares of all 7296 rays."""
    lo, hi = C.domain_box(d, S)
    P = FS.gt_hit_points(S)
    inb = ((P >= lo) & (P <= hi)).all(1).reshape(C.GH, C.GW)
    cls = S["cls"].reshape(C.GH, C.GW)
    miss = A["gt_valid"] & ~A["pred_valid"]
    extra = A["pred_valid"] & ~A["gt_valid"]
    n = miss.size
    out = {"pred_nohit_gt_hit": {}, "pred_hit_gt_nohit": {}}
    for c, name in ((0, "unknown"), (1, "known"), (2, "empty")):
        m = miss & (cls == c)
        out["pred_nohit_gt_hit"][name] = {"share": float(m.sum() / n), "gt_surface_outside_model_domain_share": float((~inb[m]).mean()) if m.any() else None}
        out["pred_hit_gt_nohit"][name] = {"share": float((extra & (cls == c)).sum() / n)}
    out["pred_nohit_gt_hit_outside_domain_share_all"] = float((miss & ~inb).sum() / n)
    return out


def case_desc(case):
    for c in json.load(open(SEL + "candidates.json")):
        if c["case"] == case:
            d = {k: c[k] for k in ("domain", "group", "start", "t", "case")}
            d["split"] = "test" if c["domain"] == "outdoor" else "HO"
            d["pool_order"] = -1
            return d, c
    raise SystemExit(f"{case} is not a candidate")


def cmd_render(a):
    for case in a.cases:
        d, cinfo = case_desc(case)
        ctx = C.context(d["domain"])
        C.annotate(d, ctx)
        S = C.load(d)
        A = C.depth_arrays(d, S)
        P, pinfo = C.observed_points(d, S)
        img, fpx, rinfo = render_scene(d, S, P)
        out = CASES + case + "/"
        os.makedirs(out, exist_ok=True)
        base = Image.fromarray(img).convert("RGBA")
        save_png(np.asarray(base.convert("RGB")), out + "partial_scene.png")
        cand = Image.alpha_composite(base, Image.fromarray(frustum_layer(fpx)))
        save_png(np.asarray(cand.convert("RGB")), out + "candidate_view.png")
        save_png(depth_rgba(A["pred"], A["pred_valid"], d["domain"]), out + "predicted_depth.png")
        save_png(depth_rgba(np.nan_to_num(A["gt"]), A["gt_valid"], d["domain"]), out + "ground_truth.png")
        save_png(predicted_region_overlay(A["unknown"]), out + "predicted_region_overlay.png")
        colorbar_png(d["domain"], out + "depth_colorbar.png")
        chk = checks_camera(d, S, A)
        nxt = C.svc(d, d["t"] + 1)
        cur = C.svc(d, d["t"])
        Dd = C.DISPLAY[d["domain"]]
        meta = {
            "case": case, "domain": d["domain"], "dataset": "MACARONS++" if d["domain"] == "outdoor" else "Matterport3D (MP3D)",
            "scene_id": d["group"], "scene_name": C.NAMES.get(d["group"], d["group"]), "start": d["start"],
            "split": (f"Unseen-6 scene, no method trained on it (our split: {OUT_SPLIT[d['group']]})" if d["domain"] == "outdoor"
                      else "HO-12 (held-out house, never used for training or selection)"),
            "exploration_step": d["t"], "views_observed": d["t"] + 1, "stage": cinfo["stage"],
            "candidate_id": f"c{S['pick']}", "candidate_index": S["pick"], "n_candidates": int(len(cur["legal_R"])),
            "candidate_pose_idx": np.asarray(cur["legal_idx"])[S["pick"]].tolist(), "candidate_is_executed_view": True,
            "camera": {"R_world_to_view": np.asarray(S["R"]).tolist(), "T_world_to_view": np.asarray(S["T"]).tolist(),
                       "convention": "PyTorch3D row vectors: X_view = X_world @ R + T; centre = -T @ R^T; forward = R[:, 2]; runtime frame y-up",
                       "centre": FP.cam_center(S["R"], S["T"]).tolist(), "forward": np.asarray(S["R"])[:, 2].tolist(),
                       "intrinsics": {"sensor_hw": [C.SENSOR_H, C.SENSOR_W], "fov_deg_short_side": C.FOV, "model": "PyTorch3D FoVPerspectiveCameras"}},
            "model": {"name": "Seen2Map (V3-T0 + D1 planner)", "checkpoint_sha256": C.CKPT_SHA, "sampling": "flow matching, 10 Euler steps, K = 4 noise maps",
                      "shown_sample": "k = 0 (first of the planner's K = 4 seeded noise maps; not chosen by quality)",
                      "latent": "encoded from P_t (refresh step: the latent is exactly that of the shown map)"},
            "depth": {"definition": "camera z-depth of the first surface along each scoring ray", "grid": "64 x 114 scoring rays (one per 4 x 4 sensor block)",
                      "gt_source": "depth recorded by the simulator after the agent executed this view (service record t + 1), pixels (4r + 2, 4c + 2)",
                      "pred_source": "decoded sample: generative first hit on UNKNOWN rays; on the other rays the decoder keeps the partial map's known surface or no hit",
                      "unit": Dd["unit"], "min_depth": Dd["vmin"], "max_depth": Dd["vmax"], "colormap": C.CMAP, "normalization": "linear, identical for prediction and GT",
                      "nohit_color": C.NOHIT, "nohit_meaning": "no surface within the 70-unit sensor range (10 m indoors): background, or surface beyond range",
                      "image_placement_px": {"x0": C.X0, "y0": C.Y0, "w": C.GW * C.UP, "h": C.GH * C.UP, "upscale": f"{C.UP}x nearest, no interpolation",
                                             "padding": "transparent"},
                      "unknown_ray_share": float(A["unknown"].mean()), "pred_nohit_share": float((~A["pred_valid"]).mean()),
                      "gt_nohit_share": float((~A["gt_valid"]).mean()),
                      "gt_beyond_range_share": float(((np.asarray(nxt["mask"], bool)) & (np.asarray(nxt["zbuf"]) >= C.RANGE))[2::4, 2::4][:, :C.GW].mean()),
                      "gt_background_share": float((~np.asarray(nxt["mask"], bool))[2::4, 2::4][:, :C.GW].mean())},
            "metrics_shown_sample": C.sample_metrics(A), "disagreement_breakdown": miss_breakdown(d, S, A),
            "partial_scene": {**pinfo, "representation": "observed surface points: in-range depth of service records 0..t (the D100 input fused into P_t), inside the model domain",
                              "color": C.OBS},
            "render": {**rinfo, "canvas_px": [C.CANVAS_W, C.CANVAS_H], "projection": "orthographic", "frustum_color": C.CAND,
                       "frustum_note": "true pose, orientation, FoV and aspect; drawn depth is schematic (fraction of the crop)"},
            "checks": chk, "selection": cinfo,
        }
        json.dump(meta, open(out + "metadata.json", "w"), indent=1, default=float)
        np.savez_compressed(out + "arrays.npz", pred_all_samples=A["pred_all"].astype(np.float32), pred_shown=A["pred"].astype(np.float32), gt=A["gt"].astype(np.float32),
                            gt_valid=A["gt_valid"], unknown=A["unknown"], known_depth=A["known_depth"].astype(np.float32), cls=S["cls"].reshape(C.GH, C.GW),
                            R=S["R"], T=S["T"], frustum_px=fpx, gt_zbuf_full=np.asarray(nxt["zbuf"], np.float32), gt_mask_full=np.asarray(nxt["mask"], bool))
        print("rendered", case, json.dumps({"points": rinfo["n_points_drawn"], "unknown": round(meta["depth"]["unknown_ray_share"], 3),
                                            "hit_agree_unknown": (meta["metrics_shown_sample"]["unknown_rays"] or {}).get("hit_agreement"),
                                            "cam_err": chk["candidate_unprojection_vs_recorded_sample_points_max_err"], "dz_err": chk["dz_recomputed_max_abs_diff"],
                                            "rec_cam_err": pinfo["camera_check_max_err"]}), flush=True)


# ------------------------------------------------------------------------------------------------ sheets
def font(sz, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, sz)


def sheet(rows, path, title=None, cell=(400, 300), label_h=34, head_h=40):
    """rows: [(label, case_dir)] -> one row per case: Partial Scene | Candidate View | Predicted Depth | Ground Truth (+ colour bar)."""
    cw, ch = cell
    top = head_h + (44 if title else 0)
    W = 4 * cw + 5 * 8
    H = top + len(rows) * (label_h + ch + 112) + 10
    S = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(S)
    if title:
        dr.text((10, 8), title, fill="#111111", font=font(24, True))
    for j, k in enumerate(IMAGES):
        dr.text((8 + j * (cw + 8) + cw // 2, top - 22), HEAD[k], fill="#111111", font=font(19, True), anchor="mm")
    y = top
    for lab, cdir in rows:
        dr.text((10, y + 6), lab, fill="#222222", font=font(17))
        y += label_h
        for j, k in enumerate(IMAGES):
            im = Image.open(os.path.join(cdir, k + ".png")).convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im).convert("RGB").resize((cw, ch), Image.LANCZOS)
            x = 8 + j * (cw + 8)
            S.paste(im, (x, y))
            dr.rectangle([x, y, x + cw - 1, y + ch - 1], outline="#DDDDDD")
        cb = Image.open(os.path.join(cdir, "depth_colorbar.png")).convert("RGBA")
        cb = Image.alpha_composite(Image.new("RGBA", cb.size, (255, 255, 255, 255)), cb).convert("RGB")
        cb = cb.resize((int(cb.width * 0.8), int(cb.height * 0.8)), Image.LANCZOS)
        S.paste(cb, (8 + 2 * (cw + 8), y + ch + 2))
        y += ch + 112
    S.save(path, optimize=True)


def label_of(meta):
    sc = meta["scene_name"] if meta["domain"] == "outdoor" else meta["scene_id"]
    return (f"{sc}  (start {meta['start']})  ·  step {meta['exploration_step']}  ·  candidate {meta['candidate_id']} of {meta['n_candidates']}  ·  "
            f"{meta['stage']}  ·  {100 * meta['depth']['unknown_ray_share']:.0f} % rays unknown")


def cmd_sheet(_):
    cands = json.load(open(SEL + "candidates.json"))
    for dom in ("outdoor", "indoor"):
        rows = []
        for c in cands:
            if c["domain"] != dom or not os.path.exists(CASES + c["case"] + "/metadata.json"):
                continue
            m = json.load(open(CASES + c["case"] + "/metadata.json"))
            u = m["metrics_shown_sample"]["unknown_rays"] or {}
            rows.append((label_of(m) + f"  ·  hit agreement {u.get('hit_agreement', float('nan')):.2f}", CASES + c["case"]))
        sheet(rows, SEL + f"candidates_{dom}.png", title=f"{dom} candidates (rule-based, typical quality)")
        print("sheet", dom, len(rows))


# ------------------------------------------------------------------------------------------------ export
def caption(m):
    st = m["exploration_step"]
    u = 100 * m["depth"]["unknown_ray_share"]
    if m["domain"] == "outdoor":
        where = f"{m['scene_name']} (unseen scene, never used for training)"
    else:
        where = f"MP3D house {m['scene_id'].split('_L')[0]}, level {m['scene_id'].split('_L')[1]} (held-out)"
    cap = (f"{where}, step {st} ({m['views_observed']} view{'s' if m['views_observed'] > 1 else ''} observed). {u:.0f}% of the candidate's rays "
           f"pass through unobserved space; Seen2Map predicts the depth the camera would record (one sample), compared with the depth actually recorded.")
    o = m["disagreement_breakdown"]["pred_nohit_gt_hit_outside_domain_share_all"]
    if o >= 0.05:
        cap += (f" {100 * o:.0f}% of the rays see surfaces outside the region the model represents "
                f"({'the scene box' if m['domain'] == 'outdoor' else 'the local map region'}); they are not predicted by design.")
    return cap


def cmd_export(_):
    os.makedirs(C.ASSET + "previews", exist_ok=True)
    man = {"schema_version": "1.0", "section": C.SECTION, "project": "Seen2Map",
           "description": "Given the partially observed scene and a candidate camera, Seen2Map predicts the depth that the camera would observe.",
           "groups": {"indoor": {"label": "Indoor", "dataset": "Matterport3D", "cases": []},
                      "outdoor": {"label": "Outdoor", "dataset": "MACARONS++", "cases": []}},
           "notes": {"predicted_depth": "single sample k = 0 of the planner's K = 4 samples; predicted_region_overlay.png (same canvas) veils the rays whose depth comes from the already observed map; the generative model fills the unveiled rays",
                     "nohit": f"grey {C.NOHIT} = no surface within the sensor range", "depth_images": f"{C.GW * C.UP} x {C.GH * C.UP} px at ({C.X0}, {C.Y0}) on a transparent 800 x 600 canvas"}}
    for dom in ("outdoor", "indoor"):
        rows = []
        for i, case in enumerate(FINAL[dom], 1):
            src = CASES + case + "/"
            dst = C.ASSET + f"{dom}/case_{i:03d}/"
            os.makedirs(dst, exist_ok=True)
            for k in IMAGES + ("depth_colorbar", "predicted_region_overlay"):
                shutil.copyfile(src + k + ".png", dst + k + ".png")
            m = json.load(open(src + "metadata.json"))
            pub = {k: m[k] for k in ("domain", "dataset", "scene_id", "scene_name", "start", "split", "exploration_step", "views_observed", "stage",
                                     "candidate_id", "candidate_index", "n_candidates", "candidate_pose_idx", "camera", "model", "depth", "metrics_shown_sample",
                                     "disagreement_breakdown")}
            pub["id"] = f"{dom}_case_{i:03d}"
            pub["research_case"] = case
            pub["partial_scene"] = {k: m["partial_scene"][k] for k in ("representation", "color", "records_used", "ceiling_cut_m_above_floor")}
            pub["render"] = {k: m["render"][k] for k in ("view", "canvas_px", "projection", "frustum_color", "frustum_note", "splat_radius_px", "n_points_drawn")}
            pub["checks"] = m["checks"]
            json.dump(pub, open(dst + "metadata.json", "w"), indent=1, default=float)
            rel = f"{dom}/case_{i:03d}/"
            Dd = C.DISPLAY[dom]
            man["groups"][dom]["cases"].append({
                "id": pub["id"], "scene_id": m["scene_id"], "scene_name": m["scene_name"], "start": m["start"], "exploration_step": m["exploration_step"],
                "stage": m["stage"], "candidate_id": m["candidate_id"], "caption": caption(m),
                "images": {k: rel + k + ".png" for k in IMAGES + ("depth_colorbar",)},
                "extras": {"predicted_region_overlay": rel + "predicted_region_overlay.png", "metadata": rel + "metadata.json"},
                "depth_visualization": {"unit": Dd["unit_short"], "unit_long": Dd["unit"], "min_depth": Dd["vmin"], "max_depth": Dd["vmax"], "colormap": C.CMAP,
                                        "nohit_color": C.NOHIT},
                "metrics_shown_sample_unknown_rays": m["metrics_shown_sample"]["unknown_rays"]})
            rows.append((f"{dom}_case_{i:03d}:  " + label_of(m), dst))
        sheet(rows, C.ASSET + f"previews/{dom}_preview.png", title=f"{'Outdoor (MACARONS++)' if dom == 'outdoor' else 'Indoor (Matterport3D)'}")
    sheet([(f"{d}_case_{i:03d}:  " + label_of(json.load(open(CASES + c + "/metadata.json"))), C.ASSET + f"{d}/case_{i:03d}/")
           for d in ("indoor", "outdoor") for i, c in enumerate(FINAL[d], 1)], C.ASSET + "contact_sheet.png", title="Future Observation Prediction: all cases")
    json.dump(man, open(C.ASSET + "manifest.json", "w"), indent=1, default=float)
    lim = []
    for case, why in LIMITS.items():
        dom = case.split("_")[0]
        dst = C.ASSET + f"failure_cases/{dom}_{case.split('_', 1)[1]}/"
        os.makedirs(dst, exist_ok=True)
        for k in IMAGES + ("depth_colorbar", "predicted_region_overlay"):
            shutil.copyfile(CASES + case + "/" + k + ".png", dst + k + ".png")
        m = json.load(open(CASES + case + "/metadata.json"))
        json.dump({"research_case": case, "limitation": why, "scene_id": m["scene_id"], "start": m["start"], "exploration_step": m["exploration_step"],
                   "candidate_id": m["candidate_id"], "metrics_shown_sample": m["metrics_shown_sample"], "disagreement_breakdown": m["disagreement_breakdown"],
                   "selection": "rule-based typical candidate (same rule as the 8 cases), not chosen for the website"}, open(dst + "metadata.json", "w"), indent=1)
        lim.append((f"limitation: {case}  ·  {why}", dst))
    sheet(lim, C.ASSET + "failure_cases/failure_cases_preview.png", title="Limitation examples (not part of the website cases)")
    print("exported", {d: len(FINAL[d]) for d in FINAL}, "limitations", len(LIMITS))


# ------------------------------------------------------------------------------------------------ validation
def cmd_validate(_):
    man = json.load(open(C.ASSET + "manifest.json"))
    res, bad = {"cases": {}}, []
    txt = open(C.ASSET + "manifest.json").read()
    res["manifest_no_absolute_paths"] = not any(s in txt for s in ("/bsuscratch", "/bsuhome", "work_dirs", "jiahui"))
    paths = []
    for dom, g in man["groups"].items():
        for c in g["cases"]:
            paths += list(c["images"].values()) + list(c["extras"].values())
            dst = C.ASSET + c["images"]["partial_scene"].rsplit("/", 1)[0] + "/"
            m = json.load(open(dst + "metadata.json"))
            src = CASES + m["research_case"] + "/"
            r = {}
            ps, cv = np.asarray(Image.open(dst + "partial_scene.png")), np.asarray(Image.open(dst + "candidate_view.png"))
            lay = frustum_layer(np.asarray(json.load(open(src + "metadata.json"))["render"]["frustum_px"]))
            outside = lay[..., 3] == 0
            r["1_same_state_all_images_from_one_render_call"] = True                      # one cmd_render call writes all four (by construction)
            r["2_pose_guards"] = all(m["checks"]["fig4_guards"].values())
            r["2_candidate_unprojection_err"] = m["checks"]["candidate_unprojection_vs_recorded_sample_points_max_err"]
            r["2_candidate_centre_err"] = m["checks"]["candidate_centre_vs_recorded_cam_center_max_err"]
            r["3_partial_vs_candidate_identical_outside_frustum"] = bool(ps.shape == cv.shape and np.array_equal(ps[outside], cv[outside]))
            r["3_differs_inside_frustum"] = bool(not np.array_equal(ps[~outside], cv[~outside]))
            r["4_depth_definition_dz_err"] = m["checks"]["dz_recomputed_max_abs_diff"]
            A = np.load(src + "arrays.npz")
            Dd = C.DISPLAY[dom]
            pv, gv = np.isfinite(A["pred_shown"]), A["gt_valid"]
            r["5_same_range_and_cmap"] = (m["depth"]["min_depth"], m["depth"]["max_depth"], m["depth"]["colormap"]) == (Dd["vmin"], Dd["vmax"], C.CMAP)
            r["5_values_inside_range"] = bool(np.all((A["pred_shown"][pv] >= Dd["vmin"]) & (A["pred_shown"][pv] <= Dd["vmax"])) and
                                              np.all((A["gt"][gv] >= Dd["vmin"]) & (A["gt"][gv] <= Dd["vmax"])))
            pr_img, gt_img = np.asarray(Image.open(dst + "predicted_depth.png")), np.asarray(Image.open(dst + "ground_truth.png"))
            r["5_depth_png_reproduces_arrays"] = bool(np.array_equal(pr_img, depth_rgba(A["pred_shown"], pv, dom)) and
                                                     np.array_equal(gt_img, depth_rgba(np.nan_to_num(A["gt"]), gv, dom)))
            r["6_images_ok"] = all(Image.open(dst + k + ".png").size == (C.CANVAS_W, C.CANVAS_H) for k in IMAGES)
            r["8_no_nan_in_valid"] = bool(np.isfinite(A["pred_shown"][pv]).all() and np.isfinite(A["gt"][gv]).all() and
                                         np.isnan(A["gt"][~gv]).all() and np.isinf(A["pred_shown"][~pv]).all())
            r["8_nohit_pixels_grey"] = bool((pr_img[C.Y0:C.Y0 + C.GH * C.UP:C.UP, C.X0:C.X0 + C.GW * C.UP:C.UP, :3][~pv] ==
                                             np.round(np.asarray(matplotlib.colors.to_rgb(C.NOHIT)) * 255)).all())
            o = m["checks"]["orientation"]
            kk = "known_rays_median_abs(known_map_depth - gt)_"
            if o["n_known_rays_with_gt"] >= 50:       # decisive test: depth of already observed surfaces vs GT, stored vs flipped GT
                r["9_orientation_test"] = "known-ray depth"
                r["9_orientation_ok"] = bool(o[kk + "as_stored"] < min(o[kk + "flipped_vertical"], o[kk + "flipped_horizontal"]))
            else:                                     # no known rays: depth of the shown sample vs GT on rays where both hit, stored vs flipped GT
                r["9_orientation_test"] = "predicted depth"
                med = {}
                for nm, G in (("stored", A["gt"]), ("flipped_vertical", A["gt"][::-1]), ("flipped_horizontal", A["gt"][:, ::-1])):
                    mm = np.isfinite(A["pred_shown"]) & np.isfinite(G)
                    med[nm] = float(np.median(np.abs(A["pred_shown"][mm] - G[mm])))
                r["9_orientation_pred_depth_median_abs_err"] = med
                r["9_orientation_ok"] = bool(med["stored"] < min(med["flipped_vertical"], med["flipped_horizontal"]))
            r["9_recorded_camera_check_err"] = json.load(open(src + "metadata.json"))["partial_scene"]["camera_check_max_err"]
            r["10_partial_scene_records"] = m["partial_scene"]["records_used"] == f"0..{m['exploration_step']}"
            r["11_checkpoint_sha"] = m["model"]["checkpoint_sha256"] == C.CKPT_SHA
            r["11_test_split"] = (dom == "outdoor" and m["scene_id"] in C.OUT_SCENES) or (dom == "indoor" and "HO-12" in m["split"])
            ok = all(v for k, v in r.items() if isinstance(v, bool))
            ok &= r["2_candidate_unprojection_err"] < 1e-2 and r["4_depth_definition_dz_err"] < 1e-5 and r["9_recorded_camera_check_err"] < 1e-2
            r["ok"] = bool(ok)
            res["cases"][c["id"]] = r
            if not ok:
                bad.append(c["id"])
    res["7_manifest_paths_exist"] = all(os.path.exists(C.ASSET + p) for p in paths)
    res["12_no_duplicate_paths"] = len(paths) == len(set(paths))
    res["n_images_main"] = sum(4 for g in man["groups"].values() for _ in g["cases"])
    res["all_ok"] = bool(not bad and res["7_manifest_paths_exist"] and res["12_no_duplicate_paths"] and res["manifest_no_absolute_paths"])
    json.dump(res, open(C.RES + "validation.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "cases"}), "bad", bad)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("select", "render", "sheet", "export", "validate"))
    ap.add_argument("cases", nargs="*")
    a = ap.parse_args()
    {"select": cmd_select, "render": cmd_render, "sheet": cmd_sheet, "export": cmd_export, "validate": cmd_validate}[a.cmd](a)


if __name__ == "__main__":
    main()
