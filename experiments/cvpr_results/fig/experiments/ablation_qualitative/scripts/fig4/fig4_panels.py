"""EXP9 Fig. 4 -- per-case panel data + single panels for the cases selected by fig4_select.py (CPU only, seen2scene env).

Usage:  $PY -I fig4_panels.py --domain outdoor        (reads manifests/fig4_selection_outdoor.csv)
        $PY -I fig4_panels.py --domain indoor         (reads manifests/fig4_selection_indoor.csv, after the indoor replay)
Output: work_dirs/cvpr_results/exp9_ablation_qualitative/fig4/<case>.npz (every array a panel is drawn from) and
        work_dirs/cvpr_results/exp9_ablation_qualitative/fig4/panels/<case>__<column>.{png,pdf}

Columns of one case (executed candidate view c = the planner's pick at step t, GT = what the agent really saw after moving):
  (i)   partial observation + candidate: the agent's observed points = sample_points of service records t = 0..t (the same 10 %
        S10 points the planner's novelty test and the evaluator use; runtime frame, y-up), deterministic orthographic point
        rendering (fig6_render.py: z-buffer of round splats + eye-dome lighting + depth fog), camera path 0..t, candidate frustum.
        View rule: oblique, eye BEHIND the candidate camera (azimuth of -forward + 45 deg about the vertical axis), elevation 35 deg
        outdoor / 60 deg indoor; indoor points higher than min(2.0 m, 0.8 x level height) above the floor are dropped (ceiling).
        Points are thinned to the first point per voxel of the output pixel size (deterministic order: record, then point index).
  (ii)  GT future depth: the real z-depth of service record t + 1 at the 64 x 114 scoring-ray grid (pixel [2::4, 2::4], stored as
        real_depth / real_valid by fig4_scan.py; valid = mask & zbuf < 70). Same resolution as the hypotheses.
  (iii-vi) Hypothesis k = 1..4: decoded first-hit z-depth t_dec[k] * k_M * dz of sample k of the frozen planner state (inf = no hit
        within the sensor range).
  Depth colour scale per case: one colormap (viridis_r), vmin / vmax = floor / ceil of the min / max of all valid GT + hypothesis
  depths of the case (display units: outdoor Macarons++ scene units = runtime units; indoor metres = runtime / 7); invalid / no hit
  = neutral grey; thin outline = boundary of the UNKNOWN rays of the candidate view (the only rays where samples can differ).
CPU guards (asserted): npz R / T == svc t legal_R / legal_T[pick] (bitwise); svc t + 1 pose_idx == legal_idx[pick]; real_depth /
real_valid == svc t + 1 zbuf / mask resampled (bitwise)."""
import argparse
import csv
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig4_select as FS  # noqa: E402

_spec = importlib.util.spec_from_file_location("fig6_render", os.path.join(os.path.dirname(HERE), "fig6", "fig6_render.py"))
R6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R6)                                            # read-only reuse of the Fig. 6 point renderer
plt = R6.plt
import matplotlib  # noqa: E402

REPO, W9, rel = FS.REPO, FS.W9, FS.rel
CARD = REPO + "work_dirs/exp5_future_view/task0/preprocessing/scenes/{key}.json"
DPI, SS = 300, 3
OBS_RGB = "#8E9AA6"                     # observed point (neutral blue-grey; shaded by EDL / fog)
CAND = "#D55E00"                        # candidate camera (Ours colour of the paper)
PATH = "#0072B2"                        # camera path 0..t (Okabe-Ito blue; distinct from the black unknown-ray outline)
INVALID = "#D9D9D9"                     # no surface within the sensor range / no hit
UNK_LINE = "#111111"                    # UNKNOWN-ray outline (dark: visible on viridis and on the grey invalid colour)
CMAP_NAME = "viridis_r"
VIEW = {"outdoor": {"elev": 35.0, "az_offset": 45.0, "fog": 0.30}, "indoor": {"elev": 60.0, "az_offset": 45.0, "fog": 0.15}}
FRUSTUM_FRAC = 0.15                     # frustum depth = fraction of the larger crop extent (world units)
CUT_M = 2.0
PANEL_PX = {"partial": (480, 270), "depth": (342, 192)}   # output pixels (300 dpi) of the single panels; depth = 3 x 114 by 3 x 64
UNIT = {"outdoor": ("scene units", 1.0, 1.0), "indoor": ("m", 1.0 / FS.S_RT, 0.1)}   # label, runtime -> display factor, rounding step
META = {"pdf": {"CreationDate": None, "Creator": "EXP9 fig4_panels.py"}, "png": {"Software": "EXP9 fig4_panels.py"}}


def cmap():
    c = matplotlib.colormaps[CMAP_NAME].copy()
    c.set_bad(INVALID)
    return c


def cam_center(R, T):
    return -np.asarray(T, np.float64) @ np.asarray(R, np.float64).T


def frustum_world(R, T, size, aspect=456 / 256, fov=60.0):
    """= fig2 s2_stage1_map.frustum_world: camera centre + 4 image corners at depth `size` (PyTorch3D view = world @ R + T)."""
    h = size * np.tan(np.deg2rad(fov) / 2)
    w = h * aspect
    v = np.array([[0, 0, 0], [w, h, size], [-w, h, size], [-w, -h, size], [w, -h, size]], np.float64)
    return (v - np.asarray(T)[None]) @ np.asarray(R).T


def view_of(domain, R):
    """Oblique view behind the candidate camera: forward = R[:, 2] (PyTorch3D +z), horizontal part in the runtime x-z plane."""
    f = np.asarray(R, np.float64)[:, 2]
    a0 = np.degrees(np.arctan2(-f[0], -f[2]))                          # eye direction (scene -> viewer) opposite to the forward
    v = VIEW[domain]
    return {"type": "oblique", "azimuth_deg": float((a0 + v["az_offset"]) % 360.0), "elevation_deg": v["elev"]}


def voxel_thin(P, size):
    """First point (input order) per cubic voxel of edge `size` -> deterministic thinning."""
    key = np.floor(P / size).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    return P[np.sort(idx)]


def svc(d, t):
    return np.load(FS.svc_path(d, t))


def partial_observation(d, S):
    """Observed points of records 0..t, camera path, candidate frustum and the rendered image (RGB float [H, W, 3])."""
    t = d["t"]
    recs = [svc(d, i) for i in range(t + 1)]
    P = np.concatenate([np.asarray(r["sample_points"], np.float64).reshape(-1, 3) for r in recs])
    n_all = len(P)
    path = np.stack([np.asarray(r["cam_center"], np.float64) for r in recs])
    cut = None
    if d["domain"] == "indoor":
        card = json.load(open(CARD.format(key=d["group"])))
        cut = min(CUT_M, 0.8 * float(card["height_m"]))
        P = P[(P[:, 1] / FS.S_RT - float(card["floor_m"])) < cut]      # runtime y-up -> z-up metres = y / 7
    view = view_of(d["domain"], S["R"])
    u, v, dep = R6.project(P, view)
    C = cam_center(S["R"], S["T"])
    w_px, h_px = PANEL_PX["partial"]
    # frustum size from a first crop of points + path + candidate centre, then the final crop includes the frustum
    ex = np.stack(R6.project(np.concatenate([path, C[None]]), view)[:2], 1)
    cr0 = R6.crop_for(u, v, ex, w_px, h_px)
    size = FRUSTUM_FRAC * max(cr0["wpp"] * w_px, cr0["wpp"] * h_px)
    F = frustum_world(S["R"], S["T"], size)
    fu = np.stack(R6.project(F, view)[:2], 1)
    crop = R6.crop_for(u, v, np.concatenate([ex, fu]), w_px, h_px)
    Pt = voxel_thin(P, crop["wpp"])
    u, v, dep = R6.project(Pt, view)
    nn = R6.nn3d_median(Pt) if len(Pt) > 2 else crop["wpp"]
    r_px = R6.splat_radius_px(nn, crop)
    win, D = R6.zbuffer(u, v, dep, crop, r_px, SS)
    edl, fog, valid = R6.shading(D, crop["wpp"] / SS, VIEW[d["domain"]]["fog"])
    img = R6.compose(win, edl, fog, valid, np.tile(R6.rgb(OBS_RGB), (len(Pt), 1)), SS)
    pu = np.stack(R6.project(path, view)[:2], 1)
    return {"points_world_drawn": Pt.astype(np.float32), "n_points_observed": n_all, "n_points_after_cut": len(P), "n_points_drawn": len(Pt),
            "ceiling_cut_m": -1.0 if cut is None else cut, "view": view, "crop": crop, "splat_px": r_px, "image": img.astype(np.float32),
            "frustum_world": F, "frustum_uv": fu, "frustum_size": size, "path_world": path, "path_uv": pu, "cand_center": C}


def draw_partial(ax, P):
    cr = P["crop"]
    ext = (cr["u0"], cr["u0"] + cr["wpp"] * cr["w_px"], cr["v0"], cr["v0"] + cr["wpp"] * cr["h_px"])
    ax.imshow(P["image"], origin="lower", extent=ext, interpolation="nearest", resample=False)
    pu, fu = P["path_uv"], P["frustum_uv"]
    if len(pu) > 1:
        ax.plot(pu[:, 0], pu[:, 1], color=PATH, lw=0.5, zorder=3, solid_capstyle="round")
    ax.plot(pu[-1, 0], pu[-1, 1], "o", ms=2.2, mfc=PATH, mec="white", mew=0.3, zorder=4)
    ax.fill(fu[1:, 0], fu[1:, 1], color=CAND, alpha=0.12, lw=0, zorder=4)
    for j in range(1, 5):
        ax.plot([fu[0, 0], fu[j, 0]], [fu[0, 1], fu[j, 1]], color=CAND, lw=0.6, zorder=5)
    ring = np.r_[1:5, 1]
    ax.plot(fu[ring, 0], fu[ring, 1], color=CAND, lw=0.6, zorder=5)
    ax.plot(fu[0, 0], fu[0, 1], "o", ms=2.6, mfc=CAND, mec="white", mew=0.3, zorder=6)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.4)
        s.set_color("#888888")


def draw_depth(ax, dep, valid, unk, vmin, vmax, outline=True):
    im = ax.imshow(np.ma.masked_where(~valid, dep), cmap=cmap(), vmin=vmin, vmax=vmax, interpolation="nearest", aspect="auto")
    if outline and unk.any() and not unk.all():
        ax.contour(unk.astype(float), levels=[0.5], colors=UNK_LINE, linewidths=0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.4)
        s.set_color("#888888")
    return im


def depth_arrays(d, S):
    lab, fac, step = UNIT[d["domain"]]
    gt = S["real_depth"].astype(np.float64).reshape(FS.GH, FS.GW) * fac
    gv = S["real_valid"].astype(bool).reshape(FS.GH, FS.GW)
    hy = S["dep"].reshape(FS.K, FS.GH, FS.GW) * fac
    hv = np.isfinite(hy)
    unk = (S["cls"] == FS.CLS_UNKNOWN).reshape(FS.GH, FS.GW)
    vals = np.concatenate([gt[gv], hy[hv]])
    vmin, vmax = float(np.floor(vals.min() / step) * step), float(np.ceil(vals.max() / step) * step)
    return {"gt_depth": np.where(gv, gt, np.nan), "gt_valid": gv, "hyp_depth": np.where(hv, hy, np.nan), "hyp_valid": hv, "unknown": unk,
            "vmin": vmin, "vmax": vmax, "unit": lab, "runtime_to_display": fac}


def guards(d, S):
    t, p = d["t"], S["pick"]
    a, b = svc(d, t), svc(d, t + 1)
    zb, mk = np.asarray(b["zbuf"], np.float32), np.asarray(b["mask"], bool)
    g = {"R_eq_svc_t_legal_R_pick": bool(np.array_equal(S["R"], a["legal_R"][p])), "T_eq_svc_t_legal_T_pick": bool(np.array_equal(S["T"], a["legal_T"][p])),
         "svc_t1_pose_idx_eq_legal_idx_pick": bool(np.array_equal(b["pose_idx"], a["legal_idx"][p])),
         "real_depth_eq_svc_t1_zbuf_2_4": bool(np.array_equal(S["real_depth"], zb[2::4, 2::4][:, :FS.GW].reshape(-1))),
         "real_valid_eq_svc_t1_mask_lt70": bool(np.array_equal(S["real_valid"], (mk & (zb < FS.RANGE))[2::4, 2::4][:, :FS.GW].reshape(-1))),
         "svc_t1_R_eq_candidate_R": bool(np.array_equal(b["R"], S["R"]))}
    assert all(g.values()), (d["case"], g)
    return g


def selected(domain):
    rows = list(csv.DictReader(open(FS.MAN + f"fig4_selection_{domain}.csv")))
    sel = [r for r in rows if r["row_type"] == "state" and r["selected_as"]]
    sel.sort(key=lambda r: r["selected_as"])                            # (a) then (b)
    assert len(sel) == 2, sel
    stats = {r["stat_name"]: r["stat_value"] for r in rows if r["row_type"] == "pool_stat"}
    return sel, stats


def save_single(name, fn, size_px):
    fig = plt.figure(figsize=(size_px[0] / DPI, size_px[1] / DPI))
    ax = fig.add_axes([0, 0, 1, 1])
    fn(ax)
    for ext in ("png", "pdf"):
        fig.savefig(W9 + f"panels/{name}.{ext}", dpi=DPI, metadata=META[ext])
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["outdoor", "indoor"], default="outdoor")
    a = ap.parse_args()
    os.makedirs(W9 + "panels", exist_ok=True)
    sel, stats = selected(a.domain)
    for r in sel:
        d = {"domain": a.domain, "group": r["scene"], "split": r["split"], "start": int(r["start"]), "t": int(r["t"]), "case": r["case"]}
        S = FS.load_state(d)
        m = FS.metrics(S)
        assert abs(m["flip_share_on_unknown"] - float(r["flip_share_on_unknown"])) < 1e-6
        g = guards(d, S)
        P = partial_observation(d, S)
        A = depth_arrays(d, S)
        meta = {"case": d["case"], "domain": a.domain, "scene": d["group"], "split": d["split"], "start": d["start"], "t": d["t"], "pick": S["pick"],
                "selected_as": r["selected_as"], "rank": int(r["rank"]), "n_eligible": int(r["n_eligible"]), "percentile_nearest_rank": float(r["percentile_nearest_rank"]),
                "flip_share_on_unknown": m["flip_share_on_unknown"], "unknown_share": m["unknown_share"], "visdiff_pair_share_on_unknown": m["visdiff_pair_share_on_unknown"],
                "known_identical_share": m["known_identical_share"], "pool_median_flip": float(stats["metric_median_eligible"]),
                "value_k": [float(x) for x in S["value_k"]], "state_npz": rel(S["npz"]), "state_keys_prefix": S["keys_prefix"],
                "svc_dir": rel(os.path.dirname(FS.svc_path(d, 0))), "svc_records_partial": f"t0..t{d['t']}", "svc_record_gt": f"t{d['t'] + 1}",
                "cpu_guards": g, "view": P["view"], "crop": {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in P["crop"].items()},
                "splat_px": P["splat_px"], "frustum_size_world": P["frustum_size"], "ceiling_cut_m": P["ceiling_cut_m"],
                "n_points_observed": P["n_points_observed"], "n_points_after_cut": P["n_points_after_cut"], "n_points_drawn": P["n_points_drawn"],
                "depth_unit": A["unit"], "runtime_to_display": A["runtime_to_display"], "vmin": A["vmin"], "vmax": A["vmax"], "colormap": CMAP_NAME,
                "invalid_colour": INVALID, "unknown_outline": UNK_LINE}
        np.savez_compressed(W9 + f"{d['case']}.npz", meta_json=json.dumps(meta, sort_keys=True), partial_image=P["image"], partial_points_world=P["points_world_drawn"],
                            partial_path_world=P["path_world"], partial_path_uv=P["path_uv"], partial_frustum_world=P["frustum_world"], partial_frustum_uv=P["frustum_uv"],
                            partial_cand_center=P["cand_center"], cand_R=S["R"], cand_T=S["T"], gt_depth=A["gt_depth"], gt_valid=A["gt_valid"],
                            hyp_depth=A["hyp_depth"], hyp_valid=A["hyp_valid"], unknown=A["unknown"], cls=S["cls"].reshape(FS.GH, FS.GW),
                            t_dec=S["t_dec"], dz=S["dz"], k_M=np.float64(S["k_M"]), vmin=np.float64(A["vmin"]), vmax=np.float64(A["vmax"]))
        save_single(f"{d['case']}__partial", lambda ax: draw_partial(ax, P), PANEL_PX["partial"])
        save_single(f"{d['case']}__gt", lambda ax: draw_depth(ax, A["gt_depth"], A["gt_valid"], A["unknown"], A["vmin"], A["vmax"]), PANEL_PX["depth"])
        for k in range(FS.K):
            save_single(f"{d['case']}__hyp{k + 1}", lambda ax: draw_depth(ax, A["hyp_depth"][k], A["hyp_valid"][k], A["unknown"], A["vmin"], A["vmax"]), PANEL_PX["depth"])
        print(f"{d['case']:32s} {r['selected_as'][:3]} rank {r['rank']}/{r['n_eligible']} flip {m['flip_share_on_unknown']:.4f} | points {P['n_points_observed']} -> "
              f"drawn {P['n_points_drawn']} splat {P['splat_px']:.2f}px az {P['view']['azimuth_deg']:.1f} | depth {A['vmin']:.1f}-{A['vmax']:.1f} {A['unit']} | guards {all(g.values())}")
    print("wrote", rel(W9))


if __name__ == "__main__":
    main()
