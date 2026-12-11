"""EXP9 Fig. 4 v2 -- per-case panel data + single panels for the cases of manifests/fig4_selection_<domain>_maxp90.csv
(`fig4_select.py --rule max_p90`; CPU only, seen2scene env).

Usage:  $PY -I -B fig4_v2_panels.py --domain outdoor
        $PY -I -B fig4_v2_panels.py --domain indoor     (after the indoor replay, fig4_select --rule max_p90 and fig4_v2_scene)
Inputs: the frozen planner states (fig4_select.load_state, unchanged), the svc records, and the coloured scene render + camera
        overlay geometry of fig4_v2_scene.py (work_dirs/.../fig4_v2/scene/<case>.npz, magician env, gpu115 GPU 1).
Output: work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v2/<case>.npz (every array a panel is drawn from) and
        work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v2/panels/<case>__<column>.{png,pdf}

Columns of one case:
  (i)   Scene + camera (NEW in v2): coloured render of the real scene (textured mesh) from the fixed-rule oblique viewpoint of
        fig4_v2_scene.py, camera path 0..t (thin blue line), camera at step t (blue dot), frustum of the candidate = the planner's
        executed next view t + 1 (orange; a pose glyph, its depth is not a range).
  (ii)-(vi) GT future depth, Hypothesis 1..4: UNCHANGED from v1 (fig4_panels.depth_arrays / draw_depth: one viridis_r scale per row,
        floor / ceil of all valid depths, invalid = grey, black outline = boundary of the UNKNOWN rays).
CPU guards (asserted): v1 guards (fig4_panels.guards: candidate pose / next record / GT depth bitwise) + the scene render's candidate
pose == the planner state's R / T (bitwise) + the scene render's own guards G1-G3 all true."""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig4_select as FS  # noqa: E402
import fig4_panels as FP  # noqa: E402  (v1 depth arrays / drawing / guards, read-only reuse)

plt = FP.plt
from matplotlib import patheffects as PE  # noqa: E402

REPO, rel = FS.REPO, FS.rel
W2 = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v2/"
SCENE = W2 + "scene/"
DPI = 300
PANEL_PX = (342, 192)                     # = v1 depth panel (3 x 114 by 3 x 64 at 300 dpi)
PATH, CAND = FP.PATH, FP.CAND             # Okabe-Ito blue (camera path / camera at t), Ours orange (candidate view)
HALO = "white"
LW = {"path": 0.55, "path_halo": 1.35, "frustum": 0.9, "frustum_halo": 1.9, "cur_ms": 3.6, "cur_mew": 0.7, "apex_ms": 2.4}
FRUSTUM_FILL_ALPHA = 0.32
META = {"pdf": {"CreationDate": None, "Creator": "EXP9 fig4_v2_panels.py"}, "png": {"Software": "EXP9 fig4_v2_panels.py"}}


def selected(domain):
    p = FS.MAN + f"fig4_selection_{domain}_maxp90.csv"
    rows = list(csv.DictReader(open(p)))
    sel = [r for r in rows if r["row_type"] == "state" and r["selected_as"]]
    sel.sort(key=lambda r: r["selected_as"])                            # (a) maximum, (b) 90th percentile
    assert len(sel) == 2, sel
    stats = {r["stat_name"]: r["stat_value"] for r in rows if r["row_type"] == "pool_stat"}
    return sel, stats, p


def draw_scene(ax, Z, scale=1.0):
    """Coloured scene render + camera overlay (pixel coordinates of the stored render; PyTorch3D corner convention)."""
    img = Z["scene_rgb"]
    H, W = img.shape[:2]
    ax.imshow(img, extent=(0, W, H, 0), interpolation="antialiased")
    halo = lambda w: [PE.Stroke(linewidth=w * scale, foreground=HALO), PE.Normal()]  # noqa: E731
    pu = Z["path_uv"]
    if len(pu) > 1:
        ax.plot(pu[:, 0], pu[:, 1], color=PATH, lw=LW["path"] * scale, zorder=3, solid_capstyle="round", solid_joinstyle="round",
                path_effects=halo(LW["path_halo"]))
    fu = Z["frustum_uv"]
    ax.fill(fu[1:, 0], fu[1:, 1], color=CAND, alpha=FRUSTUM_FILL_ALPHA, lw=0, zorder=4)
    segs = [(0, j) for j in range(1, 5)] + [(j, j % 4 + 1) for j in range(1, 5)]
    for i, j in segs:
        ax.plot([fu[i, 0], fu[j, 0]], [fu[i, 1], fu[j, 1]], color=CAND, lw=LW["frustum"] * scale, zorder=5, solid_capstyle="round",
                path_effects=halo(LW["frustum_halo"]))
    ax.plot(fu[0, 0], fu[0, 1], "o", ms=LW["apex_ms"] * scale, mfc=CAND, mec=HALO, mew=0.5 * scale, zorder=6)
    ax.plot(pu[-1, 0], pu[-1, 1], "o", ms=LW["cur_ms"] * scale, mfc=PATH, mec=HALO, mew=LW["cur_mew"] * scale, zorder=7)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.4)
        s.set_color("#888888")


def save_single(name, fn, size_px=PANEL_PX):
    fig = plt.figure(figsize=(size_px[0] / DPI, size_px[1] / DPI))
    ax = fig.add_axes([0, 0, 1, 1])
    fn(ax)
    for ext in ("png", "pdf"):
        fig.savefig(W2 + f"panels/{name}.{ext}", dpi=DPI, metadata=META[ext])
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["outdoor", "indoor"], default="outdoor")
    a = ap.parse_args()
    os.makedirs(W2 + "panels", exist_ok=True)
    sel, stats, sel_csv = selected(a.domain)
    for r in sel:
        d = {"domain": a.domain, "group": r["scene"], "split": r["split"], "start": int(r["start"]), "t": int(r["t"]), "case": r["case"]}
        S = FS.load_state(d)
        m = FS.metrics(S)
        assert abs(m["flip_share_on_unknown"] - float(r["flip_share_on_unknown"])) < 1e-6           # CSV stores 6 decimals
        g = FP.guards(d, S)                                              # v1 CPU guards (bitwise)
        A = FP.depth_arrays(d, S)                                        # v1 depth arrays (unchanged)
        z = np.load(SCENE + f"{d['case']}.npz")
        sm = json.loads(str(z["meta_json"]))
        gs = {"scene_cand_R_eq_state_R": bool(np.array_equal(z["cand_R"], S["R"])), "scene_cand_T_eq_state_T": bool(np.array_equal(z["cand_T"], S["T"])),
              "scene_pick_eq_state_pick": sm["pick"] == S["pick"], "scene_t_eq": sm["t"] == d["t"],
              "scene_G1": all(sm["guards"]["G1_candidate_pose"].values()), "scene_G2": sm["guards"]["G2_rerender_vs_svc_t1_zbuf"]["ok"],
              "scene_G3": sm["guards"]["G3_observed_points_on_render"]["ok"]}
        assert all(gs.values()), (d["case"], gs)
        meta = {"case": d["case"], "domain": a.domain, "scene": d["group"], "split": d["split"], "start": d["start"], "t": d["t"], "pick": S["pick"],
                "selection_csv": rel(sel_csv), "selection_rule": "max_p90", "selected_as": r["selected_as"], "rank": int(r["rank"]),
                "n_eligible": int(r["n_eligible"]), "percentile_nearest_rank": float(r["percentile_nearest_rank"]),
                "flip_share_on_unknown": m["flip_share_on_unknown"], "unknown_share": m["unknown_share"],
                "visdiff_pair_share_on_unknown": m["visdiff_pair_share_on_unknown"], "known_identical_share": m["known_identical_share"],
                "pool_median_flip": float(stats["metric_median_eligible"]), "pool_p90_flip_linear": float(stats["metric_p90_eligible"]),
                "pool_max_flip": float(stats["metric_max_eligible"]),
                "value_k": [float(x) for x in S["value_k"]], "state_npz": rel(S["npz"]), "state_keys_prefix": S["keys_prefix"],
                "svc_dir": rel(os.path.dirname(FS.svc_path(d, 0))), "svc_record_gt": f"t{d['t'] + 1}", "cpu_guards": dict(g, **gs),
                "scene_npz": rel(SCENE + f"{d['case']}.npz"), "scene_meta": sm,
                "depth_unit": A["unit"], "runtime_to_display": A["runtime_to_display"], "vmin": A["vmin"], "vmax": A["vmax"], "colormap": FP.CMAP_NAME,
                "invalid_colour": FP.INVALID, "unknown_outline": FP.UNK_LINE, "path_colour": PATH, "candidate_colour": CAND}
        Z = {"scene_rgb": z["rgb"], "path_uv": z["path_uv"], "frustum_uv": z["frustum_uv"]}
        np.savez_compressed(W2 + f"{d['case']}.npz", meta_json=json.dumps(meta, sort_keys=True), scene_rgb=z["rgb"], scene_coverage=z["coverage"],
                            path_world=z["path_world"], path_uv=z["path_uv"], cand_center_world=z["cand_center_world"], frustum_world=z["frustum_world"],
                            frustum_uv=z["frustum_uv"], view_R=z["view_R"], view_T=z["view_T"], cand_R=S["R"], cand_T=S["T"], gt_depth=A["gt_depth"],
                            gt_valid=A["gt_valid"], hyp_depth=A["hyp_depth"], hyp_valid=A["hyp_valid"], unknown=A["unknown"],
                            cls=S["cls"].reshape(FS.GH, FS.GW), t_dec=S["t_dec"], dz=S["dz"], k_M=np.float64(S["k_M"]), vmin=np.float64(A["vmin"]),
                            vmax=np.float64(A["vmax"]))
        save_single(f"{d['case']}__scene", lambda ax: draw_scene(ax, Z))
        save_single(f"{d['case']}__gt", lambda ax: FP.draw_depth(ax, A["gt_depth"], A["gt_valid"], A["unknown"], A["vmin"], A["vmax"]))
        for k in range(FS.K):
            save_single(f"{d['case']}__hyp{k + 1}", lambda ax: FP.draw_depth(ax, A["hyp_depth"][k], A["hyp_valid"][k], A["unknown"], A["vmin"], A["vmax"]))
        G = sm["guards"]
        print(f"{d['case']:32s} {r['selected_as'][:3]} rank {r['rank']}/{r['n_eligible']} flip {m['flip_share_on_unknown']:.4f} unknown {m['unknown_share']:.3f} | "
              f"depth {A['vmin']:.1f}-{A['vmax']:.1f} {A['unit']} | scene G2 mask {G['G2_rerender_vs_svc_t1_zbuf']['mask_agreement']:.4f} "
              f"G3 on {G['G3_observed_points_on_render']['on_surface']:.3f} | guards {all(g.values()) and all(gs.values())}")
    print("wrote", rel(W2))


if __name__ == "__main__":
    main()
