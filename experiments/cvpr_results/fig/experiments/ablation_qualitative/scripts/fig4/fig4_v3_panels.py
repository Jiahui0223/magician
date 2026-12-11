"""EXP9 Fig. 4 v3 -- per-case panel data + single panels for the cases of manifests/fig4_selection_<domain>_maxp90_inbox.csv
(`fig4_select.py --rule max_p90_inbox`; CPU only, seen2scene env).

Usage:  $PY -I -B fig4_v3_panels.py --domain outdoor
        $PY -I -B fig4_v3_panels.py --domain indoor     (after the indoor replay, fig4_select --rule max_p90_inbox, fig4_v3_camview)
Inputs: the frozen planner states (fig4_select.load_state), the camera-view renders of fig4_v3_camview.py (fig4_v3/camview/) and
        the supplementary v2 scene overviews of the same cases (fig4_v3/supp_overview/).
Output: work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v3/<case>.npz (every array a panel is drawn from),
        work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v3/panels/<case>__{rgb,gt,hyp1..4}.{png,pdf},
        raw/fig4_v3_draft/supp_scene_overview/<case>.{png,pdf} (supplementary: v2 overview with camera path / candidate frustum)

Columns of one case:
  (i)   Camera view (RGB) (NEW in v3): the real colour image of the candidate view (sensor camera, 256 x 456); drawn on the same
        axes extent as the 64 x 114 depth cells, so RGB block (4r..4r+3, 4c..4c+3) lies exactly under depth cell (r, c); the
        UNKNOWN-ray outline of the depth panels is drawn on it too.
  (ii)-(vi) GT future depth, Hypothesis 1..4: UNCHANGED (fig4_panels.depth_arrays / draw_depth).
CPU guards (asserted): v1 guards (fig4_panels.guards) + camview candidate R / T == state R / T (bitwise) + camview guards A1-A4 true +
the camview depth at the GT cells == state real_depth (bitwise on valid cells, A3 frac_bitwise_equal == 1)."""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig4_select as FS  # noqa: E402
import fig4_panels as FP  # noqa: E402
import fig4_v2_panels as FV  # noqa: E402  (supplementary overview drawing)

plt = FP.plt
REPO, rel = FS.REPO, FS.rel
W3 = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v3/"
SUPP_OUT = FS.EXP9 + "raw/fig4_v3_draft/supp_scene_overview/"
SUFFIX = "_maxp90_inbox"
DPI = 300
PANEL_PX = (342, 192)
OUTLINE_ON_RGB = True
META = {"pdf": {"CreationDate": None, "Creator": "EXP9 fig4_v3_panels.py"}, "png": {"Software": "EXP9 fig4_v3_panels.py"}}


def selected(domain):
    p = FS.MAN + f"fig4_selection_{domain}{SUFFIX}.csv"
    rows = list(csv.DictReader(open(p)))
    sel = [r for r in rows if r["row_type"] == "state" and r["selected_as"]]
    sel.sort(key=lambda r: r["selected_as"])                            # (a) maximum, (b) 90th percentile
    assert len(sel) == 2, sel
    stats = {r["stat_name"]: r["stat_value"] for r in rows if r["row_type"] == "pool_stat"}
    return sel, stats, p


def draw_rgb(ax, rgb, unk, outline=OUTLINE_ON_RGB):
    """RGB (256 x 456) on the depth panels' cell coordinates: extent (-0.5, GW - 0.5, GH - 0.5, -0.5) -> 4 x 4 pixels per cell."""
    ax.imshow(rgb, extent=(-0.5, FS.GW - 0.5, FS.GH - 0.5, -0.5), interpolation="antialiased", aspect="auto")
    if outline and unk.any() and not unk.all():
        ax.contour(unk.astype(float), levels=[0.5], colors=FP.UNK_LINE, linewidths=0.5)
    ax.set_xlim(-0.5, FS.GW - 0.5)
    ax.set_ylim(FS.GH - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.4)
        s.set_color("#888888")


def save_single(path_noext, fn, size_px=PANEL_PX):
    fig = plt.figure(figsize=(size_px[0] / DPI, size_px[1] / DPI))
    ax = fig.add_axes([0, 0, 1, 1])
    fn(ax)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_noext}.{ext}", dpi=DPI, metadata=META[ext])
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["outdoor", "indoor"], default="outdoor")
    a = ap.parse_args()
    os.makedirs(W3 + "panels", exist_ok=True)
    os.makedirs(SUPP_OUT, exist_ok=True)
    sel, stats, sel_csv = selected(a.domain)
    for r in sel:
        d = {"domain": a.domain, "group": r["scene"], "split": r["split"], "start": int(r["start"]), "t": int(r["t"]), "case": r["case"]}
        S = FS.load_state(d)
        m = FS.metrics(S)
        assert abs(m["flip_share_on_unknown"] - float(r["flip_share_on_unknown"])) < 1e-6           # CSV stores 6 decimals
        g = FP.guards(d, S)
        A = FP.depth_arrays(d, S)
        z = np.load(W3 + f"camview/{d['case']}.npz")
        cm = json.loads(str(z["meta_json"]))
        G = cm["guards"]
        gc = {"camview_cand_R_eq_state_R": bool(np.array_equal(z["cand_R"], S["R"])), "camview_cand_T_eq_state_T": bool(np.array_equal(z["cand_T"], S["T"])),
              "camview_pick_eq_state_pick": cm["pick"] == S["pick"], "camview_A1": all(G["A1_candidate_pose"].values()),
              "camview_A2": G["A2_full_image_vs_svc_t1_zbuf"]["ok"], "camview_A3": G["A3_gt_cells_vs_state_real_depth"]["ok"],
              "camview_A3_bitwise": G["A3_gt_cells_vs_state_real_depth"]["frac_bitwise_equal"] == 1.0, "camview_A4": G["A4_gt_hit_points_cpu_vs_raster"]["ok"]}
        assert all(gc.values()), (d["case"], gc)
        sv = np.load(W3 + f"supp_overview/{d['case']}.npz")
        sm = json.loads(str(sv["meta_json"]))
        meta = {"case": d["case"], "domain": a.domain, "scene": d["group"], "split": d["split"], "start": d["start"], "t": d["t"], "pick": S["pick"],
                "selection_csv": rel(sel_csv), "selection_rule": "max_p90_inbox", "selected_as": r["selected_as"], "rank": int(r["rank"]),
                "n_eligible": int(r["n_eligible"]), "percentile_nearest_rank": float(r["percentile_nearest_rank"]),
                "flip_share_on_unknown": m["flip_share_on_unknown"], "unknown_share": m["unknown_share"],
                "gt_hits_unknown_in_roi_share": float(r["gt_hits_unknown_in_roi_share"]), "known_identical_share": m["known_identical_share"],
                "pool_median_flip": float(stats["metric_median_eligible"]), "pool_max_flip": float(stats["metric_max_eligible"]),
                "value_k": [float(x) for x in S["value_k"]], "state_npz": rel(S["npz"]), "state_keys_prefix": S["keys_prefix"],
                "svc_dir": rel(os.path.dirname(FS.svc_path(d, 0))), "svc_record_gt": f"t{d['t'] + 1}", "cpu_guards": dict(g, **gc),
                "camview_npz": rel(W3 + f"camview/{d['case']}.npz"), "camview_meta": cm, "supp_overview_npz": rel(W3 + f"supp_overview/{d['case']}.npz"),
                "depth_unit": A["unit"], "runtime_to_display": A["runtime_to_display"], "vmin": A["vmin"], "vmax": A["vmax"], "colormap": FP.CMAP_NAME,
                "invalid_colour": FP.INVALID, "unknown_outline": FP.UNK_LINE, "outline_on_rgb": OUTLINE_ON_RGB}
        np.savez_compressed(W3 + f"{d['case']}.npz", meta_json=json.dumps(meta, sort_keys=True), cam_rgb=z["rgb"], cam_rgb_at_rays=z["rgb_at_rays"],
                            cam_zbuf=z["zbuf"], cam_hit=z["hit"], cand_R=S["R"], cand_T=S["T"], gt_depth=A["gt_depth"], gt_valid=A["gt_valid"],
                            hyp_depth=A["hyp_depth"], hyp_valid=A["hyp_valid"], unknown=A["unknown"], cls=S["cls"].reshape(FS.GH, FS.GW), t_dec=S["t_dec"],
                            dz=S["dz"], k_M=np.float64(S["k_M"]), vmin=np.float64(A["vmin"]), vmax=np.float64(A["vmax"]))
        save_single(W3 + f"panels/{d['case']}__rgb", lambda ax: draw_rgb(ax, z["rgb"], A["unknown"]))
        save_single(W3 + f"panels/{d['case']}__gt", lambda ax: FP.draw_depth(ax, A["gt_depth"], A["gt_valid"], A["unknown"], A["vmin"], A["vmax"]))
        for k in range(FS.K):
            save_single(W3 + f"panels/{d['case']}__hyp{k + 1}", lambda ax: FP.draw_depth(ax, A["hyp_depth"][k], A["hyp_valid"][k], A["unknown"], A["vmin"], A["vmax"]))
        Z = {"scene_rgb": sv["rgb"], "path_uv": sv["path_uv"], "frustum_uv": sv["frustum_uv"]}
        save_single(SUPP_OUT + d["case"], lambda ax: FV.draw_scene(ax, Z))
        print(f"{d['case']:32s} {r['selected_as'][:3]} rank {r['rank']}/{r['n_eligible']} flip {m['flip_share_on_unknown']:.4f} unknown {m['unknown_share']:.3f} "
              f"GT-in-ROI {float(r['gt_hits_unknown_in_roi_share']):.3f} | depth {A['vmin']:.1f}-{A['vmax']:.1f} {A['unit']} | camview A2 max|dz| "
              f"{G['A2_full_image_vs_svc_t1_zbuf']['max_abs_dz']:.3g} bitwise {G['A2_full_image_vs_svc_t1_zbuf']['frac_bitwise_equal']:.4f} | "
              f"guards {all(g.values()) and all(gc.values())} | overview G3 {sm['guards']['G3_observed_points_on_render']['ok']}")
    print("wrote", rel(W3), "+", rel(SUPP_OUT))


if __name__ == "__main__":
    main()
