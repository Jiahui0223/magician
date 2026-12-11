"""EXP9 Fig. 4 v2 (multi-hypothesis future observations) -- DRAFT v2 layout (CPU only, seen2scene env, matplotlib).

Usage:  $PY -I -B fig4_v2_layout.py                          (outdoor rows: the 2 cases of manifests/fig4_selection_outdoor_maxp90.csv)
        $PY -I -B fig4_v2_layout.py --domains outdoor indoor   (adds the 2 indoor rows once the indoor chain has run)
Inputs: work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v2/<case>.npz (fig4_v2_panels.py; every pixel comes from them).
Output: raw/fig4_v2_draft/fig4_future_observations.{pdf,png} + raw/fig4_v2_draft/source_manifest.csv

Changes vs v1 (user, 2026-11-11 21:35): selection = maximum / 90th-percentile flip share (fig4_select --rule max_p90); the left
column is a coloured render of the real scene with the camera pose (path 0..t, camera at t, candidate frustum) instead of the grey
observed points; row titles = scene + step only (pool statistics go to the caption). GT / Hypothesis columns are unchanged.
figure* (7.0 in wide); columns = Scene + camera | GT future depth | Hypothesis 1 | Hypothesis 2 | Hypothesis 3 | Hypothesis 4;
one depth colour bar per row (outdoor: Macarons++ scene units; indoor: metres)."""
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
import fig4_v2_panels as FV  # noqa: E402

plt = FP.plt
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Polygon  # noqa: E402
from matplotlib.legend_handler import HandlerPatch  # noqa: E402

REPO, rel = FS.REPO, FS.rel
W2 = FV.W2
OUT = FS.EXP9 + "raw/fig4_v2_draft/"
FIG_W = 7.0
L_IN, R_IN = 0.02, 0.50                   # left margin, right band for the colour bars (in)
GAP, GAP_P = 0.035, 0.07                  # gap between depth panels, extra gap after the scene column
TOP_IN, HEAD_IN, ROW_GAP, LEG_IN = 0.17, 0.15, 0.06, 0.36
CB_W = 0.065
FS_COL, FS_ROW, FS_TICK, FS_LEG = 7.0, 7.0, 5.6, 6.0
COLS = ["Scene + camera", "GT future depth", "Hypothesis 1", "Hypothesis 2", "Hypothesis 3", "Hypothesis 4"]
UNIT_LABEL = {"scene units": "depth\n(scene units)", "m": "depth\n(m)"}
META = {"pdf": {"CreationDate": None, "Creator": "EXP9 fig4_v2_layout.py"}, "png": {"Software": "EXP9 fig4_v2_layout.py"}}


def scene_name(m):
    if m["domain"] == "outdoor":
        return FS.OUT_NAME.get(m["scene"], m["scene"])
    scan, lv = m["scene"].rsplit("_L", 1)
    return f"MP3D {scan} L{lv}"


def row_header(i, m):
    return f"({chr(97 + i)}) {scene_name(m)}, step {m['t']}"


def load_cases(domains):
    cases = []
    for dom in domains:
        sel, _, _ = FV.selected(dom)
        for r in sel:
            z = np.load(W2 + f"{r['case']}.npz")
            d = {k: z[k] for k in z.files}
            d["meta"] = json.loads(str(d["meta_json"]))
            cases.append(d)
    return cases


class FrustumHandler(HandlerPatch):
    """legend glyph: a small orange frustum (apex left, image plane right) with a white halo, as drawn in the scene panel."""

    def create_artists(self, legend, orig, xd, yd, w, h, fontsize, trans):
        x0, x1, ym = xd + 0.05 * w, xd + 0.95 * w, yd + 0.5 * h
        far = [(x1 - 0.18 * w, yd + 0.05 * h), (x1, yd + 0.25 * h), (x1, yd + 1.05 * h), (x1 - 0.18 * w, yd + 0.85 * h)]
        fill = Polygon(far, closed=True, fc=FV.CAND, alpha=FV.FRUSTUM_FILL_ALPHA, ec="none", transform=trans)
        out = [fill]
        for p in far:
            out.append(Line2D([x0, p[0]], [ym, p[1]], color=FV.CAND, lw=0.7, transform=trans))
        ring = far + [far[0]]
        out.append(Line2D([p[0] for p in ring], [p[1] for p in ring], color=FV.CAND, lw=0.7, transform=trans))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="+", default=["outdoor"], choices=["outdoor", "indoor"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cases = load_cases(a.domains)
    n = len(cases)
    pw = (FIG_W - L_IN - R_IN - 4 * GAP - GAP_P) / 6
    ph = pw * FS.GH / FS.GW                                              # every panel has the 114:64 aspect of the ray grid
    fig_h = TOP_IN + n * (HEAD_IN + ph) + (n - 1) * ROW_GAP + LEG_IN
    fig = plt.figure(figsize=(FIG_W, fig_h))
    fx = lambda x: x / FIG_W  # noqa: E731
    fy = lambda y: y / fig_h  # noqa: E731
    xs = [L_IN] + [L_IN + pw + GAP_P + j * (pw + GAP) for j in range(5)]
    for j, c in enumerate(COLS):
        fig.text(fx(xs[j] + 0.5 * pw), fy(fig_h - TOP_IN + 0.02), c, ha="center", va="bottom", fontsize=FS_COL)
    man = []
    for i, d in enumerate(cases):
        m = d["meta"]
        sm = m["scene_meta"]
        y_top = fig_h - TOP_IN - i * (HEAD_IN + ph + ROW_GAP)
        y0 = y_top - HEAD_IN - ph
        fig.text(fx(L_IN), fy(y_top - 0.5 * HEAD_IN), row_header(i, m), ha="left", va="center", fontsize=FS_ROW)
        ax = fig.add_axes([fx(xs[0]), fy(y0), fx(pw), fy(ph)])
        FV.draw_scene(ax, d)
        ax = fig.add_axes([fx(xs[1]), fy(y0), fx(pw), fy(ph)])
        im = FP.draw_depth(ax, d["gt_depth"], d["gt_valid"], d["unknown"], m["vmin"], m["vmax"])
        for k in range(FS.K):
            ax = fig.add_axes([fx(xs[2 + k]), fy(y0), fx(pw), fy(ph)])
            FP.draw_depth(ax, d["hyp_depth"][k], d["hyp_valid"][k], d["unknown"], m["vmin"], m["vmax"])
        cax = fig.add_axes([fx(xs[5] + pw + 0.05), fy(y0), fx(CB_W), fy(ph)])
        cb = fig.colorbar(im, cax=cax)
        cb.outline.set_linewidth(0.4)
        step = FP.UNIT[m["domain"]][2]
        ticks = np.round(np.linspace(m["vmin"], m["vmax"], 4) / step) * step
        cb.set_ticks(ticks)
        cb.ax.set_yticklabels([f"{x:.0f}" if step >= 1 else f"{x:.1f}" for x in ticks])
        cb.ax.tick_params(labelsize=FS_TICK, length=1.5, width=0.4, pad=1)
        cb.set_label(UNIT_LABEL[m["depth_unit"]], fontsize=FS_TICK, labelpad=1.5, linespacing=0.95)
        src = m["state_npz"] + (f" [keys {m['state_keys_prefix']}*]" if m["state_keys_prefix"] else "")
        common = {"row": chr(97 + i), "case": m["case"], "domain": m["domain"], "scene": m["scene"], "split": m["split"], "start": m["start"], "step_t": m["t"],
                  "selection_csv": m["selection_csv"], "selected_as": m["selected_as"], "rank": m["rank"], "n_eligible": m["n_eligible"],
                  "percentile_nearest_rank": f"{m['percentile_nearest_rank']:.1f}", "flip_share_on_unknown": f"{m['flip_share_on_unknown']:.6f}",
                  "unknown_share": f"{m['unknown_share']:.6f}", "panel_npz": rel(W2 + f"{m['case']}.npz"), "depth_unit": m["depth_unit"],
                  "vmin": m["vmin"], "vmax": m["vmax"], "cpu_guards": json.dumps(m["cpu_guards"], sort_keys=True),
                  "model": "V3-T0@40K + D1 (RAYSCOUT), ckpt sha256 7ed0ddd7...45ab6"}
        g = sm["guards"]
        man.append(dict(common, column=COLS[0], panel_arrays="scene_rgb, path_uv, frustum_uv (+ path_world, frustum_world, view_R, view_T, cand_R, cand_T)",
                        upstream=(f"{m['scene_npz']} (fig4_v2_scene.py, magician env, {sm['host']} CUDA_VISIBLE_DEVICES={sm['cuda_visible_devices']}): textured mesh "
                                  f"{sm['scene_info']['mesh']}; camera path / candidate pose = {m['svc_dir']} records {sm['svc_records']}"),
                        notes=(f"view {json.dumps({k: sm['view'][k] for k in ('azimuth_deg', 'elevation_deg', 'fov_deg', 'framing')}, sort_keys=True)}; "
                               f"frustum depth {sm['frustum_size_world']:.1f} (glyph); G2 re-render vs svc t+1 zbuf mask {g['G2_rerender_vs_svc_t1_zbuf']['mask_agreement']:.4f} "
                               f"median |dz| {g['G2_rerender_vs_svc_t1_zbuf']['median_abs_dz']:.4g}; G3 observed points on render "
                               f"{g['G3_observed_points_on_render']['on_surface']:.3f} / occluded {g['G3_observed_points_on_render']['occluded']:.3f} / "
                               f"in front {g['G3_observed_points_on_render']['in_front']:.3f} / background {g['G3_observed_points_on_render']['on_background']:.3f}")))
        man.append(dict(common, column=COLS[1], panel_arrays="gt_depth, gt_valid, unknown",
                        upstream=f"{src} real_depth / real_valid (== {m['svc_dir']} record {m['svc_record_gt']} zbuf/mask at pixels [2::4, 2::4], bitwise)",
                        notes="real next observation after executing the candidate; valid = mask & zbuf < 70 runtime units (unchanged from v1)"))
        for k in range(FS.K):
            man.append(dict(common, column=COLS[2 + k], panel_arrays=f"hyp_depth[{k}], hyp_valid[{k}], unknown",
                            upstream=f"{src} t_dec[{k}] * k_M * dz (fig4_scan.py; guards: 4x grid hash, h_value_k bitwise = planner log, next record = pick)",
                            notes=f"sample {k + 1} of K = 4 (frozen noise key); one-step value_cov {m['value_k'][k]:.1f} (unchanged from v1)"))
    hs = [Line2D([], [], marker="o", ls="none", ms=FV.LW["cur_ms"], mfc=FV.PATH, mec="white", mew=FV.LW["cur_mew"]),
          Line2D([], [], color=FV.PATH, lw=FV.LW["path"] + 0.2), Patch(fc=FV.CAND),
          Patch(fc=FP.INVALID, ec="#888888", lw=0.4), Line2D([], [], color=FP.UNK_LINE, lw=0.8)]
    labs = ["camera at step t", "camera path up to step t", "candidate (executed next) view", "no surface within the sensor range / no predicted hit",
            "boundary of the unknown rays (hypotheses can differ only inside)"]
    fig.legend(hs, labs, loc="lower center", ncol=3, frameon=False, fontsize=FS_LEG, bbox_to_anchor=(0.5, 0.0), handlelength=1.6, handleheight=0.9,
               columnspacing=1.0, handletextpad=0.4, borderaxespad=0.1, handler_map={hs[2]: FrustumHandler()})
    tag = "fig4_future_observations"
    for ext in ("pdf", "png"):
        fig.savefig(OUT + f"{tag}.{ext}", dpi=300, metadata=META[ext])
    plt.close(fig)
    with open(OUT + "source_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0].keys()))
        w.writeheader()
        w.writerows(man)
    print(f"wrote {rel(OUT)}{tag}.{{pdf,png}} ({FIG_W} x {fig_h:.2f} in, {n} rows) + source_manifest.csv ({len(man)} panels)")


if __name__ == "__main__":
    main()
