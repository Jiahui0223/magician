"""EXP9 Fig. 4 (multi-hypothesis future observations) -- DRAFT layout (CPU only, seen2scene env, matplotlib).

Usage:  $PY -I fig4_layout.py                       (outdoor rows only: the 2 cases of manifests/fig4_selection_outdoor.csv)
        $PY -I fig4_layout.py --domains outdoor indoor   (adds the 2 indoor rows once fig4_select / fig4_panels ran for indoor)
Inputs: work_dirs/cvpr_results/exp9_ablation_qualitative/fig4/<case>.npz (fig4_panels.py; every pixel of the figure comes from them).
Output: raw/fig4_draft/fig4_future_observations.{pdf,png} + raw/fig4_draft/source_manifest.csv

figure* (7.0 in wide); rows = cases ((a) typical / (b) higher diversity per domain), columns =
  Partial observation + candidate | GT future depth | Hypothesis 1 | Hypothesis 2 | Hypothesis 3 | Hypothesis 4
one depth colour bar per row (outdoor: Macarons++ scene units; indoor: metres), row header = "scene / step" + pool percentile."""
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

plt = FP.plt
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO, W9, rel = FS.REPO, FS.W9, FS.rel
OUT = FS.EXP9 + "raw/fig4_draft/"
FIG_W = 7.0
L_IN, R_IN = 0.02, 0.50                   # left margin, right band for the colour bars (in)
GAP, GAP_P = 0.035, 0.07                  # gap between depth panels, extra gap after the partial-observation column
TOP_IN, HEAD_IN, ROW_GAP, LEG_IN = 0.26, 0.15, 0.07, 0.34
CB_W = 0.065
FS_COL, FS_ROW, FS_TICK, FS_LEG = 7.0, 6.6, 5.6, 6.0
COLS = ["Partial observation\n+ candidate", "GT future depth", "Hypothesis 1", "Hypothesis 2", "Hypothesis 3", "Hypothesis 4"]
DOMAIN_TAG = {"outdoor": "outdoor", "indoor": "indoor"}
SPLIT = {"train": "train", "dev": "dev", "test": "test", "HO": "held-out house"}
UNIT_LABEL = {"scene units": "depth\n(scene units)", "m": "depth\n(m)"}
META = {"pdf": {"CreationDate": None, "Creator": "EXP9 fig4_layout.py"}, "png": {"Software": "EXP9 fig4_layout.py"}}


def scene_name(m):
    if m["domain"] == "outdoor":
        return FS.OUT_NAME.get(m["scene"], m["scene"])
    scan, lv = m["scene"].rsplit("_L", 1)
    return f"MP3D {scan} L{lv}"


def row_header(i, m):
    kind = "typical" if m["selected_as"].startswith("(a)") else "higher diversity"
    pct = m["percentile_nearest_rank"]
    return (f"({chr(97 + i)}) {scene_name(m)} / step {m['t']}   ({kind}: pool percentile {pct:.0f}, rank {m['rank']} of {m['n_eligible']}; "
            f"hit / no-hit differs between the hypotheses on {100 * m['flip_share_on_unknown']:.1f}% of the unknown rays)")


def load_cases(domains):
    cases = []
    for dom in domains:
        sel, _ = FP.selected(dom)
        for r in sel:
            z = np.load(W9 + f"{r['case']}.npz")
            d = {k: z[k] for k in z.files}
            d["meta"] = json.loads(str(d["meta_json"]))
            cases.append(d)
    return cases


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
        fig.text(fx(xs[j] + 0.5 * pw), fy(fig_h - TOP_IN + 0.025), c, ha="center", va="bottom", fontsize=FS_COL, linespacing=1.0)
    man = []
    for i, d in enumerate(cases):
        m = d["meta"]
        y_top = fig_h - TOP_IN - i * (HEAD_IN + ph + ROW_GAP)
        y0 = y_top - HEAD_IN - ph
        fig.text(fx(L_IN), fy(y_top - 0.5 * HEAD_IN), row_header(i, m), ha="left", va="center", fontsize=FS_ROW)
        ax = fig.add_axes([fx(xs[0]), fy(y0), fx(pw), fy(ph)])
        P = {"image": d["partial_image"], "crop": m["crop"], "path_uv": d["partial_path_uv"], "frustum_uv": d["partial_frustum_uv"]}
        FP.draw_partial(ax, P)
        ax = fig.add_axes([fx(xs[1]), fy(y0), fx(pw), fy(ph)])
        im = FP.draw_depth(ax, d["gt_depth"], d["gt_valid"], d["unknown"], m["vmin"], m["vmax"])
        for k in range(FS.K):
            ax = fig.add_axes([fx(xs[2 + k]), fy(y0), fx(pw), fy(ph)])
            FP.draw_depth(ax, d["hyp_depth"][k], d["hyp_valid"][k], d["unknown"], m["vmin"], m["vmax"])
        cax = fig.add_axes([fx(xs[5] + pw + 0.05), fy(y0), fx(CB_W), fy(ph)])
        cb = fig.colorbar(im, cax=cax)
        cb.outline.set_linewidth(0.4)
        lo, hi = m["vmin"], m["vmax"]
        step = FP.UNIT[m["domain"]][2]
        ticks = np.round(np.linspace(lo, hi, 4) / step) * step
        cb.set_ticks(ticks)
        cb.ax.set_yticklabels([f"{x:.0f}" if step >= 1 else f"{x:.1f}" for x in ticks])
        cb.ax.tick_params(labelsize=FS_TICK, length=1.5, width=0.4, pad=1)
        cb.set_label(UNIT_LABEL[m["depth_unit"]], fontsize=FS_TICK, labelpad=1.5, linespacing=0.95)
        src = m["state_npz"] + (f" [keys {m['state_keys_prefix']}*]" if m["state_keys_prefix"] else "")
        common = {"row": chr(97 + i), "case": m["case"], "domain": m["domain"], "scene": m["scene"], "split": m["split"], "start": m["start"], "step_t": m["t"],
                  "selected_as": m["selected_as"], "rank": m["rank"], "n_eligible": m["n_eligible"], "percentile_nearest_rank": f"{m['percentile_nearest_rank']:.1f}",
                  "flip_share_on_unknown": f"{m['flip_share_on_unknown']:.6f}", "unknown_share": f"{m['unknown_share']:.6f}",
                  "panel_npz": rel(W9 + f"{m['case']}.npz"), "depth_unit": m["depth_unit"], "vmin": m["vmin"], "vmax": m["vmax"],
                  "cpu_guards": json.dumps(m["cpu_guards"], sort_keys=True), "model": "V3-T0@40K + D1 (RAYSCOUT), ckpt sha256 7ed0ddd7...45ab6"}
        man.append(dict(common, column=COLS[0].replace("\n", " "), panel_arrays="partial_image, partial_points_world, partial_path_uv, partial_frustum_uv, cand_R, cand_T",
                        upstream=f"{m['svc_dir']} records {m['svc_records_partial']} (sample_points, cam_center); candidate pose = {src} R/T (== svc t legal_R/T[pick {m['pick']}])",
                        notes=f"view {json.dumps(m['view'], sort_keys=True)}; points {m['n_points_observed']} observed -> {m['n_points_drawn']} drawn (voxel thinning)"))
        man.append(dict(common, column=COLS[1], panel_arrays="gt_depth, gt_valid, unknown",
                        upstream=f"{src} real_depth / real_valid (== {m['svc_dir']} record {m['svc_record_gt']} zbuf/mask at pixels [2::4, 2::4], bitwise)",
                        notes="real next observation after executing the candidate; valid = mask & zbuf < 70 runtime units"))
        for k in range(FS.K):
            man.append(dict(common, column=COLS[2 + k], panel_arrays=f"hyp_depth[{k}], hyp_valid[{k}], unknown",
                            upstream=f"{src} t_dec[{k}] * k_M * dz (fig4_scan.py; guards: 4x grid hash, h_value_k bitwise = planner log, next record = pick)",
                            notes=f"sample {k + 1} of K = 4 (frozen noise key); one-step value_cov {m['value_k'][k]:.1f}"))
    hs = [Patch(fc=FP.INVALID, ec="#888888", lw=0.4), Line2D([], [], color=FP.UNK_LINE, lw=0.8), Line2D([], [], color=FP.CAND, lw=0.9),
          Line2D([], [], color=FP.PATH, lw=0.8), Patch(fc=FP.OBS_RGB, ec="none")]
    labs = ["no surface within the sensor range / no predicted hit", "boundary of the unknown rays (hypotheses can differ only there)", "candidate (executed next) view",
            "camera path up to step t", "observed points (steps 0..t)"]
    fig.legend(hs, labs, loc="lower center", ncol=3, frameon=False, fontsize=FS_LEG, bbox_to_anchor=(0.5, 0.0), handlelength=1.3, handleheight=0.8,
               columnspacing=0.9, handletextpad=0.35, borderaxespad=0.1)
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
