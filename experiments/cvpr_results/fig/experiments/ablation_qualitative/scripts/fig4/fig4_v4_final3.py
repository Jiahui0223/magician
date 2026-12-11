"""EXP9 Fig. 4 final3 (user decision 2026-11-12 00:15, deviation log "Fig. 4 final3 + outdoor candidates"). CPU only (seen2scene env;
run with CUDA_VISIBLE_DEVICES=""), nothing is re-computed: every panel is drawn from the per-case arrays exported by fig4_v4_sources.py.

Rows (chosen by the user): setA (b) Bannerman s3 t0, setB (b) Colosseum s3 t0, setB (d) QUCTc6BB5sX L1 S34 t40.
Output: experiments/cvpr_results/fig/fig4/fig4_v4_sources/final3/
  fig4_final3.{pdf,png}                       7 columns: Current view (RGB) | Candidate view (RGB, unknown tinted) | GT future depth |
                                              Hypothesis 1-4 (+ one colour bar per row)
  fig4_final3_with_disagreement.{pdf,png}     the same + optional 8th column "Hypothesis disagreement"
  disagreement_panels/<row>_<case>__disagreement{,_hires}.{png,pdf}   the extra column as separate panels (+ legend key)
  cases.csv                                   which set / panel files every row uses
"Hypothesis disagreement" (per scoring ray, 64 x 114): number of the K = 4 samples that predict a hit (finite first hit within the
sensor range = hyp_valid); shown in colour only on UNKNOWN rays where the samples disagree (1, 2 or 3 hits); UNKNOWN rays where they
agree (0 or 4 hits) light grey; known rays white (the samples are identical there by construction). The coloured share of the UNKNOWN
rays is exactly flip_share_on_unknown (asserted)."""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig4_select as FS  # noqa: E402
import fig4_panels as FP  # noqa: E402
import fig4_v3_panels as F3  # noqa: E402
import fig4_v4_sources as V4  # noqa: E402

plt = FP.plt
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

SRC = V4.OUT
OUT = SRC + "final3/"
ROWS = [("setA", "b", "outdoor_bannerman_s3_t0"), ("setB", "b", "outdoor_colosseum_s3_t0"), ("setB", "d", "indoor_QUCTc6BB5sX_L1_S34_t40")]
DIS_COLOURS = {"known": "#FFFFFF", "agree": "#E3E3E3", 1: "#B2ABD2", 2: "#8073AC", 3: "#542788"}
DIS_LABELS = {1: "1 of 4 samples hit", 2: "2 of 4 hit", 3: "3 of 4 hit", "agree": "unknown, samples agree", "known": "known ray"}
COLS7 = V4.COLS
COL_DIS = "Hypothesis\ndisagreement"


def disagreement_codes(hyp_valid, unk):
    """int8 [64, 114]: -2 known, -1 unknown and agreeing (0 or 4 hits), 1..3 = hits on disagreeing unknown rays."""
    hits = hyp_valid.sum(0)
    code = np.full(unk.shape, -2, np.int8)
    code[unk] = -1
    dis = unk & (hits > 0) & (hits < hyp_valid.shape[0])
    code[dis] = hits[dis]
    return code, float(dis[unk].mean()) if unk.any() else 0.0


def draw_disagreement(ax, code):
    order = [-2, -1, 1, 2, 3]
    cm = ListedColormap([DIS_COLOURS["known"], DIS_COLOURS["agree"], DIS_COLOURS[1], DIS_COLOURS[2], DIS_COLOURS[3]])
    idx = np.searchsorted(order, code)
    ax.imshow(idx, cmap=cm, vmin=-0.5, vmax=4.5, interpolation="nearest", aspect="auto")
    V4.frame(ax)


def dis_handles():
    keys = [1, 2, 3, "agree", "known"]
    return [Patch(fc=DIS_COLOURS[k], ec="#888888", lw=0.4) for k in keys], [DIS_LABELS[k] for k in keys]


def load_row(sname, tag, case):
    p = SRC + f"{sname}/data/{tag}_{case}.npz"
    z = np.load(p)
    meta = json.loads(str(z["meta_json"]))
    code, share = disagreement_codes(z["hyp_valid"], z["unknown"])
    assert abs(share - meta["flip_share_on_unknown"]) < 1e-9, (case, share, meta["flip_share_on_unknown"])
    return {"npz": p, "meta": meta, "cur_rgb": z["cur_rgb"], "cand_rgb": z["cand_rgb"], "unk": z["unknown"], "gt": z["gt_depth"], "gtv": z["gt_valid"],
            "hyp": z["hyp_depth"], "hypv": z["hyp_valid"], "vmin": float(z["vmin"]), "vmax": float(z["vmax"]), "code": code, "dis_share": share}


def composite(rows, path_noext, with_dis):
    cols = COLS7 + ([COL_DIS] if with_dis else [])
    FIG_W, L_IN, GAP, GAP_P = 7.0, 0.02, 0.03, 0.06
    R_IN = 0.48                                                       # colour-bar band
    TOP_IN, HEAD_IN, ROW_GAP, LEG_IN = 0.30, 0.15, 0.06, 0.24 if not with_dis else 0.36
    ncol = len(cols)
    n_gap_p = 2 + (1 if with_dis else 0)
    pw = (FIG_W - L_IN - R_IN - 4 * GAP - n_gap_p * GAP_P) / ncol
    ph = pw * FS.GH / FS.GW
    fig_h = TOP_IN + len(rows) * (HEAD_IN + ph) + (len(rows) - 1) * ROW_GAP + LEG_IN
    fig = plt.figure(figsize=(FIG_W, fig_h))
    fx, fy = (lambda x: x / FIG_W), (lambda y: y / fig_h)
    xs = [L_IN, L_IN + pw + GAP_P] + [L_IN + 2 * pw + 2 * GAP_P + j * (pw + GAP) for j in range(5)]
    x_cb = xs[6] + pw + 0.05
    if with_dis:
        xs.append(xs[6] + pw + GAP_P + R_IN - 0.02)                  # disagreement column right of the colour bar (0.02 in right margin)
    for j, c in enumerate(cols):
        fig.text(fx(xs[j] + 0.5 * pw), fy(fig_h - TOP_IN + 0.02), c, ha="center", va="bottom", fontsize=6.5, linespacing=1.0)
    for i, r in enumerate(rows):
        m = r["meta"]
        y_top = fig_h - TOP_IN - i * (HEAD_IN + ph + ROW_GAP)
        y0 = y_top - HEAD_IN - ph
        fig.text(fx(L_IN), fy(y_top - 0.5 * HEAD_IN), f"({chr(97 + i)}) {V4.scene_name(m)}, step {m['t']}   (known rays of the candidate view: "
                 f"{100 * m['known_share']:.0f}%)", ha="left", va="center", fontsize=6.5)
        ax = fig.add_axes([fx(xs[0]), fy(y0), fx(pw), fy(ph)])
        F3.draw_rgb(ax, r["cur_rgb"], r["unk"], outline=False)
        ax = fig.add_axes([fx(xs[1]), fy(y0), fx(pw), fy(ph)])
        V4.draw_tinted(ax, r["cand_rgb"], r["unk"], True)
        ax = fig.add_axes([fx(xs[2]), fy(y0), fx(pw), fy(ph)])
        im = FP.draw_depth(ax, r["gt"], r["gtv"], r["unk"], r["vmin"], r["vmax"], outline=False)
        for k in range(FS.K):
            ax = fig.add_axes([fx(xs[3 + k]), fy(y0), fx(pw), fy(ph)])
            FP.draw_depth(ax, r["hyp"][k], r["hypv"][k], r["unk"], r["vmin"], r["vmax"], outline=False)
        cax = fig.add_axes([fx(x_cb), fy(y0), fx(0.06), fy(ph)])
        cb = fig.colorbar(im, cax=cax)
        cb.outline.set_linewidth(0.4)
        step = FP.UNIT[m["domain"]][2]
        ticks = np.round(np.linspace(r["vmin"], r["vmax"], 4) / step) * step
        cb.set_ticks(ticks)
        cb.ax.set_yticklabels([f"{x:.0f}" if step >= 1 else f"{x:.1f}" for x in ticks])
        cb.ax.tick_params(labelsize=5.3, length=1.5, width=0.4, pad=1)
        cb.set_label("depth\n(scene units)" if m["depth_unit"] == "scene units" else "depth\n(m)", fontsize=5.3, labelpad=1.5, linespacing=0.95)
        if with_dis:
            ax = fig.add_axes([fx(xs[7]), fy(y0), fx(pw), fy(ph)])
            draw_disagreement(ax, r["code"])
    hs = [Patch(fc=V4.TINT, alpha=V4.ALPHA, ec=V4.TINT, lw=0.7), Patch(fc="white", ec="#888888", lw=0.4), Patch(fc=FP.INVALID, ec="#888888", lw=0.4)]
    labs = ["unknown rays (hypotheses are predicted here)", "known rays (all hypotheses = partial map)", "no surface within the sensor range / no predicted hit"]
    if with_dis:
        h2, l2 = dis_handles()
        fig.legend(h2, [f"disagreement: {l}" if j == 0 else l for j, l in enumerate(l2)], loc="lower center", ncol=5, frameon=False, fontsize=5.8,
                   bbox_to_anchor=(0.5, 0.0), handlelength=1.4, columnspacing=1.2, handletextpad=0.4, borderaxespad=0.1)
        fig.legend(hs, labs, loc="lower center", ncol=3, frameon=False, fontsize=5.8, bbox_to_anchor=(0.5, 0.12 / fig_h),
                   handlelength=1.4, columnspacing=1.2, handletextpad=0.4, borderaxespad=0.1)
    else:
        fig.legend(hs, labs, loc="lower center", ncol=3, frameon=False, fontsize=6.0, bbox_to_anchor=(0.5, 0.0), handlelength=1.5, columnspacing=1.4,
                   handletextpad=0.4, borderaxespad=0.1)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_noext}.{ext}", dpi=300, metadata=V4.META[ext])
    plt.close(fig)
    return fig_h


def legend_key(path_noext):
    fig = plt.figure(figsize=(1.6, 0.75))
    h, l = dis_handles()
    fig.legend(h, l, loc="center", ncol=1, frameon=False, fontsize=6, handlelength=1.4, handletextpad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_noext}.{ext}", dpi=300, metadata=V4.META[ext])
    plt.close(fig)


def main():
    os.makedirs(OUT + "disagreement_panels", exist_ok=True)
    rows = [load_row(*r) for r in ROWS]
    man = []
    for i, ((sname, tag, case), r) in enumerate(zip(ROWS, rows)):
        name = f"{chr(97 + i)}_{case}"
        for suf, size in V4.SIZES.items():
            V4.save(OUT + f"disagreement_panels/{name}__disagreement{suf}", lambda ax: draw_disagreement(ax, r["code"]), size)
        m = r["meta"]
        base = f"{sname}/panels_no_outline/{tag}_{case}"
        man.append({"final_row": chr(97 + i), "case": case, "source_set": sname, "source_row": tag, "scene": m["scene"], "start": m["start"], "step": m["t"],
                    "selection_rule": m["selection_rule"], "selected_as": m["selected_as"], "known_share": f"{m['known_share']:.4f}",
                    "flip_share_on_unknown": f"{m['flip_share_on_unknown']:.4f}", "disagreement_coloured_share_of_unknown": f"{r['dis_share']:.4f}",
                    "vmin": f"{r['vmin']:g}", "vmax": f"{r['vmax']:g}", "depth_unit": m["depth_unit"],
                    "current_rgb": base + "__cur_rgb.{png,pdf}", "candidate_tinted": f"{sname}/panels_with_outline/{tag}_{case}__cand_known_unknown.{{png,pdf}}",
                    "gt": base + "__gt.{png,pdf}", "hypotheses": base + "__hyp{1..4}.{png,pdf}",
                    "colorbar": f"{sname}/colorbars/{tag}_{case}__colorbar.{{png,pdf}}", "disagreement": f"final3/disagreement_panels/{name}__disagreement.{{png,pdf}}",
                    "hires": f"{sname}/panels_*_hires/{tag}_{case}__*; final3/disagreement_panels/{name}__disagreement_hires.*",
                    "data_npz": f"{sname}/data/{tag}_{case}.npz"})
    legend_key(OUT + "disagreement_panels/disagreement_legend")
    h1 = composite(rows, OUT + "fig4_final3", False)
    h2 = composite(rows, OUT + "fig4_final3_with_disagreement", True)
    with open(OUT + "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0].keys()))
        w.writeheader()
        w.writerows(man)
    for r in man:
        print(r["final_row"], r["case"], r["source_set"], r["source_row"], "known", r["known_share"], "flip", r["flip_share_on_unknown"])
    print(f"wrote final3 (7.0 x {h1:.2f} in; with disagreement 7.0 x {h2:.2f} in)")


if __name__ == "__main__":
    main()
