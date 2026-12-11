"""Supplementary Fig. 5 (user 2026-11-21): planning depth and the GT-depth upper bound on the six unseen Macarons++ scenes.
Data = exp_d_depth_gt/results/summary.csv (analyze_dgt.py, pre-declared analysis): scene-equal means over Unseen-6 x 5 official starts with
95 % scene-bootstrap CIs. x = planning depth 1..5 (depth 1 = Table 4 one-step K = 4, depth 2 = Seen2Map, depth 3-5 = beam-3 lookahead);
solid orange = generated predictions (V3-T0, K = 4), star = Seen2Map (depth 2); green diamonds + dashed line = the same planner with the
ground-truth first-surface depth instead of the generated samples (depth 1 and 2); grey dashed line = MAGICIAN (Table 1, Unseen-6).
GT points drawn 0.12 to the right of their depth to keep the CI bars apart. Vertical bars = 95 % scene-bootstrap CIs of each
mean (scene spread; paired differences to depth 2 are much tighter, see exp_d_depth_gt/results/paired_vs_depth2.csv). Style = Fig. 4 v3. Outputs: fig5_v1.{png,pdf}. Usage: python make_fig5_depth.py   (seen2scene env, CPU)"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
sys.path.insert(0, os.path.join(REPO, "experiments", "cvpr_results", "fig", "scripts"))
import render as RD  # noqa: E402

plt = RD.plt
from matplotlib.lines import Line2D  # noqa: E402

RES = os.path.join(REPO, "experiments", "cvpr_results", "supplementary", "exp_d_depth_gt", "results", "summary.csv")
ORANGE, GREY, GREEN = RD.STYLE["V3-T0-D1"]["color"], RD.STYLE["MAG-B"]["color"], "#009E73"
MET = ("AUC@20", "AUC@100", "Final")
MAG = {"AUC@20": 0.300, "AUC@100": 0.686, "Final": 0.901}          # Table 1, Unseen-6
DEPTH = ["depth 1 (one-step)", "depth 2 (Seen2Map)", "depth 3", "depth 4", "depth 5"]
GT = ["GT depth, one-step", "GT depth, two-step"]


def main():
    rows = {r["config"]: r for r in csv.DictReader(open(RES))}
    assert all(c in rows for c in DEPTH + GT), sorted(rows)
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.45), gridspec_kw={"wspace": 0.36})
    for ax, n, tag in zip(axs, MET, ("(a)", "(b)", "(c)")):
        v = lambda c: (float(rows[c][n]), float(rows[c][f"{n}_ci95_lo"]), float(rows[c][f"{n}_ci95_hi"]))  # noqa: E731
        xs = np.arange(1, 6)
        ys = np.array([v(c)[0] for c in DEPTH])
        lo = np.array([v(c)[1] for c in DEPTH])
        hi = np.array([v(c)[2] for c in DEPTH])
        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="none", ecolor=ORANGE, elinewidth=0.6, alpha=0.4, capsize=0, zorder=1)
        ax.plot(xs, ys, color=ORANGE, lw=1.3, marker="o", ms=4.6, mfc=ORANGE, mec=ORANGE, zorder=3)
        ax.plot(2, ys[1], marker="*", ms=12.5, mfc=ORANGE, mec=ORANGE, mew=0.0, ls="none", zorder=5)
        g = np.array([v(c)[0] for c in GT])
        glo, ghi = np.array([v(c)[1] for c in GT]), np.array([v(c)[2] for c in GT])
        ax.errorbar([1.12, 2.12], g, yerr=[g - glo, ghi - g], fmt="none", ecolor=GREEN, elinewidth=0.6, alpha=0.4, capsize=0, zorder=1)
        ax.plot([1.12, 2.12], g, color=GREEN, lw=1.1, ls=(0, (3, 2)), marker="D", ms=4.4, mfc="white", mec=GREEN, mew=1.1, zorder=4)
        ax.axhline(MAG[n], color=GREY, lw=0.9, ls=(0, (5, 3)), zorder=2)
        ax.text(5.2, MAG[n] - 0.002, "MAGICIAN", fontsize=6.2, color="#444444", ha="right", va="top")
        y0, y1 = ax.get_ylim()
        ax.set_ylim(min(y0, MAG[n] - 0.07 * (y1 - y0)), y1)              # room for the MAGICIAN label under its line
        ax.set_xticks(xs)
        ax.set_xlim(0.7, 5.3)
        ax.set_xlabel("Planning depth (steps)", fontsize=7.2)
        ax.set_ylabel(n, fontsize=7.5)
        ax.set_title(f"{tag} {n} vs. planning depth", fontsize=8.2)
        ax.tick_params(labelsize=6.6)
        ax.grid(color="#E3E3E3", lw=0.5)
        ax.set_axisbelow(True)
    h = [Line2D([], [], color=ORANGE, lw=1.3, marker="o", ms=4.4, mfc=ORANGE, mec=ORANGE, label="Ours, generated predictions"),
         Line2D([], [], color="none", ls="none", marker="*", mfc=ORANGE, mec=ORANGE, mew=0.0, ms=9.5, label="Seen2Map (full model, depth 2)"),
         Line2D([], [], color=GREEN, lw=1.1, ls=(0, (3, 2)), marker="D", ms=4.2, mfc="white", mec=GREEN, mew=1.1, label="Same planner, ground-truth depth"),
         Line2D([], [], color=GREY, lw=0.9, ls=(0, (5, 3)), label="MAGICIAN")]
    fig.legend(handles=h, fontsize=6.6, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=2.2)
    fig.subplots_adjust(bottom=0.27, top=0.89, left=0.075, right=0.99)
    RD.save(fig, os.path.join(HERE, "fig5_v1"))
    print("fig5_v1 written")


if __name__ == "__main__":
    main()
