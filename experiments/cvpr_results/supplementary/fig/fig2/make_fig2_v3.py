"""Supplementary Fig. 2 (user 2026-11-20): coverage curves per unseen unit, outdoor and indoor in one figure.
Row 1: the six Macarons++ scenes no method was trained on (Unseen-6, 100 steps, mean of 5 official starts, official coverage).
Rows 2-3: the twelve MP3D HO-12 floors (houses never used for training or checkpoint selection; 150 steps, mean of 2 starts, C_obs).
Methods: Seen2Map (Ours), MAGICIAN, MACARONS (outdoor only: no indoor runner), SCONE, FisherRF (Full), Random Walk.
Data: validated records via supplementary/scripts/supp_data.py (same numbers as Table 1 v4 / Table S2 / S3).
v3 (user 2026-11-23): = v2 with MP3D panel titles from supp_data.mp3d_label (same 5-character abbreviation, plus the main-paper name in
brackets: "oLBMN L2 (Scene 1)"); v1 is not rewritten. Outputs: fig2_v3.{pdf,png}, values.csv (unchanged). Usage: python make_fig2_v3.py"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "scripts"))
import supp_data as D  # noqa: E402
import render as RD  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ORDER = ["RANDOM", "FISHERRF", "SCONE", "MACARONS", "MAG-B", "V3-T0-D1"]          # drawing order, Ours on top
LEGEND = ["V3-T0-D1", "MAG-B", "MACARONS", "SCONE", "FISHERRF", "RANDOM"]
STY = {"V3-T0-D1": dict(color="#D55E00", ls="-", lw=1.7, label="Seen2Map (Ours)"),
       "MAG-B": dict(color="#555555", ls="--", lw=1.2, label="MAGICIAN"),
       "MACARONS": dict(color="#0072B2", ls="-.", lw=1.0, label="MACARONS"),
       "SCONE": dict(color="#009E73", ls=(0, (1.3, 1.3)), lw=1.1, label="SCONE"),
       "FISHERRF": dict(color="#CC79A7", ls=(0, (4, 1.5, 1, 1.5)), lw=1.0, label="FisherRF (Full)"),
       "RANDOM": dict(color="#9A9A9A", ls=":", lw=1.0, label="Random Walk")}
NAMES = {"alhambra": "Alhambra", "neuschwanstein": "Neuschwanstein", "eiffel": "Eiffel Tower", "bridge": "Manhattan Bridge",
         "barts": "Barts", "sestino_museum": "Sestino Museum"}


def panel(ax, curves, T, title, show_y, show_x, big=False):
    for m in ORDER:
        if m not in curves:
            continue
        st = STY[m]
        ax.plot(np.arange(T + 1), curves[m], color=st["color"], ls=st["ls"], lw=st["lw"], zorder=4 if m == "V3-T0-D1" else 3)
    ax.set_title(title, fontsize=8.6 if big else 6.6, pad=3.5 if big else 2.5)
    ax.set_xlim(0, T)
    ax.set_ylim(0, 1.02 if big else 1.0)
    if big:                                                              # v2 (user 2026-11-20): denser, readable ticks
        ax.set_xticks(np.arange(0, T + 1, 20 if T == 100 else 30))
        ax.set_yticks(np.round(np.arange(0, 1.01, 0.2), 1))
        ax.tick_params(labelsize=7.0, length=2.5, pad=2)
    else:
        ax.set_xticks([0, T // 2, T])
        ax.set_yticks([0, 0.5, 1.0])
        ax.tick_params(labelsize=5.6, length=2, pad=1.5)
    if not show_y:
        ax.set_yticklabels([])
    if not show_x:
        ax.set_xticklabels([])
    ax.grid(color="#E8E8E8", lw=0.4)
    ax.set_axisbelow(True)


def main():
    co = D.outdoor()
    ci, split = D.indoor()
    HO = sorted(u for u, s in split.items() if s == "HO")
    rows = []
    fig = plt.figure(figsize=(7.0, 4.25))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 2.0], hspace=0.62, left=0.055, right=0.995, top=0.915, bottom=0.125)
    top = outer[0].subgridspec(1, 6, wspace=0.12)
    bot = outer[1].subgridspec(2, 6, wspace=0.12, hspace=0.34)
    axs = np.empty((3, 6), dtype=object)
    for j in range(6):
        axs[0, j] = fig.add_subplot(top[0, j])
        axs[1, j] = fig.add_subplot(bot[0, j])
        axs[2, j] = fig.add_subplot(bot[1, j])
    for j, s in enumerate(D.UNSEEN6):
        cur = {m: np.mean([co[m][(s, k)] for k in range(5)], 0) for m in ORDER}
        panel(axs[0, j], cur, 100, NAMES[s], j == 0, True)
        rows += [["outdoor", s, m] + [f"{x:.5f}" for x in cur[m]] for m in ORDER]
    for i, lv in enumerate(HO):
        ax = axs[1 + i // 6, i % 6]
        cur = {m: np.mean([ci[m][k] for k in ci[m] if k[0] == lv], 0) for m in ORDER if m in ci}
        house, level = lv.rsplit("_", 1)
        panel(ax, cur, 150, f"{house[:5]} {level}", i % 6 == 0, i // 6 == 1)
        rows += [["indoor", lv, m] + [f"{x:.5f}" for x in cur[m]] for m in cur]
    for r in range(3):
        axs[r, 0].set_ylabel("coverage", fontsize=6.4, labelpad=1.5)
    for ax in list(axs[0]) + list(axs[2]):
        ax.set_xlabel("step", fontsize=6.0, labelpad=0.5)
    y_a = axs[0, 0].get_position().y1 + 0.055
    y_b = axs[1, 0].get_position().y1 + 0.048
    fig.text(0.006, y_a, "(a) Macarons++ (100 steps)", fontsize=7.2, ha="left", va="bottom", fontweight="bold")
    fig.text(0.006, y_b, "(b) MP3D (150 steps)", fontsize=7.2, ha="left", va="bottom", fontweight="bold")
    hs = [Line2D([0], [0], color=STY[m]["color"], ls=STY[m]["ls"], lw=STY[m]["lw"] + 0.3) for m in LEGEND]
    fig.legend(hs, [STY[m]["label"] for m in LEGEND], loc="lower center", ncol=6, fontsize=6.4, handlelength=2.6, columnspacing=1.3,
               bbox_to_anchor=(0.5, -0.005))
    pos = None
    plt.close(fig)                                                   # v3: v1 not rewritten
    # ---- fig2_v2 (user 2026-11-20: v1 too compressed; density of the earlier fig_s2_curves, y ticks 0.0-1.0 every 0.2)
    fig = plt.figure(figsize=(11.0, 7.9))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 2.0], hspace=0.30, left=0.045, right=0.995, top=0.93, bottom=0.09)
    top = outer[0].subgridspec(1, 6, wspace=0.10)
    bot = outer[1].subgridspec(2, 6, wspace=0.10, hspace=0.36)
    ax2 = np.empty((3, 6), dtype=object)
    for j in range(6):
        ax2[0, j] = fig.add_subplot(top[0, j])
        ax2[1, j] = fig.add_subplot(bot[0, j])
        ax2[2, j] = fig.add_subplot(bot[1, j])
    for j, s_ in enumerate(D.UNSEEN6):
        cur = {m: np.mean([co[m][(s_, k)] for k in range(5)], 0) for m in ORDER}
        panel(ax2[0, j], cur, 100, NAMES[s_], j == 0, True, big=True)
    for i, lv in enumerate(HO):
        cur = {m: np.mean([ci[m][k] for k in ci[m] if k[0] == lv], 0) for m in ORDER if m in ci}
        house, level = lv.rsplit("_", 1)
        panel(ax2[1 + i // 6, i % 6], cur, 150, D.mp3d_label(lv), i % 6 == 0, True, big=True)    # x ticks on both MP3D rows (user)
    for r in range(3):
        ax2[r, 0].set_ylabel("coverage", fontsize=8.0, labelpad=2)
    for ax in ax2.flat:
        ax.set_xlabel("step", fontsize=7.8, labelpad=1)
    fig.text(0.004, ax2[0, 0].get_position().y1 + 0.03, "(a) Macarons++ (100 steps)",
             fontsize=9.6, ha="left", va="bottom", fontweight="bold")
    fig.text(0.004, ax2[1, 0].get_position().y1 + 0.03, "(b) MP3D (150 steps)",
             fontsize=9.6, ha="left", va="bottom", fontweight="bold")
    hs = [Line2D([0], [0], color=STY[m]["color"], ls=STY[m]["ls"], lw=STY[m]["lw"] + 0.5) for m in LEGEND]
    fig.legend(hs, [STY[m]["label"] for m in LEGEND], loc="lower center", ncol=6, fontsize=8.6, handlelength=2.8, columnspacing=1.6,
               bbox_to_anchor=(0.5, -0.003))
    RD.save(fig, os.path.join(HERE, "fig2_v3"))
    with open(os.path.join(HERE, "values.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "unit", "method"] + [f"c{t}" for t in range(151)])
        w.writerows(rows)
    print("written fig2_v1", pos)


if __name__ == "__main__":
    main()
