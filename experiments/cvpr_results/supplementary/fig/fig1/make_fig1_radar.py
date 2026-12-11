"""Supplementary Fig. 1 (user 2026-11-20): per-scene radar on the six unseen Macarons++ scenes of Table 1 (Unseen-6, no method was
trained on them). Four single charts: AUC@20, Cov@20, AUC@100, Final coverage (Cov@100). Methods: Seen2Map (Ours), MAGICIAN, MACARONS,
SCONE (paper colours, line style + marker as second encoding). Value per scene = mean over its 5 official starts (validated records,
supplementary/scripts/supp_data.py).
Radial scale (fixed before drawing): ONE linear scale per chart, shared by all six axes (no per-axis scaling):
  lo = floor((min - 0.05) / 0.05) * 0.05, hi = min(1, ceil((max + 0.02) / 0.05) * 0.05), min / max over the 4 methods x 6 scenes.
  The centre is lo (not 0). Hexagonal grid rings at 4 equal steps, no numbers in the figure (user); the ranges are in README.md.
Outputs: fig1_radar_{auc20,cov20,auc100,final}.{pdf,png}, fig1_radar_row4.{pdf,png} (preview), fig1_v1.{pdf,png} (chosen by the
user 2026-11-20: AUC@20 | AUC@100 | Final coverage, 7.0 in wide), values.csv, README.md.
Usage: python make_fig1_radar.py"""
import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "scripts"))
import supp_data as D  # noqa: E402
import render as RD  # noqa: E402  (fig/scripts on sys.path via supp_data)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

METHODS = ["SCONE", "MACARONS", "MAG-B", "V3-T0-D1"]                  # drawing order: Ours on top
LEGEND = ["V3-T0-D1", "MAG-B", "MACARONS", "SCONE"]
STY = {"V3-T0-D1": dict(color="#D55E00", ls="-", lw=2.0, marker="o", ms=4.2, label="Seen2Map (Ours)"),
       "MAG-B": dict(color="#555555", ls="--", lw=1.4, marker="s", ms=3.6, label="MAGICIAN"),
       "MACARONS": dict(color="#0072B2", ls="-.", lw=1.3, marker="^", ms=3.8, label="MACARONS"),
       "SCONE": dict(color="#009E73", ls=(0, (1.3, 1.3)), lw=1.3, marker="v", ms=3.8, label="SCONE")}
NAMES = {"alhambra": "Alhambra", "neuschwanstein": "Neuschwanstein", "eiffel": "Eiffel Tower", "bridge": "Manhattan\nBridge",
         "barts": "Barts", "sestino_museum": "Sestino\nMuseum"}
CHARTS = [("auc20", "AUC@20", "AUC", 20), ("cov20", "Coverage@20", "Cov", 20), ("auc100", "AUC@100", "AUC", 100),
          ("final", "Final coverage", "Cov", 100)]


def scale(vals):
    lo = math.floor(round((min(vals) - 0.05) / 0.05, 9)) * 0.05
    hi = min(1.0, math.ceil(round((max(vals) + 0.02) / 0.05, 9)) * 0.05)
    return round(lo, 2), round(hi, 2)


def scale_nice(vals):
    """v1.1 (user 2026-11-20: the ranges differ between sub-figures, so print them): 4 equal rings with readable values.
    Smallest step in (0.10, 0.15, 0.20, 0.25) for which some lo (multiple of 0.05, lo <= min - 0.05) gives
    hi = lo + 4 step >= min(1, max + 0.02) and hi <= 1; the largest such lo is used."""
    a, b = min(vals) - 0.05, min(1.0, max(vals) + 0.02)
    for step in (0.10, 0.15, 0.20, 0.25):
        lo = math.floor(round(a / 0.05, 9)) * 0.05
        while lo >= -1e-9:
            if lo + 4 * step >= b - 1e-9 and lo + 4 * step <= 1.0 + 1e-9:
                return round(lo, 2), round(lo + 4 * step, 2)
            lo -= 0.05
    raise ValueError(vals)


def tick_direction(charts):
    """One direction for the ring values of all sub-figures: among the 6 spokes and 6 edge midpoints that are not near-horizontal
    (|y| >= 0.3, so the four numbers do not run into each other), the one whose ring points are farthest from every plotted polygon
    segment of every chart (max over directions of the min distance). charts = [(val, lo, hi), ...]"""
    n = len(D.UNSEEN6)
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    ux, uy = np.cos(ang), np.sin(ang)
    cands = [np.array([ux[j], uy[j]]) for j in range(n)] + [np.array([(ux[j] + ux[(j + 1) % n]) / 2, (uy[j] + uy[(j + 1) % n]) / 2]) for j in range(n)]
    cands = [d for d in cands if abs(d[1]) >= 0.3]

    def dist(pt, a, b):
        ab, ap = b - a, pt - a
        t = float(np.clip(ap @ ab / max(ab @ ab, 1e-12), 0, 1))
        return float(np.linalg.norm(pt - (a + t * ab)))
    segs = []
    for val, lo, hi in charts:
        for m in METHODS:
            r = np.clip((np.asarray(val[m]) - lo) / (hi - lo), 0, 1)
            P = np.stack([r * ux, r * uy], 1)
            segs.append([(P[i], P[(i + 1) % n]) for i in range(n)])
    fs = np.linspace(0.25, 1.0, 4)
    return max(cands, key=lambda d: min(dist(d * f, a, b) for f in fs for sg in segs for a, b in sg))


def draw(ax, val, lo, hi, title, label_size=8.0, xpad=1.45, ticks=None, transparent=False):
    n = len(D.UNSEEN6)
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n                      # first scene at the top, clockwise
    ux, uy = np.cos(ang), np.sin(ang)
    for f in np.linspace(0.25, 1.0, 4):                                  # hexagonal rings, no numbers
        ax.plot(np.r_[ux, ux[0]] * f, np.r_[uy, uy[0]] * f, color="#C8C8C8" if f < 1 else "#888888", lw=0.5 if f < 1 else 0.8, zorder=1)
    for x, y in zip(ux, uy):
        ax.plot([0, x], [0, y], color="#D6D6D6", lw=0.5, zorder=1)
    for m in METHODS:
        st = STY[m]
        r = np.clip((np.asarray(val[m]) - lo) / (hi - lo), 0, 1)
        xs, ys = np.r_[r * ux, r[0] * ux[0]], np.r_[r * uy, r[0] * uy[0]]
        if m == "V3-T0-D1":
            ax.fill(xs, ys, color=st["color"], alpha=0.12, lw=0, zorder=2)
        ax.plot(xs, ys, color=st["color"], ls=st["ls"], lw=st["lw"], marker=st["marker"], ms=st["ms"], zorder=4 if m == "V3-T0-D1" else 3)
    for s, x, y in zip(D.UNSEEN6, ux, uy):
        ha = "center" if abs(x) < 0.2 else ("left" if x > 0 else "right")
        va = "bottom" if y > 0.5 else ("top" if y < -0.5 else "center")
        ax.text(x * 1.10, y * 1.10, NAMES[s], ha=ha, va=va, fontsize=label_size, linespacing=0.95)
    if ticks is not None and ticks is not False:
        best = np.asarray(ticks, float)                                  # common direction chosen in main() (tick_direction)
        fs = np.linspace(0.25, 1.0, 4)
        for f in fs:
            ax.text(best[0] * f, best[1] * f, f"{lo + f * (hi - lo):.2f}", fontsize=label_size - 1.4, color="#666666", ha="center", va="center",
                    zorder=5, bbox=None if transparent else dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.25))
        ax.text(0.5, 1.0, f"centre {lo:.2f} \u2192 outer ring {hi:.2f}", transform=ax.transAxes, fontsize=label_size - 0.8, color="#666666",
                ha="center", va="bottom")
    ax.set_title(title, fontsize=label_size + 1.5, pad=16 if ticks is None or ticks is False else 13)
    ax.set_xlim(-xpad, xpad)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")


def legend_handles():
    return [Line2D([0], [0], color=STY[m]["color"], ls=STY[m]["ls"], lw=STY[m]["lw"], marker=STY[m]["marker"], ms=STY[m]["ms"]) for m in LEGEND], \
           [STY[m]["label"] for m in LEGEND]


def main():
    co = D.outdoor()
    data, rows, rng = {}, [], {}
    for key, title, a, T in CHARTS:
        val = {m: [float(np.mean([D.metric(co[m][(s, k)], a, T) for k in range(5)])) for s in D.UNSEEN6] for m in METHODS}
        lo, hi = scale([v for vv in val.values() for v in vv])
        data[key], rng[key] = val, (lo, hi)
        for i, s in enumerate(D.UNSEEN6):
            rows.append([title, s] + [f"{val[m][i]:.4f}" for m in LEGEND] + [lo, hi])
        fig, ax = plt.subplots(figsize=(3.3, 3.5))
        draw(ax, val, lo, hi, title)
        h, lab = legend_handles()
        fig.legend(h, lab, loc="lower center", ncol=2, fontsize=7.2, handlelength=2.6, bbox_to_anchor=(0.5, -0.02))
        fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.16)
        RD.save(fig, os.path.join(HERE, f"fig1_radar_{key}"))
    fig, axs = plt.subplots(1, 4, figsize=(11.4, 3.0))
    for ax, (key, title, _, _) in zip(axs, CHARTS):
        draw(ax, data[key], *rng[key], title, label_size=7.2, xpad=1.62)
    h, lab = legend_handles()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=7.5, handlelength=2.6, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.12, wspace=0.08)
    RD.save(fig, os.path.join(HERE, "fig1_radar_row4"))
    # fig1_v1 (user 2026-11-20): one row of three charts, AUC@20 | AUC@100 | Final coverage, paper text width
    sel = [c for c in CHARTS if c[0] in ("auc20", "auc100", "final")]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.75))
    for ax, (key, title, _, _) in zip(axs, sel):
        draw(ax, data[key], *rng[key], title, label_size=6.6, xpad=1.62)
    h, lab = legend_handles()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=6.8, handlelength=2.4, columnspacing=1.4, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.13, wspace=0.04)
    RD.save(fig, os.path.join(HERE, "fig1_v1"))
    # fig1_v1.1 (user 2026-11-20): same three charts, readable ring values printed on each sub-figure (scale_nice)
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.95))
    rng11 = {key: scale_nice([v for vv in data[key].values() for v in vv]) for key, _, _, _ in sel}
    tdir = tick_direction([(data[key], *rng11[key]) for key, _, _, _ in sel])
    for ax, (key, title, _, _) in zip(axs, sel):
        draw(ax, data[key], *rng11[key], title, label_size=6.6, xpad=1.62, ticks=tdir)
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=6.8, handlelength=2.4, columnspacing=1.4, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.84, bottom=0.12, wspace=0.04)
    RD.save(fig, os.path.join(HERE, "fig1_v1.1"))
    # fig1_v1.2 (user 2026-11-20): = v1.1 with the ring values on a transparent background (no white box)
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.95))
    for ax, (key, title, _, _) in zip(axs, sel):
        draw(ax, data[key], *rng11[key], title, label_size=6.6, xpad=1.62, ticks=tdir, transparent=True)
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=6.8, handlelength=2.4, columnspacing=1.4, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.84, bottom=0.12, wspace=0.04)
    RD.save(fig, os.path.join(HERE, "fig1_v1.2"))
    print("v1.1 ranges", rng11, "tick direction", np.round(tdir, 3))
    with open(os.path.join(HERE, "values.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chart", "scene"] + [STY[m]["label"] for m in LEGEND] + ["radial_lo", "radial_hi"])
        w.writerows(rows)
    L = ["# 补充材料 Fig. 1：未见场景雷达图（2026-11-20）", "",
         "生成脚本：`make_fig1_radar.py`（CPU，数据来自已校验的运行记录）。", "",
         "- **场景：** Table 1 的 6 个未见场景（Unseen-6），所有方法都没训练过。每个值是 5 个官方起点的平均。",
         "- **方法：** Seen2Map (Ours)、MAGICIAN、MACARONS、SCONE。",
         "- **定稿 v1（用户 2026-11-20 选定）：** `fig1_v1.{png,pdf}` = AUC@20 | AUC@100 | Final coverage 一行三张，宽 7.0 in，刻度见下表（图上不标数字）。",
         f"- **v1.1（用户 2026-11-20：各子图范围不同，要在图上标出）：** `fig1_v1.1.{{png,pdf}}`，三张子图同 v1，改动三处：",
         f"  - 刻度取整：每张子图 4 个等距的环，环值是好读的数（`scale_nice`：步长取 0.10 / 0.15 / 0.20 / 0.25 中最小可行的一个；下限为 0.05 的倍数，且 ≤ 最小值 − 0.05；外圈 ≥ min(1, 最大值 + 0.02)，且 ≤ 1）。"
         f"AUC@20 {rng11['auc20'][0]:.2f} → {rng11['auc20'][1]:.2f}；AUC@100 {rng11['auc100'][0]:.2f} → {rng11['auc100'][1]:.2f}；Final {rng11['final'][0]:.2f} → {rng11['final'][1]:.2f}。",
         "  - 标题下注明 \"centre … → outer ring …\"。",
         "  - 环值位置：三张子图共用一个方向，在非水平的轴线和扇区中线里，选离所有数据线最远的那个；浅灰小字、白底。",
         "- **v1.2（用户 2026-11-20）：** `fig1_v1.2.{png,pdf}` = v1.1，环值数字改为透明背景（去掉白色衬底）。",
         "- **候选：** 四张单图（AUC@20、Coverage@20、AUC@100、Final）和四图一行的预览 `fig1_radar_row4` 保留；Coverage@20 没有进定稿。",
         "- **刻度：** 每张图一个线性刻度，6 个轴共用，不按轴单独缩放；中心是下限 lo，不是 0；图上不标数字。",
         "  - 规则（画图前定好）：lo = 4 种方法 × 6 个场景的最小值减 0.05，向下取到 0.05 的倍数；hi = 最大值加 0.02，向上取到 0.05 的倍数，不超过 1。",
         "  - 网格是 4 个等距六边形环。", "",
         "| 图 | 半径范围（中心 → 外圈） | 每个环的间隔 |", "|---|---|---|"]
    for key, title, _, _ in CHARTS:
        lo, hi = rng[key]
        L.append(f"| {title} | {lo:.2f} → {hi:.2f} | {(hi - lo) / 4:.3f} |")
    L += ["", "**caption 草稿：** Per-scene results on the six Macarons++ scenes that no method was trained on (mean of 5 starts). "
          "Each chart uses one linear radial scale for all axes; the centre is not zero (ranges in the supplementary text).",
          "", "**关于 log 刻度：** 没有采用。",
          "- 对指标本身取 log，会拉开低分区、压缩高分区，而 Ours 和 MAGICIAN 的差别主要在高分区。",
          "- 对 1 − x 取 log，会把接近 1 时的微小差别（如 0.998 对 0.996）放得很大。"]
    open(os.path.join(HERE, "README.md"), "w").write("\n".join(L) + "\n")
    print({k: v for k, v in rng.items()})


if __name__ == "__main__":
    main()
