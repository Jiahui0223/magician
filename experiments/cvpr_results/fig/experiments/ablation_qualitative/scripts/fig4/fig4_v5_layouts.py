"""EXP9 Fig. 4 v5-1 / v5-2 (user requests 2026-11-16): layout revisions of fig4_v5_zoom, same data, same colours, same zoom windows.
fig4_v5.py is imported unchanged; every panel is drawn by its functions. Outputs go into fig/fig4/fig4_v5/ next to the v5 files.

v5-1 (was fig4_v51):
  1. Two arrows per boxed panel: from the bottom corners of the zoom box to the top corners of the x3 crop directly below it.
  2. First column of the zoom rows is empty (v5: "Zoom-in (x3) of the boxed region ->"); headers "Current view" / "Candidate view".
  3. Tighter vertical spacing; still 6 panel rows, 3 depth colour bars, 2-line legend.
  4. Each depth colour bar spans its main row and the zoom row below it (same depth range).
v5-2 = v5-1 with
  5. plain connector lines instead of arrows (no arrow heads, like a zoom / camera frustum);
  6. one-line legend (unknown rays / known rays / no surface); the surface-hit-variation colours and the zoom boxes go into the caption.

CPU only, seen2scene env, CUDA_VISIBLE_DEVICES=""."""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig4_v5 as F5  # noqa: E402

FS, F3 = F5.FS, F5.F3
plt = F5.plt
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.patches import ConnectionPatch, Rectangle  # noqa: E402

OUT = FS.REPO + "experiments/cvpr_results/fig/fig4/fig4_v5/"
COLS = ["Current view", "Candidate view", "GT surface depth", "Generated 1", "Generated 2", "Generated 3", "Generated 4", "Surface-hit variation"]
META = {"pdf": {"CreationDate": None, "Creator": "EXP9 fig4_v5_layouts.py"}, "png": {"Software": "EXP9 fig4_v5_layouts.py"},
        "svg": {"Date": None, "Creator": "EXP9 fig4_v5_layouts.py"}}
FIG_W, LAB, GAP, GAP_P, CB_W, CB_GAP = 6.875, 0.17, 0.028, 0.06, 0.055, 0.04
HEAD, ZGAP, RGAP = 0.12, 0.05, 0.045                                 # v5: 0.16, 0.035, 0.075
VERSIONS = {"v5-1": {"connector": "arrow", "legend_lines": 2, "leg_h": 0.30},
            "v5-2": {"connector": "line", "legend_lines": 1, "leg_h": 0.17},   # v5 legend band: 0.36
            "v5-3": {"connector": "thin", "legend_lines": 1, "leg_h": 0.17},    # recommended
            "v5-3b": {"connector": "tube", "legend_lines": 1, "leg_h": 0.17}}   # alternative


def connectors(fig, ax, axz, y, x, s, kind):
    """box bottom-left -> crop top-left, box bottom-right -> crop top-right."""
    yb = y + F5.WIN_H - 0.5
    for xa, xb in ((x - 0.5, 0.0), (x + F5.WIN_W - 0.5, 1.0)):
        kw = dict(xyA=(xa, yb), coordsA=ax.transData, xyB=(xb, 1.0), coordsB=axz.transAxes, color="black", shrinkA=0, zorder=10)
        if kind == "arrow":
            con = ConnectionPatch(arrowstyle="-|>,head_length=0.35,head_width=0.18", mutation_scale=8 * s, lw=0.55 * s, shrinkB=0.6 * s, **kw)
            con.set_path_effects([pe.Stroke(linewidth=1.5 * s, foreground="white"), pe.Normal()])
        else:
            con = ConnectionPatch(arrowstyle="-", lw=0.5 * s, shrinkB=0, **kw)
            con.set_path_effects([pe.Stroke(linewidth=1.3 * s, foreground="white"), pe.Normal()])
        fig.add_artist(con)


def zoom_link(fig, ax, axz, y, x, s, kind):
    """v5-3: box, connectors and zoom frame drawn as figure-level artists in exact layers, so every connector starts exactly at a box
    corner and ends exactly at a zoom-frame corner (no halo blobs, no caps sticking out):
      tube : connectors in the box's own style (black casing 1.3, white core 0.55); all casings, then all cores, then the zoom frame;
      thin : thin black line (0.5) with a white halo (1.3) UNDER the box and the zoom frame.
    Butt caps, mitre joins, no pixel snapping (PNG geometry = PDF geometry)."""
    yb = y + F5.WIN_H - 0.5
    ends = [((x - 0.5, yb), (0.0, 1.0)), ((x + F5.WIN_W - 0.5, yb), (1.0, 1.0))]

    def con(lw, col, z):
        for a, b in ends:
            c = ConnectionPatch(xyA=a, coordsA=ax.transData, xyB=b, coordsB=axz.transAxes, arrowstyle="-", lw=lw * s, color=col, shrinkA=0,
                                shrinkB=0, capstyle="butt", joinstyle="miter", zorder=z)
            c.set_snap(False)
            fig.add_artist(c)

    def rect(lw, col, z):
        r = Rectangle((x - 0.5, y - 0.5), F5.WIN_W, F5.WIN_H, transform=ax.transData, fill=False, ec=col, lw=lw * s, joinstyle="miter",
                      capstyle="butt", zorder=z, snap=False, clip_on=False)
        fig.add_artist(r)

    if kind == "tube":
        con(1.3, "black", 20)
        rect(1.3, "black", 20)
        con(0.55, "white", 21)
        rect(0.55, "white", 21)
    else:
        con(1.3, "white", 19)
        con(0.5, "black", 20)
        rect(1.3, "black", 21)
        rect(0.55, "white", 22)
    for sp in axz.spines.values():
        sp.set_visible(False)
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=axz.transAxes, fill=False, ec="black", lw=1.0 * s, joinstyle="miter", zorder=23,
                             snap=False, clip_on=False))


def one_line_legend(fig, y, fs):
    h, l, _, _ = F5.legend_items()
    fig.legend(h, l, ncol=3, bbox_to_anchor=(0.5, y), loc="center", frameon=False, fontsize=fs, handlelength=1.5, handleheight=0.9,
               columnspacing=1.6, handletextpad=0.45, borderaxespad=0.0)


def composite(rows, path_noext, cfg):
    CB_BAND = CB_W + 0.30
    pw = (FIG_W - LAB - 5 * GAP - 2 * GAP_P - CB_GAP - CB_BAND - 0.01) / 8
    ph = pw * FS.GH / FS.GW
    unit_h = 2 * ph + ZGAP
    LEG = cfg["leg_h"]
    fig_h = HEAD + len(rows) * unit_h + (len(rows) - 1) * RGAP + LEG
    fig = plt.figure(figsize=(FIG_W, fig_h))
    fx, fy = (lambda v: v / FIG_W), (lambda v: v / fig_h)
    xs = [LAB, LAB + pw + GAP_P] + [LAB + 2 * pw + 2 * GAP_P + j * (pw + GAP) for j in range(5)]
    x_cb = xs[6] + pw + CB_GAP
    xs.append(x_cb + CB_BAND)
    for j, c in enumerate(COLS):
        fig.text(fx(xs[j] + 0.5 * pw), fy(fig_h - HEAD + 0.03), c, ha="center", va="bottom", fontsize=6.6)
    s = pw / F5.COMP_PW
    for i, r in enumerate(rows):
        y_top = fig_h - HEAD - i * (unit_h + RGAP)
        y0 = y_top - ph
        fns = F5.panel_fns(r)
        y, x = r["win"]
        fig.text(fx(LAB - 0.075), fy(y_top - 0.5 * unit_h), r["label"], rotation=90, ha="center", va="center", fontsize=7.0)
        for j, (name, (full, crop)) in enumerate(fns.items()):
            ax = fig.add_axes([fx(xs[j]), fy(y0), fx(pw), fy(ph)])
            out = full(ax, s)
            if name.startswith("3_"):
                im = out
            if crop is None:
                continue
            axz = fig.add_axes([fx(xs[j]), fy(y0 - ZGAP - ph), fx(pw), fy(ph)])
            crop(axz, s)
            if cfg["connector"] in ("tube", "thin"):
                zoom_link(fig, ax, axz, y, x, s, cfg["connector"])
                continue
            F5.box(ax, y, x, s)
            F5.zoom_frame(axz, s)
            connectors(fig, ax, axz, y, x, s, cfg["connector"])
        cax = fig.add_axes([fx(x_cb), fy(y0 - ZGAP - ph), fx(CB_W), fy(unit_h)])     # spans main + zoom row (same depth scale)
        cb = fig.colorbar(im, cax=cax)
        cb.outline.set_linewidth(0.4)
        step = 10.0 if r["meta"]["domain"] == "outdoor" else 1.0
        lo = np.ceil(r["vmin"] / step - 1e-9) * step
        ticks = np.arange(lo, r["vmax"] + 1e-9, 2 * step)
        cb.set_ticks(ticks)
        cb.ax.set_yticklabels([str(int(round(t))) for t in ticks])
        cb.ax.tick_params(labelsize=6.0, length=1.5, width=0.4, pad=1)
        unit = "scene units" if r["meta"]["depth_unit"] == "scene units" else "m"
        cb.set_label(f"depth ({unit})", fontsize=6.0, labelpad=1.5)
    if cfg["legend_lines"] == 2:
        F5.draw_legend(fig, fy(LEG - 0.10), fy(LEG - 0.25), 7.0, True)
    else:
        one_line_legend(fig, fy(LEG - 0.095), 7.0)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{path_noext}.{ext}", dpi=300, metadata=META[ext])
    plt.close(fig)
    return fig_h


def legend_file(d):
    fig = plt.figure(figsize=(6.875, 0.17))
    one_line_legend(fig, 0.5, 7.0)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(d + f"legend_one_line.{ext}", dpi=600, metadata=META[ext])
    plt.close(fig)


def main():
    rows = []
    with open(OUT + "zoom_windows.csv") as f:
        v5win = {d["row"]: (int(d["win_row0"]), int(d["win_col0"])) for d in csv.DictReader(f)}
    for sname, tag, case, byrow, label in F5.ROWS:
        r = F3.load_row(sname, tag, case)
        z = np.load(r["npz"])
        best, _, _, _ = F5.pick_window(r, F5.roi_inside(r, z))
        assert (best[2], best[3]) == v5win[byrow], (byrow, best, v5win[byrow])     # same rule, same window as v5
        r.update({"win": (best[2], best[3]), "label": label, "byrow": byrow})
        rows.append(r)
    h = {v: composite(rows, OUT + f"fig4_{v}", cfg) for v, cfg in VERSIONS.items()}
    legend_file(OUT + "legend/")
    json.dump({"base_style": "style.json (v5, unchanged)", "versions": VERSIONS,
               "layout_in": {"fig_w": FIG_W, "head": HEAD, "zoom_gap": ZGAP, "scene_gap": RGAP},
               "connector": "black, white halo; v5-1 arrows lw 0.55, v5-2 lines lw 0.5 (x panel scale)",
               "fig_h_in": {k: round(v, 3) for k, v in h.items()}}, open(OUT + "style_v5-1_v5-2.json", "w"), indent=1)
    print({k: f"6.875 x {v:.2f} in" for k, v in h.items()})


if __name__ == "__main__":
    main()
