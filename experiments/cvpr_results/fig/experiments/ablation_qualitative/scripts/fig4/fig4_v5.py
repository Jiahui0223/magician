"""EXP9 Fig. 4 v5 (user request 2026-11-16): same 3 rows as the user's fig4_multi_hypothesis_depth_prediction.pdf (= v4 final3:
Bannerman s3 t0 | Colosseum s3 t0 | MP3D QUCTc6BB5sX L1 S34 t40), two changes, nothing re-computed (all arrays from the v4 setA / setB
npz files, CPU only, seen2scene env, run with CUDA_VISIBLE_DEVICES=""):

1. Colours. "Known rays" (white) and "no surface" (light grey #D9D9D9) were too similar, and the variation map used a second light grey
   (#E3E3E3, unknown + samples agree) that looked identical to "no surface". v5:
     - depth panels: no surface / no predicted hit = NOHIT (#BFBFBF, darker); viridis_r scale unchanged;
     - surface-hit variation: known rays white (= untinted, as in the candidate RGB), UNKNOWN rays where the 4 samples agree light
       orange (the unknown tint, lighter), UNKNOWN rays where they disagree 3 magenta levels (1 / 2 / 3 of 4 samples hit). No grey and no
       purple any more (purple is the far end of the viridis_r depth bar next to it).
2. Zoom-in on the surface-hit variation. One window per row, chosen by a fixed rule (no visual picking):
     window = 21 x 38 scoring cells (1/3 of each side, the panel aspect), stride 1;
     valid  = every GT hit on an UNKNOWN ray inside the window lies inside the scene ROI box (same validity idea as the row selection
              rule max_p90_inbox: the real surface is inside the modelled region; excludes the MP3D floor just below the level box);
     score  = number of UNKNOWN rays in the window whose 4 samples disagree on hit / no hit (= coloured cells of the variation map);
     pick   = max score; ties -> smaller row, then smaller column.
   The window is drawn as a box on the candidate RGB, GT, Generated 1-4 and the variation map; the crops are shown x3.

Output: experiments/cvpr_results/fig/fig4/fig4_v5/ (README.md documents every file)."""
import csv
import hashlib
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig4_select as FS  # noqa: E402
import fig4_v4_final3 as F3  # noqa: E402
import fig4_v4_sources as V4  # noqa: E402

plt = F3.plt
import matplotlib  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})

SRC = V4.OUT
OUT = FS.REPO + "experiments/cvpr_results/fig/fig4/fig4_v5/"
BYROW = SRC + "final3_by_row/"
ROWS = [("setA", "b", "outdoor_bannerman_s3_t0", "row1_bannerman", "Bannerman"),
        ("setB", "b", "outdoor_colosseum_s3_t0", "row2_colosseum", "Colosseum"),
        ("setB", "d", "indoor_QUCTc6BB5sX_L1_S34_t40", "row3_QUCTc6BB5sX_L1", "MP3D – Scene3")]
NOHIT = "#BFBFBF"                                   # v4: #D9D9D9
TINT, ALPHA = V4.TINT, V4.ALPHA                     # candidate view tint (unchanged): #D55E00 at 0.45
AGREE_ALPHA = 0.25
VAR = {"known": "#FFFFFF", 1: "#E78AC3", 2: "#C2187D", 3: "#6B0848"}
WIN_H, WIN_W = 21, 38                               # 1/3 of 64 x 114 (rounded)
ZOOM = 3
SIZES = {"": (342, 192), "_hires": (912, 512)}      # same pixel sizes as v4
DPI = 300
COMP_PW = 0.735                                     # panel width (in) in the composite drafts; box line widths of the single panels scale from it
META = {"pdf": {"CreationDate": None, "Creator": "EXP9 fig4_v5.py"}, "png": {"Software": "EXP9 fig4_v5.py"},
        "svg": {"Date": None, "Creator": "EXP9 fig4_v5.py"}}
COLS = ["Current view (RGB)", "Candidate view (RGB)", "GT surface depth", "Generated 1", "Generated 2", "Generated 3", "Generated 4",
        "Surface-hit variation"]


def on_white(hexcol, a):
    return matplotlib.colors.to_hex((1 - a) * np.ones(3) + a * V4.hexrgb(hexcol))


VAR["agree"] = on_white(TINT, AGREE_ALPHA)


def var_cmap():
    return ListedColormap([VAR["known"], VAR["agree"], VAR[1], VAR[2], VAR[3]])


def depth_cmap():
    c = matplotlib.colormaps["viridis_r"].copy()
    c.set_bad(NOHIT)
    return c


def frame(ax, lw=0.4, col="#888888"):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(lw)
        s.set_color(col)


# ---------------------------------------------------------------- zoom window rule
def roi_inside(r, z):
    """bool [64, 114]: the GT hit point of the scoring ray lies inside the scene ROI box (runtime frame)."""
    m = r["meta"]
    fac = FS.S_RT if m["domain"] == "indoor" else 1.0
    S = {"real_depth": np.nan_to_num(r["gt"]).reshape(-1) * fac, "R": z["cand_R"], "T": z["cand_T"]}
    lo, hi = FS.roi_box({"domain": m["domain"], "group": m["scene"]})
    P = FS.gt_hit_points(S)
    inb = ((P >= lo) & (P <= hi)).all(1).reshape(FS.GH, FS.GW)
    share = float(inb[r["gtv"] & r["unk"]].mean())
    assert abs(share - m["gt_hits_unknown_in_roi_share"]) < 2e-3, (m["case"], share, m["gt_hits_unknown_in_roi_share"])
    return inb


def pick_window(r, inb):
    dis = r["code"] > 0
    bad = r["gtv"] & r["unk"] & ~inb                                  # GT hit on an unknown ray outside the modelled region
    cand = []
    for y in range(FS.GH - WIN_H + 1):
        for x in range(FS.GW - WIN_W + 1):
            sl = (slice(y, y + WIN_H), slice(x, x + WIN_W))
            cand.append((int(dis[sl].sum()), int(bad[sl].sum()), y, x))
    valid = [c for c in cand if c[1] == 0]
    best = min(valid, key=lambda c: (-c[0], c[2], c[3]))
    best_any = min(cand, key=lambda c: (-c[0], c[2], c[3]))
    return best, best_any, len(valid), len(cand)


def window_stats(r, inb, y, x):
    sl = (slice(y, y + WIN_H), slice(x, x + WIN_W))
    unk, gtv, hv = r["unk"][sl], r["gtv"][sl], r["hypv"][:, sl[0], sl[1]]
    n = WIN_H * WIN_W
    return {"win_unknown_share": unk.mean(), "win_disagree_rays": int((r["code"][sl] > 0).sum()),
            "win_disagree_share_of_unknown": float((r["code"][sl] > 0).sum() / max(unk.sum(), 1)),
            "win_gt_hit_share": gtv.mean(), "win_gt_hits_on_unknown": int((gtv & unk).sum()),
            "win_gt_hits_on_unknown_in_roi_share": float(inb[sl][gtv & unk].mean()) if (gtv & unk).any() else float("nan"),
            **{f"win_gen{k + 1}_hit_share": float(hv[k].sum() / n) for k in range(FS.K)}}


# ---------------------------------------------------------------- drawing
def box(ax, y, x, s):
    for lw, col in ((1.3 * s, "black"), (0.55 * s, "white")):
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), WIN_W, WIN_H, fill=False, ec=col, lw=lw, zorder=5))


def zoom_frame(ax, s):
    frame(ax, lw=1.0 * s, col="black")


def draw_rgb(ax, img, unk=None, outline_col=None, lw=0.7):
    gh, gw = img.shape[0] // 4, img.shape[1] // 4
    ax.imshow(img, extent=(-0.5, gw - 0.5, gh - 0.5, -0.5), interpolation="antialiased", aspect="auto")
    if outline_col is not None and unk.any() and not unk.all():
        ax.contour(unk.astype(float), levels=[0.5], colors=outline_col, linewidths=lw)
    ax.set_xlim(-0.5, gw - 0.5)
    ax.set_ylim(gh - 0.5, -0.5)
    frame(ax)


def draw_depth(ax, dep, valid, vmin, vmax):
    im = ax.imshow(np.ma.masked_where(~valid, dep), cmap=depth_cmap(), vmin=vmin, vmax=vmax, interpolation="nearest", aspect="auto")
    frame(ax)
    return im


def draw_var(ax, code):
    ax.imshow(np.searchsorted([-2, -1, 1, 2, 3], code), cmap=var_cmap(), vmin=-0.5, vmax=4.5, interpolation="nearest", aspect="auto")
    frame(ax)


def panel_fns(r):
    """name -> (full-view draw fn, zoom-crop draw fn or None); every fn takes (ax, s) with s = line-width scale."""
    y, x = r["win"]
    sl = (slice(y, y + WIN_H), slice(x, x + WIN_W))
    psl = (slice(4 * y, 4 * (y + WIN_H)), slice(4 * x, 4 * (x + WIN_W)))
    tint = V4.tinted(r["cand_rgb"], r["unk"])[0]
    fns = {"1_current_view_rgb": (lambda ax, s: draw_rgb(ax, r["cur_rgb"]), None),
           "2_candidate_view_rgb": (lambda ax, s: draw_rgb(ax, tint, r["unk"], TINT, 0.7 * s),
                                    lambda ax, s: draw_rgb(ax, tint[psl], r["unk"][sl], TINT, 0.7 * s)),
           "3_gt_surface_depth": (lambda ax, s: draw_depth(ax, r["gt"], r["gtv"], r["vmin"], r["vmax"]),
                                  lambda ax, s: draw_depth(ax, r["gt"][sl], r["gtv"][sl], r["vmin"], r["vmax"]))}
    for k in range(FS.K):
        fns[f"{4 + k}_generated{k + 1}"] = (lambda ax, s, k=k: draw_depth(ax, r["hyp"][k], r["hypv"][k], r["vmin"], r["vmax"]),
                                            lambda ax, s, k=k: draw_depth(ax, r["hyp"][k][sl], r["hypv"][k][sl], r["vmin"], r["vmax"]))
    fns["8_surface_hit_variation"] = (lambda ax, s: draw_var(ax, r["code"]), lambda ax, s: draw_var(ax, r["code"][sl]))
    return fns


def save(path_noext, fn, size, exts=("png", "pdf")):
    fig = plt.figure(figsize=(size[0] / DPI, size[1] / DPI))
    ax = fig.add_axes([0, 0, 1, 1])
    fn(ax)
    for ext in exts:
        fig.savefig(f"{path_noext}.{ext}", dpi=DPI, metadata=META[ext])
    plt.close(fig)


def export_panels(r, d):
    y, x = r["win"]
    for sub in ("", "box/", "zoom/", "hires_912x512/", "hires_912x512/box/", "hires_912x512/zoom/"):
        os.makedirs(d + sub, exist_ok=True)
    for name, (full, crop) in panel_fns(r).items():
        for suf, size in SIZES.items():
            s = (size[0] / DPI) / COMP_PW
            root = d + ("hires_912x512/" if suf else "")
            save(root + name, lambda ax: full(ax, s), size)
            if crop is None:
                continue
            save(root + "box/" + name + "_box", lambda ax: (full(ax, s), box(ax, y, x, s)), size)
            save(root + "zoom/" + name.split("_", 1)[0] + "z_" + name.split("_", 1)[1] + "_zoom", lambda ax: (crop(ax, s), zoom_frame(ax, s)), size)
    for f in os.listdir(BYROW + r["byrow"]):
        if f.startswith("colorbar_depth"):
            shutil.copy2(BYROW + r["byrow"] + "/" + f, d + f)


# ---------------------------------------------------------------- legend
def legend_items(with_zoom=True):
    h = [Patch(fc=TINT, alpha=ALPHA, ec=TINT, lw=0.7), Patch(fc="white", ec="#555555", lw=0.5), Patch(fc=NOHIT, ec="#555555", lw=0.5)]
    l = ["Unknown rays (generated by the model)", "Known rays (all generations = partial map)", "No surface within sensor range / no predicted hit"]
    h2 = [Patch(fc=VAR["agree"], ec="#555555", lw=0.5), Patch(fc=VAR[1], ec="#555555", lw=0.5), Patch(fc=VAR[2], ec="#555555", lw=0.5),
          Patch(fc=VAR[3], ec="#555555", lw=0.5), Patch(fc="none", ec="black", lw=1.0)]
    l2 = ["unknown, all 4 agree", "1 of 4 hit", "2 of 4 hit", "3 of 4 hit", "zoomed region (×3)"]
    if not with_zoom:
        h2, l2 = h2[:-1], l2[:-1]
    return h, l, h2, l2


def draw_legend(fig, y1, y2, fs, with_zoom=True):
    h, l, h2, l2 = legend_items(with_zoom)
    kw = dict(loc="center", frameon=False, fontsize=fs, handlelength=1.5, handleheight=0.9, columnspacing=1.6, handletextpad=0.45, borderaxespad=0.0)
    fig.legend(h, l, ncol=3, bbox_to_anchor=(0.5, y1), **kw)
    lead = Patch(fc="none", ec="none")                                 # text-only first entry: the line's title
    lg = fig.legend([lead] + h2, ["Surface-hit variation:"] + l2, ncol=len(h2) + 1, bbox_to_anchor=(0.5, y2), **kw)
    lg.legend_handles[0].set_visible(False) if hasattr(lg, "legend_handles") else None


def legend_files(d):
    os.makedirs(d, exist_ok=True)
    for name, w, hgt, wz in (("legend_two_lines", 6.875, 0.34, True), ("legend_two_lines_nozoom", 6.875, 0.34, False)):
        fig = plt.figure(figsize=(w, hgt))
        draw_legend(fig, 0.72, 0.25, 7.0, wz)
        for ext in ("pdf", "png", "svg"):
            fig.savefig(d + f"{name}.{ext}", dpi=600, metadata=META[ext])
        plt.close(fig)
    h, l, h2, l2 = legend_items()
    for i, (hh, ll) in enumerate(list(zip(h, l)) + list(zip(h2, l2))):
        fig = plt.figure(figsize=(2.6, 0.18))
        fig.legend([hh], [ll], loc="center left", frameon=False, fontsize=7.0, handlelength=1.5, handleheight=0.9, handletextpad=0.45,
                   borderaxespad=0.0, bbox_to_anchor=(0.0, 0.5))
        for ext in ("pdf", "png", "svg"):
            fig.savefig(d + f"item{i + 1}_{ll.split(' (')[0].replace(' ', '_').replace(',', '').replace('/', '')}.{ext}", dpi=600,
                        metadata=META[ext], bbox_inches="tight", pad_inches=0.01)
        plt.close(fig)


# ---------------------------------------------------------------- composites
def composite(rows, path_noext, with_zoom):
    FIG_W, LAB, GAP, GAP_P, CB_W, CB_GAP = 6.875, 0.17, 0.028, 0.06, 0.055, 0.04
    CB_BAND = CB_W + 0.30                                            # colour bar + tick labels + unit label
    pw = (FIG_W - LAB - 5 * GAP - 2 * GAP_P - CB_GAP - CB_BAND - 0.01) / 8
    ph = pw * FS.GH / FS.GW
    HEAD, ZGAP, RGAP, LEG = 0.16, 0.035, 0.075, 0.36
    unit_h = ph + (ZGAP + ph if with_zoom else 0)
    fig_h = HEAD + len(rows) * unit_h + (len(rows) - 1) * RGAP + LEG
    fig = plt.figure(figsize=(FIG_W, fig_h))
    fx, fy = (lambda v: v / FIG_W), (lambda v: v / fig_h)
    xs = [LAB, LAB + pw + GAP_P] + [LAB + 2 * pw + 2 * GAP_P + j * (pw + GAP) for j in range(5)]
    x_cb = xs[6] + pw + CB_GAP
    xs.append(x_cb + CB_BAND)
    for j, c in enumerate(COLS):
        fig.text(fx(xs[j] + 0.5 * pw), fy(fig_h - HEAD + 0.035), c, ha="center", va="bottom", fontsize=6.6)
    s = pw / COMP_PW
    for i, r in enumerate(rows):
        y_top = fig_h - HEAD - i * (unit_h + RGAP)
        y0 = y_top - ph
        fns = panel_fns(r)
        y, x = r["win"]
        lab = r["label"] if with_zoom else r["label"].replace(" \u2013 ", "\n")      # no-zoom rows are short: MP3D label on two lines
        fig.text(fx(LAB - 0.075), fy(y_top - 0.5 * unit_h), lab, rotation=90, ha="center", va="center", fontsize=7.0 if with_zoom else 6.6,
                 linespacing=1.0)
        for j, (name, (full, crop)) in enumerate(fns.items()):
            ax = fig.add_axes([fx(xs[j]), fy(y0), fx(pw), fy(ph)])
            out = full(ax, s)
            if with_zoom and crop is not None:
                box(ax, y, x, s)
            if name.startswith("3_"):
                im = out
            if with_zoom and crop is not None:
                axz = fig.add_axes([fx(xs[j]), fy(y0 - ZGAP - ph), fx(pw), fy(ph)])
                crop(axz, s)
                zoom_frame(axz, s)
        cax = fig.add_axes([fx(x_cb), fy(y0), fx(CB_W), fy(ph)])
        cb = fig.colorbar(im, cax=cax)
        cb.outline.set_linewidth(0.4)
        step = 10.0 if r["meta"]["domain"] == "outdoor" else 1.0
        lo = np.ceil(r["vmin"] / step - 1e-9) * step
        ticks = np.arange(lo, r["vmax"] + 1e-9, step * (2 if r["meta"]["domain"] == "outdoor" else 2))
        cb.set_ticks(ticks)
        cb.ax.set_yticklabels([str(int(round(t))) for t in ticks])
        cb.ax.tick_params(labelsize=6.0, length=1.5, width=0.4, pad=1)
        unit = "scene units" if r["meta"]["depth_unit"] == "scene units" else "m"
        cb.set_label(f"depth ({unit})" if with_zoom else f"depth\n({unit})", fontsize=6.0 if with_zoom else 5.6, labelpad=1.5, linespacing=0.95)
        if with_zoom:
            yz = y0 - ZGAP - ph
            fig.text(fx(xs[0] + 0.5 * pw), fy(yz + 0.5 * ph), f"Zoom-in (×{ZOOM})\nof the boxed region\n→", ha="center", va="center",
                     fontsize=6.6, linespacing=1.15)
    draw_legend(fig, fy(LEG - 0.11), fy(LEG - 0.27), 7.0, with_zoom)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path_noext}.{ext}", dpi=300, metadata=META[ext])
    plt.close(fig)
    return fig_h


def sha256sums(root):
    lines = []
    for dp, _, fs in sorted(os.walk(root)):
        for f in sorted(fs):
            p = os.path.join(dp, f)
            if f == "SHA256SUMS":
                continue
            lines.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, root)}")
    open(root + "SHA256SUMS", "w").write("\n".join(lines) + "\n")
    return len(lines)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, man = [], []
    for sname, tag, case, byrow, label in ROWS:
        r = F3.load_row(sname, tag, case)
        z = np.load(r["npz"])
        inb = roi_inside(r, z)
        best, best_any, n_valid, n_all = pick_window(r, inb)
        r.update({"win": (best[2], best[3]), "label": label, "byrow": byrow})
        st = window_stats(r, inb, *r["win"])
        st_any = window_stats(r, inb, best_any[2], best_any[3])
        man.append({"row": byrow, "case": case, "label": label, "win_row0": best[2], "win_col0": best[3], "win_h": WIN_H, "win_w": WIN_W,
                    "win_px_256x456": f"rows {4 * best[2]}-{4 * (best[2] + WIN_H)}, cols {4 * best[3]}-{4 * (best[3] + WIN_W)}",
                    "n_windows": n_all, "n_valid_windows": n_valid, **{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in st.items()},
                    "unconstrained_best_row0": best_any[2], "unconstrained_best_col0": best_any[3], "unconstrained_best_disagree_rays": best_any[0],
                    "unconstrained_best_gt_hits_outside_roi": best_any[1],
                    "unconstrained_best_gt_hits_on_unknown_in_roi_share": f"{st_any['win_gt_hits_on_unknown_in_roi_share']:.4f}",
                    "row_flip_share_on_unknown": f"{r['dis_share']:.4f}", "known_share": f"{r['meta']['known_share']:.4f}",
                    "vmin": r["vmin"], "vmax": r["vmax"], "depth_unit": r["meta"]["depth_unit"], "source_npz": os.path.relpath(r["npz"], FS.REPO)})
        rows.append(r)
        export_panels(r, OUT + f"panels/{byrow}/")
    legend_files(OUT + "legend/")
    h1 = composite(rows, OUT + "fig4_v5_zoom", True)
    h2 = composite(rows, OUT + "fig4_v5_nozoom", False)
    with open(OUT + "zoom_windows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0].keys()))
        w.writeheader()
        w.writerows(man)
    json.dump({"nohit": NOHIT, "tint": TINT, "tint_alpha": ALPHA, "variation": {str(k): v for k, v in VAR.items()}, "window_cells": [WIN_H, WIN_W],
               "zoom": ZOOM, "composite_panel_width_in": COMP_PW}, open(OUT + "style.json", "w"), indent=1)
    for m in man:
        print(m["row"], "window (row0, col0)", (m["win_row0"], m["win_col0"]), "disagree", m["win_disagree_rays"], "valid", m["n_valid_windows"], "/",
              m["n_windows"], "| unconstrained", (m["unconstrained_best_row0"], m["unconstrained_best_col0"]), m["unconstrained_best_disagree_rays"],
              "outside-ROI GT hits", m["unconstrained_best_gt_hits_outside_roi"])
    print(f"composites: zoom 6.875 x {h1:.2f} in, nozoom 6.875 x {h2:.2f} in")


if __name__ == "__main__":
    main()
