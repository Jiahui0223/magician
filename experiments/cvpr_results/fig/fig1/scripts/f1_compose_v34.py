"""Fig. 1 (teaser) v3.4 = v3.3 with
  * 4 colours for the first-observation skin (default bins 0-2 | 3-7 | 8-12 | 13-100: 44 / 22 / 22 / 12 % of the visible ROI surface;
    --bins 0 21 51 71 101 gives the 0-20 | 21-50 | 51-70 | 71-100 split, where the first bin holds 98.4 % of the surface);
  * DSLR-style camera models rendered with PyTorch3D (f1_render_cams.py: Phong shading, specular) as an RGBA layer, in the main view
    and in the close-up;
  * dashed view frustums of the 4 candidates in the close-up with a light fill (overlapping views read darker); chosen = gold.
The path band, the right panel and the layout are unchanged (v2.2 / v3.3). CPU only.
Output: experiments/cvpr_results/fig/fig1/layout/fig1_teaser_<tag>.{png,pdf,json}"""
import argparse, json, os
import numpy as np
import f1_compose_v21 as C
import f1_compose_v33 as V
from matplotlib.colors import to_rgb
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Polygon, FancyBboxPatch
import matplotlib.patheffects as pe

plt = C.plt
PAL4 = [to_rgb(c) for c in ("#3B6FE0", "#22B573", "#F5B700", "#E4572E")]


def skin4(rgb, hit, tf, roi, edges, alpha=0.78):
    f = rgb.astype(np.float32) / 255
    lum = (f @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    b = np.clip(np.searchsorted(edges, tf, side="right") - 1, 0, len(edges) - 2)
    tint = np.asarray(PAL4, np.float32)[b]
    col = np.clip((1 - alpha) * f + alpha * tint * (0.50 + 0.70 * lum), 0, 1)
    ghost = 0.80 + 0.15 * lum * np.ones(3, np.float32)
    faded = 0.60 * f + 0.40
    out = np.where((roi & (tf >= 0))[..., None], col, np.where(roi[..., None], ghost, faded))
    return np.where(hit[..., None], out, 1.0)


def layer(ax, rgba, zorder):
    h, w = rgba.shape[:2]
    ax.imshow(np.clip(rgba, 0, 1), extent=(0, w, h, 0), interpolation="lanczos", zorder=zorder)


def left_panel(fig, a, z, ins, skin, cams_main, cams_ins, shown, rank, pick, edges):
    H, W = z["rgb"].shape[:2]
    img = C.down(skin4(skin["rgb_ss"], skin["hit_ss"], skin["tfirst_ss"], skin["roi_ss"], edges), int(skin["ss"]))
    ax = C.ax_in(fig, 0, 0, C.LEFT_W, C.FIG_H)
    ax.imshow(img, extent=(0, W, H, 0), interpolation="lanczos")
    C.draw_band(ax, z["smooth_xy"], z["smooth_t"], lw=1.5)
    layer(ax, cams_main["rgba"], 6)
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    cur = z["cand_cur_xy"][0]
    ax.add_patch(Circle(cur, radius=W * 0.009, fc="none", ec=C.GOLD, lw=1.3, zorder=9))
    gc = V.G(z, "glyph_cand_")
    pts = np.concatenate([gc["xy"][m].reshape(-1, 2) for m in shown] + [cur[None]])
    lo_, hi_ = pts.min(0) - W * 0.015, pts.max(0) + W * 0.015
    box = np.array([[lo_[0], lo_[1]], [hi_[0], lo_[1]], [hi_[0], hi_[1]], [lo_[0], hi_[1]]])
    HALO = [pe.withStroke(linewidth=1.6, foreground=(1, 1, 1, 0.85))] if a.halo else None    # v3.5: readable on textured backgrounds
    ax.add_patch(Polygon(box, closed=True, fc="none", ec=(0.36, 0.38, 0.44, 0.75), lw=0.55, ls=(0, (2.5, 1.5)), zorder=8, path_effects=HALO))
    # close-up
    iw = a.inset_w
    ih = iw * ins["rgb_ss"].shape[0] / ins["rgb_ss"].shape[1]
    ix, iy = a.inset_xy
    ia = C.ax_in(fig, ix, iy, iw, ih)
    iimg = C.down(skin4(ins["rgb_ss"], ins["hit_ss"], ins["tfirst_ss"], ins["roi_ss"], edges), int(ins["ss"]))
    hI, wI = iimg.shape[:2]
    ia.imshow(iimg, extent=(0, wI, hI, 0), interpolation="lanczos")
    keep = ins["smooth_t"] <= int(ins["step"]) + 1e-6
    C.draw_band(ia, ins["smooth_xy"][keep], ins["smooth_t"][keep], lw=1.8)
    q = ins["cand_xy"]                                                   # frustums (apex = camera centre), far ones first
    for m in sorted(shown, key=lambda m: (m == pick, -float(q[m][1:].mean(0)[1]))):
        col = C.GOLD if m == pick else "#4A5059"
        p = q[m][:1] + (q[m] - q[m][:1]) * a.frus                      # frustum depth relative to the rendered one
        ia.add_patch(Polygon(p[1:], closed=True, fc=(*to_rgb(col), 0.22 if m == pick else 0.10), ec="none", zorder=6))
        ia.add_collection(LineCollection([[p[0], p[i]] for i in range(1, 5)] + [[p[i], p[i % 4 + 1]] for i in range(1, 5)],
                                         colors=col, linewidths=0.75 if m == pick else 0.45, linestyles=(0, (2.2, 1.6)), zorder=6.5))
    layer(ia, cams_ins["rgba"], 7)
    ia.set_xlim(0, wI); ia.set_ylim(hI, 0)
    C.frame(ia, "#5B6270", 0.6)
    gi = V.G(ins, "glyph_")
    order = sorted(shown, key=lambda m: rank[m])
    ctr = []
    for m in order:
        pp = gi["xy"][m][gi["vis"][m]].reshape(-1, 2)
        ctr.append(np.array([pp[:, 0].max() + wI * 0.015, pp[:, 1].min() - hI * 0.02]))
    bp = C.place_badges(np.array(ctr), None, wI * 0.055)
    bp[:, 0] = np.clip(bp[:, 0], wI * 0.03, wI * 0.97); bp[:, 1] = np.clip(bp[:, 1], hI * 0.08, hI * 0.92)
    for m, b in zip(order, bp):
        C.badge(ia, b[0], b[1], rank[m], m == pick, size=4.6, zorder=30)
    ia.text(0.985, 0.035, f"Step {int(ins['step'])}: candidate views", transform=ia.transAxes, fontsize=5.3, color=C.GOLD_D, fontweight="bold",
            ha="right", va="bottom", zorder=40, bbox=dict(boxstyle="round,pad=0.15,rounding_size=0.2", fc=(1, 1, 1, 0.88), ec="none"))
    to_fig = lambda p: (p[0] / W * C.LEFT_W, p[1] / H * C.FIG_H)  # noqa: E731
    links = ((box[0], ix + iw, iy), (box[3], ix + iw, iy + ih)) if a.link_side == "left" else ((box[0], ix, iy + ih), (box[1], ix + iw, iy + ih))
    for (bxp, cx, cy) in links:                                          # inset left of the box (v3.4) or above it (v3.5)
        bx_, by_ = to_fig(bxp)
        fig.add_artist(plt.Line2D([cx / C.FIG_W, bx_ / C.FIG_W], [1 - cy / C.FIG_H, 1 - by_ / C.FIG_H], color=(0.36, 0.38, 0.44, 0.7),
                                  lw=0.5, ls=(0, (2.5, 1.5)), zorder=25, path_effects=HALO if a.halo_links else None))
    # legends: path gradient + 4 skin bins (equal blocks, range labels)
    bw, bh = a.legend_w, 0.055
    bx, by = (C.LEFT_W - bw - 0.05, C.FIG_H - 0.17) if a.legend_xy is None else tuple(a.legend_xy)
    if a.legend_box:                                                     # v3.5: white card behind the legends (scene fills the frame)
        x0, y0, x1, y1 = bx - 0.05, by - 0.36, bx + bw + 0.05, by + bh + 0.115
        ax.add_patch(FancyBboxPatch((x0 / C.LEFT_W * W, y0 / C.FIG_H * H), (x1 - x0) / C.LEFT_W * W, (y1 - y0) / C.FIG_H * H,
                                    boxstyle=f"round,pad=0,rounding_size={0.04 / C.FIG_H * H:.1f}", fc=(1, 1, 1, 0.88), ec=(0.36, 0.38, 0.44, 0.35), lw=0.4, zorder=40))
    pb = C.ax_in(fig, bx, by - 0.24, bw, 0.035)
    pb.imshow(C.TRAJ(np.linspace(0, 1, 256))[None], aspect="auto"); pb.set_xticks([]); pb.set_yticks([])
    for sp in pb.spines.values():
        sp.set_visible(False)
    C.txt(fig, bx, by - 0.26, "Path, step 0", fontsize=4.8, color=C.INK, ha="left", va="bottom")
    C.txt(fig, bx + bw, by - 0.26, "100", fontsize=4.8, color=C.INK, ha="right", va="bottom")
    nb = len(edges) - 1
    for i in range(nb):
        r = C.ax_in(fig, bx + i * bw / nb, by, bw / nb, bh)
        r.imshow(np.array(PAL4[i])[None, None], aspect="auto"); r.set_xticks([]); r.set_yticks([])
        for sp in r.spines.values():
            sp.set_color("white"); sp.set_linewidth(0.5)
        lab = f"{edges[i]}–{min(edges[i + 1] - 1, 100)}"
        C.txt(fig, bx + (i + 0.5) * bw / nb, by + bh + 0.02, lab, fontsize=4.8, color=C.INK, ha="center", va="top")
    C.txt(fig, bx, by - 0.025, "Surface first seen at step", fontsize=4.8, color=C.INK, ha="left", va="bottom")
    curve = skin["curve"]
    return {"bins": [int(e) for e in edges], "bin_area_share": [round(float(curve[a_:b_].sum()), 3) for a_, b_ in zip(edges[:-1], edges[1:])]}, to_fig(cur)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", default="redeemer_s3_v33_az128")
    ap.add_argument("--inset", default="redeemer_s3_v33_az128_t2_v34")
    ap.add_argument("--cams_main", default="redeemer_s3_v33_az128_main_v34")
    ap.add_argument("--cams_inset", default="redeemer_s3_v33_az128_inset_t2_v34")
    ap.add_argument("--bins", type=int, nargs="+", default=[0, 3, 8, 13, 101])
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--inset_w", type=float, default=1.42)
    ap.add_argument("--frus", type=float, default=0.62, help="close-up frustum depth relative to the rendered one (2.6 x 3.58 units)")
    ap.add_argument("--tag", default="v34")
    ap.add_argument("--case", default="redeemer_s3", help="v3.5: episode <scene>_s<k> (skin + step files)")
    ap.add_argument("--inset_xy", type=float, nargs=2, default=[0.06, 0.06], help="close-up position (inches from the top left)")
    ap.add_argument("--legend_xy", type=float, nargs=2, default=None, help="legend position (inches); default bottom right")
    ap.add_argument("--legend_w", type=float, default=0.86, help="legend width (inches)")
    ap.add_argument("--legend_box", type=int, default=0, help="1 = white card behind the legends")
    ap.add_argument("--halo", type=int, default=0, help="1 = white halo on the zoom box")
    ap.add_argument("--halo_links", type=int, default=0, help="1 = white halo on the zoom-box connectors too")
    ap.add_argument("--link_side", default="left", choices=("left", "above"), help="where the close-up sits relative to the zoom box")
    ap.add_argument("--link_route", default="up", choices=("up", "right"), help="gold link from the decision camera to the right panel")
    a = ap.parse_args()
    edges = np.array(a.bins)
    W1 = C.W1
    z = np.load(os.path.join(W1, "left", a.left + ".npz"))
    ins = np.load(os.path.join(W1, "inset", a.inset + ".npz"))
    skin = np.load(os.path.join(W1, "skin", f"{a.case}_V3-T0-D1_v3.npz"))
    cm = np.load(os.path.join(W1, "cams", a.cams_main + ".npz"))
    ci = np.load(os.path.join(W1, "cams", a.cams_inset + ".npz"))
    zs = np.load(os.path.join(W1, "step", f"{a.case}_t{a.step}.npz"))
    pick = int(zs["pick"])
    shown = [int(m) for m in np.argsort(-zs["scores"])[:4]]
    rank = {m: i + 1 for i, m in enumerate(shown)}
    fig = plt.figure(figsize=(C.FIG_W, C.FIG_H))
    fig.patch.set_facecolor("white")
    li, cam_in = left_panel(fig, a, z, ins, skin, cm, ci, shown, rank, pick, edges)
    ri, anchor = C.right_panel(fig, zs, shown, rank, pick, gt=True)
    yb, xv = 0.035, C.RIGHT_X - 0.03
    if a.link_route == "up":                                             # v3.4: up to the top margin, then right
        xs_ = [cam_in[0], cam_in[0], xv, xv, anchor["x"] - 0.03]
        ys_ = [cam_in[1] - 0.06, yb, yb, anchor["y"], anchor["y"]]
    else:                                                                # v3.5: right from the camera, then up / down in the gap
        xs_ = [cam_in[0] + 0.06, xv, xv, anchor["x"] - 0.03]
        ys_ = [cam_in[1], cam_in[1], anchor["y"], anchor["y"]]
    fig.add_artist(plt.Line2D([v / C.FIG_W for v in xs_], [1 - v / C.FIG_H for v in ys_], color=C.GOLD, lw=0.9, solid_joinstyle="round", zorder=30))
    fig.add_artist(plt.Line2D([(anchor["x"] - 0.028) / C.FIG_W], [1 - anchor["y"] / C.FIG_H], color=C.GOLD, marker=">", ms=3.4, mew=0, ls="none", zorder=31))
    base = os.path.join(C.OUT, f"fig1_teaser_{a.tag}")
    fig.savefig(base + ".pdf", dpi=600)
    fig.savefig(base + ".png", dpi=600)
    plt.close(fig)
    json.dump({"variant": a.tag, "inputs": vars(a), "pick": pick, "shown_by_rank": shown, "left_info": li, "right": ri}, open(base + ".json", "w"), indent=1)
    print(base, json.dumps(li))


if __name__ == "__main__":
    main()
