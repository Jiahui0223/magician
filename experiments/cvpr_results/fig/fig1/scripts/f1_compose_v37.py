"""Fig. 1 (teaser) v3.7 = v3.5 Alhambra s1 (layout, translucent label boxes, legend card, high-contrast 4-colour skin) with
(user, 2026-11-14, after rejecting the v3.6 look):
  * the PATH gradient re-coloured to the skin colours (f1_palette.traj_cmap: blue / green / yellow / orange-red at the middle step of
    the bins 0-20 | 21-50 | 51-70 | 71-100, smooth in between); the main-view camera bodies use the same gradient
    (f1_render_cams --palette pal4); the skin itself keeps the v3.5 colours;
  * reading-order labels in the v3.5 typography (no dark pills): 'Step 1: candidate views' in the close-up (gold text on the translucent
    box, as v3.5's 'Step 6: candidate views'), 'Step 2:' / 'Step 3:' / 'Step 4:' as gold prefixes of the right-panel headers;
  * --chart area: optional small cumulative chart (no text) on the step axis of the path legend: stacked area of the visible ROI surface
    seen so far, one colour per bin. Default: none (= v3.5 legend).
CPU only. Output: experiments/cvpr_results/fig/fig1/layout/fig1_teaser_<tag>.{png,pdf,json}"""
import argparse, json, os
import numpy as np
import f1_compose_v21 as C
import f1_compose_v33 as V
import f1_palette as FP
from f1_compose_v34 import skin4, layer
from matplotlib.colors import to_rgb
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Polygon, Rectangle, FancyBboxPatch
import matplotlib.patheffects as pe

C.TRAJ = FP.traj_cmap()                                                 # draw_band / legend use the matched path gradient
PAL4 = FP.pal4_rgb()
plt = C.plt
INK, MUTED, GOLD, GOLD_D = C.INK, C.MUTED, C.GOLD, C.GOLD_D


def line(fig, x, y, segs, ha="left", va="baseline", zorder=45):
    """one text line made of segments [(text, colour, weight, size)] starting (ha=left) or ending (ha=right) at (x, y) inches.
    Returns the right end in inches."""
    r = fig.canvas.get_renderer()
    arts, cur = [], x
    for s, col, wt, fs in segs:
        t = C.txt(fig, cur, y, s, fontsize=fs, color=col, fontweight=wt, ha="left", va=va, zorder=zorder)
        cur = cur + t.get_window_extent(r).width / fig.dpi
        arts.append(t)
    if ha == "right":
        dx = (x - cur) / C.FIG_W
        for t in arts:
            t.set_x(t.get_position()[0] + dx)
        return x
    return cur


def left_panel(fig, a, z, ins, skin, cams_main, cams_ins, shown, rank, pick, edges):
    H, W = z["rgb"].shape[:2]
    img = C.down(skin4(skin["rgb_ss"], skin["hit_ss"], skin["tfirst_ss"], skin["roi_ss"], edges), int(skin["ss"]))
    ax = C.ax_in(fig, 0, 0, C.LEFT_W, C.FIG_H)
    ax.imshow(img, extent=(0, W, H, 0), interpolation="lanczos")
    C.draw_band(ax, z["smooth_xy"], z["smooth_t"], lw=1.5)
    layer(ax, cams_main["rgba"], 6)
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    cur = z["cand_cur_xy"][0]
    ax.add_patch(Circle(cur, radius=W * 0.009, fc="none", ec=GOLD, lw=1.3, zorder=9))
    gc = V.G(z, "glyph_cand_")
    pts = np.concatenate([gc["xy"][m].reshape(-1, 2) for m in shown] + [cur[None]])
    lo_, hi_ = pts.min(0) - W * 0.015, pts.max(0) + W * 0.015
    box = np.array([[lo_[0], lo_[1]], [hi_[0], lo_[1]], [hi_[0], hi_[1]], [lo_[0], hi_[1]]])
    HALO = [pe.withStroke(linewidth=1.6, foreground=(1, 1, 1, 0.85))]
    ax.add_patch(Polygon(box, closed=True, fc="none", ec=(0.36, 0.38, 0.44, 0.75), lw=0.55, ls=(0, (2.5, 1.5)), zorder=8, path_effects=HALO))
    # close-up = Step 1
    iw = a.inset_w
    ih = iw * ins["rgb_ss"].shape[0] / ins["rgb_ss"].shape[1]
    ix, iy = a.inset_xy
    ia = C.ax_in(fig, ix, iy, iw, ih)
    iimg = C.down(skin4(ins["rgb_ss"], ins["hit_ss"], ins["tfirst_ss"], ins["roi_ss"], edges), int(ins["ss"]))
    hI, wI = iimg.shape[:2]
    ia.imshow(iimg, extent=(0, wI, hI, 0), interpolation="lanczos")
    keep = ins["smooth_t"] <= int(ins["step"]) + 1e-6
    C.draw_band(ia, ins["smooth_xy"][keep], ins["smooth_t"][keep], lw=1.8)
    q = ins["cand_xy"]
    for m in sorted(shown, key=lambda m: (m == pick, -float(q[m][1:].mean(0)[1]))):
        col = GOLD if m == pick else "#4A5059"
        p = q[m][:1] + (q[m] - q[m][:1]) * a.frus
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
    ia.text(0.985, 0.035, "Step 1: candidate views", transform=ia.transAxes, fontsize=5.3, color=GOLD_D, fontweight="bold",
            ha="right", va="bottom", zorder=40, bbox=dict(boxstyle="round,pad=0.15,rounding_size=0.2", fc=(1, 1, 1, 0.88), ec="none"))
    to_fig = lambda p: (p[0] / W * C.LEFT_W, p[1] / H * C.FIG_H)  # noqa: E731
    for (bxp, cx, cy) in ((box[0], ix + iw, iy), (box[3], ix + iw, iy + ih)):
        bx_, by_ = to_fig(bxp)
        fig.add_artist(plt.Line2D([cx / C.FIG_W, bx_ / C.FIG_W], [1 - cy / C.FIG_H, 1 - by_ / C.FIG_H], color=(0.36, 0.38, 0.44, 0.7),
                                  lw=0.5, ls=(0, (2.5, 1.5)), zorder=25))
    # legend card (v3.5): path gradient + 4 equal skin blocks with range labels; optional small cumulative chart on the path axis
    bw, bh = a.legend_w, 0.055
    bx, by = a.legend_xy
    ch_ = {"area": 0.20, "auc": 0.15, "stack": 0.15}.get(a.chart, 0.0)
    up = 0.15 if a.chart in ("auc", "stack") else 0.0                              # v3.9: path legend moves up to make room for the AUC chart
    x0, y0, x1, y1 = bx - 0.05, by - 0.36 - ch_, bx + bw + 0.05, by + bh + 0.115
    if a.card:                                                           # v3.5 / v3.7: translucent white card
        ax.add_patch(FancyBboxPatch((x0 / C.LEFT_W * W, y0 / C.FIG_H * H), (x1 - x0) / C.LEFT_W * W, (y1 - y0) / C.FIG_H * H,
                                    boxstyle=f"round,pad=0,rounding_size={0.04 / C.FIG_H * H:.1f}", fc=(1, 1, 1, 0.88), ec=(0.36, 0.38, 0.44, 0.35), lw=0.4, zorder=40))
    # v3.8 (no card): text straight on the image, thin white outline for legibility
    LT = dict(path_effects=[pe.withStroke(linewidth=0.8, foreground=(1, 1, 1, 0.85))]) if not a.card else {}
    curve = np.asarray(skin["curve"], np.float64)
    cum = np.cumsum(curve)
    if a.chart in ("auc", "stack"):                                      # v3.9: coverage curve on the step axis, no background, white outlines
        HL = [pe.withStroke(linewidth=1.4, foreground=(1, 1, 1, 0.9))]
        cax = C.ax_in(fig, bx, by - 0.32, bw, 0.21)
        cax.set_xlim(0, 100); cax.set_ylim(0, 1.0); cax.axis("off"); cax.patch.set_alpha(0)
        t = np.arange(101)
        for i in range(len(edges) - 1):
            s0, s1 = int(edges[i]), int(min(edges[i + 1] - 1, 100))
            if a.chart == "auc":                                         # vertical slice: area under the curve over the bin's steps
                e = min(s1 + 1, 100)
                v = [(s0, 0.0)] + [(k, cum[k]) for k in range(s0, e + 1)] + [(e, 0.0)]
            else:                                                        # horizontal layer: surface first seen in the bin, kept afterwards
                lo = cum[s0 - 1] if s0 > 0 else 0.0
                k0 = max(s0 - 1, 0)
                v = [(k, max(cum[min(k, s1)], lo)) for k in range(k0, 101)] + [(100, lo), (k0, lo)]
            cax.add_patch(Polygon(v, closed=True, fc=PAL4[i], ec="white", lw=0.45, alpha=0.92, zorder=2))
        cax.plot(t, cum, color=INK, lw=0.55, zorder=4, path_effects=HL)
        cax.plot([0, 100], [0, 0], color=INK, lw=0.45, zorder=4, path_effects=HL)
    if a.chart == "area":                                                # x = step (same axis as the path bar below), no text
        cax = C.ax_in(fig, bx, by - 0.36 - ch_ + 0.045, bw, ch_ - 0.02)
        cax.set_xlim(0, 100); cax.set_ylim(0, 1.0); cax.axis("off")
        cax.axhline(1.0, color=(0.36, 0.38, 0.44), lw=0.35, ls=(0, (1.5, 1.2)), alpha=0.7)
        t = np.arange(101)
        for i in range(len(edges) - 1):
            s0, s1 = int(edges[i]), int(min(edges[i + 1] - 1, 100))
            lo = cum[s0 - 1] if s0 > 0 else 0.0
            m = t >= s0
            up = np.where(t <= s1, cum, cum[s1])
            tt = np.append(np.repeat(t[m], 2)[1:], 100.0); uu = np.append(np.repeat(up[m], 2)[:-1], up[m][-1])
            cax.fill_between(tt, lo, uu, color=PAL4[i], lw=0, alpha=0.95)
        st = np.repeat(np.arange(101), 2)[1:]; sc = np.repeat(cum, 2)[:-1]
        cax.plot(np.append(st, 100), np.append(sc, cum[-1]), color=INK, lw=0.45)
        cax.axhline(0.0, color=(0.36, 0.38, 0.44), lw=0.4)
    pb = C.ax_in(fig, bx, by - 0.24 - up, bw, 0.035)
    pb.imshow(C.TRAJ(np.linspace(0, 1, 256))[None], aspect="auto"); pb.set_xticks([]); pb.set_yticks([])
    for sp in pb.spines.values():
        sp.set_visible(False)
    C.txt(fig, bx, by - 0.26 - up, "Path, step 0", fontsize=4.8, color=INK, ha="left", va="bottom", **LT)
    C.txt(fig, bx + bw, by - 0.26 - up, "100", fontsize=4.8, color=INK, ha="right", va="bottom", **LT)
    nb = len(edges) - 1
    for i in range(nb):
        r_ = C.ax_in(fig, bx + i * bw / nb, by, bw / nb, bh)
        r_.imshow(np.array(PAL4[i])[None, None], aspect="auto"); r_.set_xticks([]); r_.set_yticks([])
        for sp in r_.spines.values():
            sp.set_color("white"); sp.set_linewidth(0.5)
        C.txt(fig, bx + (i + 0.5) * bw / nb, by + bh + 0.02, f"{edges[i]}–{min(edges[i + 1] - 1, 100)}", fontsize=4.8, color=INK, ha="center", va="top", **LT)
    C.txt(fig, bx, by - 0.025, "Surface first seen at step", fontsize=4.8, color=INK, ha="left", va="bottom", **LT)
    info = {"auc_slice_by_bin": [round(float(np.trapz(cum[int(e0):int(min(e1, 100)) + 1], dx=1) / 100), 4) for e0, e1 in zip(edges[:-1], edges[1:])],
            "auc_layer_by_bin": [round(float(curve[int(e0):int(e1)] @ (100 - np.arange(int(e0), int(min(e1, 101))))) / 100, 4) for e0, e1 in zip(edges[:-1], edges[1:])],
            "bins": [int(e) for e in edges], "bin_area_share": [round(float(curve[a_:b_].sum()), 3) for a_, b_ in zip(edges[:-1], edges[1:])],
            "path_colours": FP.PAL4_HEX}
    return info, to_fig(cur)


def right_panel(fig, z, shown, rank, pick):
    """v2.2 / v3.5 right panel; headers prefixed with 'Step 2:' / 'Step 3:' / 'Step 4:' (gold, same weight as the header)."""
    scores = z["scores"]
    order = sorted(shown, key=lambda m: rank[m])
    hdr, colg = 0.25, 0.05
    bw_ = (C.RIGHT_W - colg - 0.02) / 2
    tg = 0.012
    tw = (bw_ - tg) / 2
    th = tw * 256 / 456
    bh_ = 2 * th + tg
    barg, barh, rowg = 0.022, 0.032, 0.085
    x0 = C.RIGHT_X + 0.02
    xs = [x0, x0 + bw_ + colg]
    y = hdr
    line(fig, x0, y - 0.15, [("Step 2: ", GOLD_D, "bold", 6.3), ("Imagined before moving", INK, "bold", 6.3)])
    C.txt(fig, x0, y - 0.03, "4 samples per candidate", fontsize=4.9, color=MUTED, ha="left", va="bottom")
    lx = x0 + 2 * bw_ + colg
    cw_, ch_, yl = 0.10, 0.05, y - 0.055
    x_img_t = lx - 0.31
    x_img_c = x_img_t - 0.025 - cw_
    x_obs_t = x_img_c - 0.07 - 0.30
    x_obs_c = x_obs_t - 0.025 - cw_
    cg = C.ax_in(fig, x_obs_c, yl - ch_ / 2, cw_, ch_); cg.imshow(np.full((1, 8, 3), 0.68), aspect="auto"); C.frame(cg, "white", 0.3)
    C.txt(fig, x_obs_t, yl, "observed", fontsize=4.9, color=MUTED, ha="left", va="center")
    ca = C.ax_in(fig, x_img_c, yl - ch_ / 2, cw_, ch_); ca.imshow(C.DEPTH(np.linspace(0.1, 0.9, 32))[None, :, :3], aspect="auto"); C.frame(ca, "white", 0.3)
    C.txt(fig, x_img_t, yl, "imagined", fontsize=4.9, color=MUTED, ha="left", va="center")
    smax = float(scores[order].max())
    info = []
    for i, m in enumerate(order):
        r, c = divmod(i, 2)
        yy = y + r * (bh_ + barg + barh + rowg)
        chosen = m == pick
        known = ~z["unknown"][m]
        for qq in range(4):
            qr, qc = divmod(qq, 2)
            t_ = C.ax_in(fig, xs[c] + qc * (tw + tg), yy + qr * (th + tg), tw, th)
            t_.imshow(C.depth_rgb(z["hyp"][m, qq], known=known), aspect="auto")
            C.frame(t_, "white", 0.3)
        ob = C.ax_in(fig, xs[c] - 0.012, yy - 0.012, bw_ + 0.024, bh_ + 0.024)
        ob.patch.set_alpha(0); ob.set_zorder(-1)
        C.frame(ob, GOLD if chosen else "#C9CDD3", 1.2 if chosen else 0.45)
        C.badge(fig, (xs[c] + 0.075) / C.FIG_W, 1 - (yy + 0.075) / C.FIG_H, rank[m], chosen, size=4.8, transform=fig.transFigure, zorder=40)
        b = C.ax_in(fig, xs[c], yy + bh_ + barg, bw_, barh)
        b.add_patch(Rectangle((0, 0), 1, 1, fc="#ECEEF1", ec="none"))
        b.add_patch(Rectangle((0, 0), float(scores[m]) / smax, 1, fc=GOLD if chosen else "#9AA0A6", ec="none"))
        b.set_xlim(0, 1); b.set_ylim(0, 1); b.axis("off")
        info.append({"cand": int(m), "rank": int(rank[m]), "score_D1": float(scores[m]), "unknown_share": float(z["unknown"][m].mean())})
    rows = (len(order) + 1) // 2
    yend = y + rows * (bh_ + barg + barh + rowg) - rowg
    line(fig, x0 + 2 * bw_ + colg, yend + 0.085, [("Step 3: ", GOLD_D, "bold", 5.6), ("pick the best", INK, "bold", 5.6),
                                                  ("   bar: predicted coverage gain", MUTED, "normal", 4.9)], ha="right")
    anchor = {"x": x0 - 0.012, "y": y + bh_ / 2}
    y2 = yend + 0.10 + hdr
    xe = line(fig, x0, y2 - 0.045, [("Step 4: ", GOLD_D, "bold", 6.0), ("Real view after moving to", INK, "bold", 6.0)])
    C.badge(fig, (xe + 0.075) / C.FIG_W, 1 - (y2 - 0.035 - 0.042) / C.FIG_H, rank[pick], True, size=4.8, transform=fig.transFigure)
    gh = min(C.FIG_H - y2 - 0.01, bw_ * 256 / 456)
    gw = gh * 456 / 256
    a1 = C.ax_in(fig, xs[0], y2, gw, gh); a1.imshow(z[f"rgb_{pick}"], interpolation="lanczos"); C.frame(a1, GOLD, 1.0)
    g = z[f"z_{pick}"].astype(np.float64); g[g <= 0] = np.nan
    a2 = C.ax_in(fig, xs[1], y2, gw, gh); a2.imshow(C.depth_rgb(g, up=3), aspect="auto"); C.frame(a2, GOLD, 1.0)
    for a_, s_ in ((a1, "RGB"), (a2, "depth")):
        a_.text(0.035, 0.07, s_, transform=a_.transAxes, fontsize=4.8, color=INK, ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.25", fc=(1, 1, 1, 0.82), ec="none"))
    return info, anchor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="alhambra_s1")
    ap.add_argument("--left", default="alhambra_s1_v35c_az135")
    ap.add_argument("--inset", default="alhambra_s1_v35c_az135_t6_v35b330")
    ap.add_argument("--cams_main", default="alhambra_s1_v35c_az135_main_v37s")
    ap.add_argument("--cams_inset", default="alhambra_s1_v35c_az135_inset_t6_v35b330")
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--bins", type=int, nargs="+", default=list(FP.EDGES))
    ap.add_argument("--inset_w", type=float, default=1.42)
    ap.add_argument("--inset_xy", type=float, nargs=2, default=[0.06, 0.06])
    ap.add_argument("--legend_w", type=float, default=1.05)
    ap.add_argument("--legend_xy", type=float, nargs=2, default=[3.413, 2.42])
    ap.add_argument("--frus", type=float, default=0.62)
    ap.add_argument("--chart", default="none", choices=("none", "area", "auc", "stack"), help="area = v3.7 card chart; auc = v3.9 vertical slices; stack = v3.9b horizontal layers")
    ap.add_argument("--card", type=int, default=1, help="1 = translucent white legend card (v3.7); 0 = none (v3.8)")
    ap.add_argument("--tag", default="v37")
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
    fig = plt.figure(figsize=(C.FIG_W, C.FIG_H), dpi=600)
    fig.patch.set_facecolor("white")
    li, cam_in = left_panel(fig, a, z, ins, skin, cm, ci, shown, rank, pick, edges)
    ri, anchor = right_panel(fig, zs, shown, rank, pick)
    yb, xv = 0.035, C.RIGHT_X - 0.03
    xs_ = [cam_in[0], cam_in[0], xv, xv, anchor["x"] - 0.03]
    ys_ = [cam_in[1] - 0.06, yb, yb, anchor["y"], anchor["y"]]
    fig.add_artist(plt.Line2D([v / C.FIG_W for v in xs_], [1 - v / C.FIG_H for v in ys_], color=GOLD, lw=0.9, solid_joinstyle="round", zorder=30))
    fig.add_artist(plt.Line2D([(anchor["x"] - 0.028) / C.FIG_W], [1 - anchor["y"] / C.FIG_H], color=GOLD, marker=">", ms=3.4, mew=0, ls="none", zorder=31))
    base = os.path.join(C.OUT, f"fig1_teaser_{a.tag}")
    fig.savefig(base + ".pdf", dpi=600)
    fig.savefig(base + ".png", dpi=600)
    plt.close(fig)
    json.dump({"variant": a.tag, "inputs": vars(a), "pick": pick, "shown_by_rank": shown, "left_info": li, "right": ri}, open(base + ".json", "w"), indent=1)
    print(base, json.dumps(li))


if __name__ == "__main__":
    main()
