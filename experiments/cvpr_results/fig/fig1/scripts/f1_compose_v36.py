"""Fig. 1 (teaser) v3.6 = v3.5 (Alhambra s1, V3-T0-D1) with (user, 2026-11-14)
  * skin colours taken from the path gradient: bin i is tinted with the path colour at the bin's middle step, so a camera on the band
    and the surface it first sees share a colour (bins 0-20 | 21-50 | 51-70 | 71-100 -> path colour at step 10 / 35 / 60 / 85);
  * legend card = cumulative chart on a shared step axis (0..100, linear): stacked area of the visible ROI surface seen so far, one
    band per bin ('area', default) or one bar per bin ('bars'), above the continuous path gradient and the 4 skin blocks (block widths
    proportional to the step ranges); no percentages printed;
  * reading-order tags 'Step 1-4' (dark pills, distinct from the round candidate badges): 1 candidate views (close-up),
    2 imagine 4 samples per candidate, 3 pick the best (bar = predicted gain), 4 move & observe (real view).
Everything else (path band, camera meshes, close-up, frustums, right-panel tiles) as v3.5. CPU only.
Output: experiments/cvpr_results/fig/fig1/layout/fig1_teaser_<tag>.{png,pdf,json}"""
import argparse, json, os
import numpy as np
import f1_compose_v21 as C
import f1_compose_v33 as V
from f1_compose_v34 import layer
from matplotlib.colors import to_rgb, to_hex
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Polygon, Rectangle, FancyBboxPatch
import matplotlib.patheffects as pe

plt = C.plt
INK, MUTED = C.INK, C.MUTED


def bin_colours(edges, at=None, lighten=0.0):
    """colour of bin i = path colour at a step INSIDE the bin (default: the bin middle; `at` = explicit steps), mixed with white."""
    mids = [0.5 * (e0 + min(e1 - 1, 100)) for e0, e1 in zip(edges[:-1], edges[1:])] if not at else list(at)
    for m, e0, e1 in zip(mids, edges[:-1], edges[1:]):
        assert e0 <= m <= min(e1 - 1, 100), (m, e0, e1)
    return [tuple((1 - lighten) * np.asarray(C.TRAJ(m / 100.0)[:3]) + lighten) for m in mids], mids


def skin_bins(rgb, hit, tf, roi, edges, pal, alpha=0.78):
    f = rgb.astype(np.float32) / 255
    lum = (f @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    b = np.clip(np.searchsorted(edges, tf, side="right") - 1, 0, len(edges) - 2)
    tint = np.asarray(pal, np.float32)[b]
    col = np.clip((1 - alpha) * f + alpha * tint * (0.50 + 0.70 * lum), 0, 1)
    ghost = 0.80 + 0.15 * lum * np.ones(3, np.float32)
    faded = 0.60 * f + 0.40
    out = np.where((roi & (tf >= 0))[..., None], col, np.where(roi[..., None], ghost, faded))
    return np.where(hit[..., None], out, 1.0)


def _fig_frac(fig, disp):
    return fig.transFigure.inverted().transform(disp)


def step_tag(fig, x, y, n, label, ha="left", fs=5.6, label_bg=False, zorder=60, extra_gap=0.0):
    """dark pill 'Step n' followed by a bold label, vertically centred at (x, y) inches; ha = which end sits at x.
    Returns the right end (inches) of the label."""
    r = fig.canvas.get_renderer()
    p = C.txt(fig, x, y, f"Step {n}", fontsize=fs - 0.7, color="white", fontweight="bold", ha="left", va="center", zorder=zorder,
              bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.55", fc=INK, ec="none"))
    lb = dict(boxstyle="round,pad=0.15,rounding_size=0.2", fc=(1, 1, 1, 0.88), ec="none") if label_bg else None
    t = C.txt(fig, x, y, label, fontsize=fs, color=INK, fontweight="bold", ha="left", va="center", zorder=zorder, bbox=lb)
    p.update_bbox_position_size(r)
    pw = p.get_bbox_patch().get_window_extent(r)
    gap = 0.045 * fig.dpi
    t.set_x(_fig_frac(fig, (pw.x1 + gap, 0))[0])
    tw = t.get_window_extent(r)
    total = (tw.x1 - pw.x0) / fig.dpi                                    # inches
    if ha == "right":
        dx = -total / C.FIG_W
        for a_ in (p, t):
            a_.set_x(a_.get_position()[0] + dx)
        return x
    return x + total + extra_gap


def legend_card(fig, ax, W, H, skin, edges, pal, a):
    """cumulative chart (stacked area or bars) on the step axis + path gradient + proportional skin blocks."""
    cw, ch = a.card_w, 0.575
    cx0 = C.LEFT_W - 0.07 - cw
    cy0 = C.FIG_H - 0.05 - ch
    ax.add_patch(FancyBboxPatch((cx0 / C.LEFT_W * W, cy0 / C.FIG_H * H), cw / C.LEFT_W * W, ch / C.FIG_H * H,
                                boxstyle=f"round,pad=0,rounding_size={0.045 / C.FIG_H * H:.1f}", fc=(1, 1, 1, 0.90),
                                ec=(0.36, 0.38, 0.44, 0.35), lw=0.4, zorder=40))
    pad, lab_w = 0.05, 0.30
    px0, pw = cx0 + pad + lab_w, cw - 2 * pad - lab_w - 0.02
    chart_y, chart_h = cy0 + 0.055, 0.235
    grad_y, grad_h = chart_y + chart_h + 0.035, 0.026
    blk_y, blk_h = grad_y + grad_h + 0.045, 0.045
    tick_y = blk_y + blk_h + 0.018
    curve = np.asarray(skin["curve"], np.float64)
    cum = np.cumsum(curve)                                               # share of visible ROI surface seen by step t
    nb = len(edges) - 1
    shares = [float(curve[e0:e1].sum()) for e0, e1 in zip(edges[:-1], edges[1:])]
    cax = C.ax_in(fig, px0, chart_y, pw, chart_h)
    cax.set_xlim(0, 100); cax.set_ylim(0, 1.0); cax.axis("off")
    cax.axhline(1.0, color=(0.36, 0.38, 0.44), lw=0.35, ls=(0, (1.5, 1.2)), alpha=0.7)
    cax.axhline(0.0, color=(0.36, 0.38, 0.44), lw=0.4)
    if a.chart == "area":
        t = np.arange(101)
        for i in range(nb):                                              # band i: the surface first seen in bin i, kept to the right
            s0, s1 = int(edges[i]), int(min(edges[i + 1] - 1, 100))
            lo = cum[s0 - 1] if s0 > 0 else 0.0
            m = t >= s0
            up = np.where(t <= s1, cum, cum[s1])
            tt = np.repeat(t[m], 2)[1:]; uu = np.repeat(up[m], 2)[:-1]            # step ('post') outline
            tt = np.append(tt, 100.0); uu = np.append(uu, up[m][-1])
            cax.fill_between(tt, lo, uu, color=pal[i], lw=0, alpha=0.95)
        st = np.repeat(np.arange(101), 2)[1:]; sc = np.repeat(cum, 2)[:-1]
        cax.plot(np.append(st, 100), np.append(sc, cum[-1]), color=INK, lw=0.5)
        for e in edges[1:-1]:
            cax.axvline(e - 0.5, color="white", lw=0.4, alpha=0.9)
    else:
        for i in range(nb):
            s0, s1 = edges[i], min(edges[i + 1] - 1, 100)
            mid, half = 0.5 * (s0 + s1), min(7.0, 0.35 * (s1 - s0 + 1))
            cax.add_patch(Rectangle((mid - half, 0), 2 * half, shares[i], fc=pal[i], ec="none"))
    C.txt(fig, px0 - 0.035, chart_y + 0.5 * chart_h, "Surface\nseen", fontsize=4.6, color=MUTED, ha="right", va="center", linespacing=1.0)
    gb = C.ax_in(fig, px0, grad_y, pw, grad_h)
    gb.imshow(C.TRAJ(np.linspace(0, 1, 256))[None], aspect="auto", extent=(0, 100, 0, 1)); gb.axis("off")
    C.txt(fig, px0 - 0.035, grad_y + grad_h / 2, "Path", fontsize=4.8, color=INK, ha="right", va="center")
    bb = C.ax_in(fig, px0, blk_y, pw, blk_h)
    bb.set_xlim(0, 100); bb.set_ylim(0, 1); bb.axis("off")
    for i in range(nb):
        s0, s1 = edges[i], min(edges[i + 1], 101)
        bb.add_patch(Rectangle((s0 if i else 0, 0), (min(s1, 100) - (s0 if i else 0)), 1, fc=pal[i], ec="white", lw=0.5))
    C.txt(fig, px0 - 0.035, blk_y + blk_h / 2, "First seen", fontsize=4.8, color=INK, ha="right", va="center")
    for e in [0] + [int(x) for x in edges[1:-1]] + [100]:
        lab = str(e if e in (0, 100) else e - 1)
        C.txt(fig, px0 + pw * e / 100.0, tick_y, lab, fontsize=4.5, color=INK, ha="center", va="top")
    C.txt(fig, px0 - 0.035, tick_y, "step", fontsize=4.5, color=MUTED, ha="right", va="top")
    return {"bin_area_share": [round(s, 3) for s in shares], "seen_by_100": round(float(cum[-1]), 3),
            "bin_colours": [to_hex(c) for c in pal]}


def left_panel(fig, a, z, ins, skin, cams_main, cams_ins, shown, rank, pick, edges, pal):
    H, W = z["rgb"].shape[:2]
    img = C.down(skin_bins(skin["rgb_ss"], skin["hit_ss"], skin["tfirst_ss"], skin["roi_ss"], edges, pal), int(skin["ss"]))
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
    HALO = [pe.withStroke(linewidth=1.6, foreground=(1, 1, 1, 0.85))]
    ax.add_patch(Polygon(box, closed=True, fc="none", ec=(0.36, 0.38, 0.44, 0.75), lw=0.55, ls=(0, (2.5, 1.5)), zorder=8, path_effects=HALO))
    # close-up (Step 1)
    iw = a.inset_w
    ih = iw * ins["rgb_ss"].shape[0] / ins["rgb_ss"].shape[1]
    ix, iy = a.inset_xy
    ia = C.ax_in(fig, ix, iy, iw, ih)
    iimg = C.down(skin_bins(ins["rgb_ss"], ins["hit_ss"], ins["tfirst_ss"], ins["roi_ss"], edges, pal), int(ins["ss"]))
    hI, wI = iimg.shape[:2]
    ia.imshow(iimg, extent=(0, wI, hI, 0), interpolation="lanczos")
    keep = ins["smooth_t"] <= int(ins["step"]) + 1e-6
    C.draw_band(ia, ins["smooth_xy"][keep], ins["smooth_t"][keep], lw=1.8)
    q = ins["cand_xy"]
    for m in sorted(shown, key=lambda m: (m == pick, -float(q[m][1:].mean(0)[1]))):
        col = C.GOLD if m == pick else "#4A5059"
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
    step_tag(fig, ix + iw - 0.035, iy + ih - 0.075, 1, "Candidate views", ha="right", fs=5.6, label_bg=True)
    to_fig = lambda p: (p[0] / W * C.LEFT_W, p[1] / H * C.FIG_H)  # noqa: E731
    for (bxp, cx, cy) in ((box[0], ix + iw, iy), (box[3], ix + iw, iy + ih)):
        bx_, by_ = to_fig(bxp)
        fig.add_artist(plt.Line2D([cx / C.FIG_W, bx_ / C.FIG_W], [1 - cy / C.FIG_H, 1 - by_ / C.FIG_H], color=(0.36, 0.38, 0.44, 0.7),
                                  lw=0.5, ls=(0, (2.5, 1.5)), zorder=25))
    info = legend_card(fig, ax, W, H, skin, edges, pal, a)
    return info, to_fig(cur)


def right_panel(fig, z, shown, rank, pick):
    """v2.2 right panel (top-4 candidates x 4 samples + real view) with the Step 2-4 tags in place of the headers."""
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
    step_tag(fig, x0, y - 0.135, 2, "Imagine 4 samples per candidate", fs=5.6)
    lx = x0 + 2 * bw_ + colg                                           # legend, right aligned on the second header line
    cw_, ch_, yl = 0.10, 0.05, y - 0.045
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
        C.frame(ob, C.GOLD if chosen else "#C9CDD3", 1.2 if chosen else 0.45)
        C.badge(fig, (xs[c] + 0.075) / C.FIG_W, 1 - (yy + 0.075) / C.FIG_H, rank[m], chosen, size=4.8, transform=fig.transFigure, zorder=40)
        b = C.ax_in(fig, xs[c], yy + bh_ + barg, bw_, barh)
        b.add_patch(Rectangle((0, 0), 1, 1, fc="#ECEEF1", ec="none"))
        b.add_patch(Rectangle((0, 0), float(scores[m]) / smax, 1, fc=C.GOLD if chosen else "#9AA0A6", ec="none"))
        b.set_xlim(0, 1); b.set_ylim(0, 1); b.axis("off")
        info.append({"cand": int(m), "rank": int(rank[m]), "score_D1": float(scores[m]), "unknown_share": float(z["unknown"][m].mean())})
    rows = (len(order) + 1) // 2
    yend = y + rows * (bh_ + barg + barh + rowg) - rowg
    step_tag(fig, x0 + 2 * bw_ + colg, yend + 0.055, 3, "Pick the best  (bar = predicted gain)", ha="right", fs=5.6)
    anchor = {"x": x0 - 0.012, "y": y + bh_ / 2}
    y2 = yend + 0.10 + hdr
    xe = step_tag(fig, x0, y2 - 0.075, 4, "Move to", fs=5.6)
    C.badge(fig, (xe + 0.075) / C.FIG_W, 1 - (y2 - 0.075) / C.FIG_H, rank[pick], True, size=4.8, transform=fig.transFigure, zorder=61)
    C.txt(fig, xe + 0.15, y2 - 0.075, "and observe", fontsize=5.6, color=INK, fontweight="bold", ha="left", va="center", zorder=60)
    gh = min(C.FIG_H - y2 - 0.01, bw_ * 256 / 456)
    gw = gh * 456 / 256
    a1 = C.ax_in(fig, xs[0], y2, gw, gh); a1.imshow(z[f"rgb_{pick}"], interpolation="lanczos"); C.frame(a1, C.GOLD, 1.0)
    g = z[f"z_{pick}"].astype(np.float64); g[g <= 0] = np.nan
    a2 = C.ax_in(fig, xs[1], y2, gw, gh); a2.imshow(C.depth_rgb(g, up=3), aspect="auto"); C.frame(a2, C.GOLD, 1.0)
    for a_, s_ in ((a1, "RGB"), (a2, "depth")):
        a_.text(0.035, 0.07, s_, transform=a_.transAxes, fontsize=4.8, color=INK, ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.25", fc=(1, 1, 1, 0.82), ec="none"))
    return info, anchor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="alhambra_s1")
    ap.add_argument("--left", default="alhambra_s1_v35c_az135")
    ap.add_argument("--inset", default="alhambra_s1_v35c_az135_t6_v35b330")
    ap.add_argument("--cams_main", default="alhambra_s1_v35c_az135_main_v35s")
    ap.add_argument("--cams_inset", default="alhambra_s1_v35c_az135_inset_t6_v35b330")
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--bins", type=int, nargs="+", default=[0, 21, 51, 71, 101])
    ap.add_argument("--inset_w", type=float, default=1.42)
    ap.add_argument("--inset_xy", type=float, nargs=2, default=[0.06, 0.06])
    ap.add_argument("--frus", type=float, default=0.62)
    ap.add_argument("--chart", default="area", choices=("area", "bars"))
    ap.add_argument("--card_w", type=float, default=1.16)
    ap.add_argument("--bin_at", type=float, nargs="*", default=[0, 42, 63, 92], help="path step whose colour each bin takes (inside the bin)")
    ap.add_argument("--lighten", type=float, default=0.10, help="mix the bin colours with white")
    ap.add_argument("--tag", default="v36")
    a = ap.parse_args()
    edges = np.array(a.bins)
    pal, mids = bin_colours(edges, a.bin_at, a.lighten)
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
    li, cam_in = left_panel(fig, a, z, ins, skin, cm, ci, shown, rank, pick, edges, pal)
    ri, anchor = right_panel(fig, zs, shown, rank, pick)
    yb, xv = 0.035, C.RIGHT_X - 0.03
    xs_ = [cam_in[0], cam_in[0], xv, xv, anchor["x"] - 0.03]
    ys_ = [cam_in[1] - 0.06, yb, yb, anchor["y"], anchor["y"]]
    fig.add_artist(plt.Line2D([v / C.FIG_W for v in xs_], [1 - v / C.FIG_H for v in ys_], color=C.GOLD, lw=0.9, solid_joinstyle="round", zorder=30))
    fig.add_artist(plt.Line2D([(anchor["x"] - 0.028) / C.FIG_W], [1 - anchor["y"] / C.FIG_H], color=C.GOLD, marker=">", ms=3.4, mew=0, ls="none", zorder=31))
    base = os.path.join(C.OUT, f"fig1_teaser_{a.tag}")
    fig.savefig(base + ".pdf", dpi=600)
    fig.savefig(base + ".png", dpi=600)
    plt.close(fig)
    li.update(bins=[int(e) for e in edges], bin_colour_step=mids)
    json.dump({"variant": a.tag, "inputs": vars(a), "pick": pick, "shown_by_rank": shown, "left_info": li, "right": ri}, open(base + ".json", "w"), indent=1)
    print(base, json.dumps(li))


if __name__ == "__main__":
    main()
