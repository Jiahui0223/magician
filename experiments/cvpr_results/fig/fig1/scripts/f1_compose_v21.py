"""Fig. 1 (teaser) v2.1 / v2.2 / v3, true print size (CVPR \\textwidth = 6.875 in; fonts in printed pt). CPU only.

Left (4): real render of the Table 1 episode (redeemer s3, V3-T0-D1) with the executed trajectory as ONE continuous band coloured by
  step (f1_render_left.fillet_path: rounded corners, the out-and-back moves not drawn), camera frustums at executed positions that lie on
  the band (a position on a rounded corner is snapped to the nearest band point, <= 0.15 grid step), and a magnifier of one decision step
  (f1_render_inset.py) with the candidate cameras numbered by the planner's value. v3: the scene is coloured by the step at which each
  surface pixel of the evaluation ROI was FIRST observed (f1_skin.py; outside the ROI: faded texture).
Right (2): what the candidate cameras imagine before moving: K = 4 decoded depth samples per candidate (exact planner replay,
  fig2/scripts/m3_planner_replay.py, D1 scores bitwise = closed-loop log); rays already known to the map in grey, imagined rays in colour;
  bar = planner value (D1 two-step predicted coverage gain). v2.1 / v3: top-6 candidates by value, no ground truth. v2.2: top-4 + the real
  view after moving to the chosen camera.
Output: experiments/cvpr_results/fig/fig1/layout/fig1_teaser_<variant>.{png,pdf,json}"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle, Circle, Polygon
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
W1 = os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig1")
OUT = os.path.join(os.path.dirname(HERE), "layout")
for f in ("Regular", "Bold", "Italic"):
    p = f"/usr/share/fonts/liberation/LiberationSans-{f}.ttf"
    if os.path.exists(p):
        fm.fontManager.addfont(p)
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42})

INK, MUTED, GOLD, GOLD_D, CAND_C = "#1F2328", "#6B7280", "#F2A900", "#C98410", "#3B4048"
TRAJ = LinearSegmentedColormap.from_list("traj", ["#3D4BD8", "#8A3FD6", "#D93E9C", "#F06A3A", "#F2A900"])
DEPTH = plt.get_cmap("Spectral")
NOHIT = np.array([0.955, 0.96, 0.965])
RANGE = 70.0
FIG_W, FIG_H = 6.875, 2.62
GAP = 0.06
LEFT_W = (FIG_W - GAP) * 4 / 6
RIGHT_X = LEFT_W + GAP
RIGHT_W = FIG_W - RIGHT_X


TMAP = {"mode": "linear", "tau": 3.0}


def tc(t):
    """episode step -> colour coordinate in [0, 1]; v3 uses a log axis (98 % of the surface is first seen within 20 steps)."""
    t = np.clip(np.asarray(t, np.float64), 0, 100)
    if TMAP["mode"] == "log":
        return np.log1p(t / TMAP["tau"]) / np.log1p(100.0 / TMAP["tau"])
    return t / 100.0


def ax_in(fig, x, y, w, h, **kw):
    return fig.add_axes([x / FIG_W, 1 - (y + h) / FIG_H, w / FIG_W, h / FIG_H], **kw)


def txt(fig, x, y, s, **kw):
    return fig.text(x / FIG_W, 1 - y / FIG_H, s, **kw)


def frame(ax, color, lw):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(lw); s.set_color(color)


def badge(ax, x, y, n, chosen, size=4.8, transform=None, zorder=20):
    kw = dict(fontsize=size, fontweight="bold", ha="center", va="center", zorder=zorder, color="white" if chosen else INK,
              bbox=dict(boxstyle="circle,pad=0.16", fc=GOLD if chosen else "white", ec=GOLD_D if chosen else CAND_C, lw=0.6))
    return ax.text(x, y, str(n), transform=transform, **kw) if transform is not None else ax.text(x, y, str(n), **kw)


def depth_rgb(d, known=None, up=12):
    v = np.isfinite(d) & (d > 0) & (d < RANGE)
    dd = np.where(v, d, 0.0)
    rgb = DEPTH(np.clip(dd / RANGE, 0, 1))[..., :3]
    if known is not None:
        g = 0.50 + 0.38 * np.clip(dd / RANGE, 0, 1)
        rgb = np.where((known & v)[..., None], np.stack([g, g, g + 0.02], -1), rgb)
    rgb[~v] = NOHIT
    return np.repeat(np.repeat(rgb, up, 0), up, 1) if up > 1 else rgb


def skin_image(rgb, hit, tf, roi, alpha=0.55):
    """v3 colouring: ROI surface tinted by the first-observation step (same colours as the trajectory), never-observed ROI surface
    pale grey, surface outside the evaluation ROI faded, background white. rgb uint8 [H,W,3] -> float [H,W,3]."""
    f = rgb.astype(np.float32) / 255
    lum = (f @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    tint = TRAJ(tc(tf))[..., :3].astype(np.float32)
    shade = 0.55 + 0.6 * lum                                            # keep the surface detail in the tint
    col = np.clip((1 - alpha) * f + alpha * tint * shade, 0, 1)
    ghost = 0.80 + 0.15 * lum * np.ones(3, np.float32)
    faded = 0.62 * f + 0.38
    out = np.where((roi & (tf >= 0))[..., None], col, np.where(roi[..., None], ghost, faded))
    return np.where(hit[..., None], out, 1.0)


def down(img, ss):
    if ss == 1:
        return img
    im = Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8))
    return np.asarray(im.resize((img.shape[1] // ss, img.shape[0] // ss), Image.LANCZOS)).astype(np.float32) / 255


def draw_band(ax, xy, tt, lw=1.55, halo=True):
    """one continuous band: shadow + white halo as single paths (no overlap artefacts), colour as opaque short segments."""
    if halo:
        ax.plot(xy[:, 0], xy[:, 1], color=(0.08, 0.09, 0.12), alpha=0.22, lw=lw + 1.5, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        ax.plot(xy[:, 0], xy[:, 1], color="white", alpha=0.85, lw=lw + 0.8, solid_capstyle="round", solid_joinstyle="round", zorder=3.5)
    segs = np.stack([xy[:-1], xy[1:]], 1)
    cols = TRAJ(tc(0.5 * (tt[:-1] + tt[1:])))
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=lw, capstyle="round", joinstyle="round", zorder=4))


def frustum(ax, p, col, lw=0.65, fa=0.28, ls="-", zorder=5.5):
    ax.add_patch(Polygon(p[1:], closed=True, fc=(*to_rgb(col), fa), ec=col, lw=lw, ls=ls, zorder=zorder))
    ax.add_collection(LineCollection([[p[0], p[i]] for i in range(1, 5)], colors=col, linewidths=lw * 0.8, linestyles=ls, zorder=zorder))


def snap(p, curve):
    """translate a projected frustum so its apex sits on the nearest point of the drawn band."""
    q = curve[np.argmin(((curve - p[0]) ** 2).sum(1))]
    return p + (q - p[0]), float(np.linalg.norm(q - p[0]))


def place_badges(pts, anchor, min_d, it=200):
    """push badge positions apart (min distance min_d) starting from pts; anchor = frustum apexes (badges stay outside them)."""
    b = pts.astype(np.float64).copy()
    for _ in range(it):
        moved = False
        for i in range(len(b)):
            for j in range(i + 1, len(b)):
                d = b[j] - b[i]
                n = np.linalg.norm(d)
                if n < min_d:
                    d = d / n if n > 1e-6 else np.array([1.0, 0.0])
                    s = (min_d - n) / 2
                    b[i] -= d * s; b[j] += d * s
                    moved = True
        if not moved:
            break
    return b


def left_panel(fig, a, z, ins, shown, rank, pick, skin):
    H, W = z["rgb"].shape[:2]
    if skin is not None:
        ss = int(skin["ss"])
        img = down(skin_image(skin["rgb_ss"], skin["hit_ss"], skin["tfirst_ss"], skin["roi_ss"]), ss)
    else:
        rgb, al = z["rgb"].astype(np.float32) / 255, (z["alpha"].astype(np.float32) / 255)[..., None]
        img = rgb * al + (1 - al)
    ax = ax_in(fig, 0, 0, LEFT_W, FIG_H)
    ax.imshow(img, extent=(0, W, H, 0), interpolation="lanczos")
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    cxy, ct = z["smooth_xy"], z["smooth_t"]
    draw_band(ax, cxy, ct, lw=1.55 if skin is None else 1.35)
    # frustums: per decade, the executed position closest to the decade that lies ON the band; else snapped
    oc, fx = z["on_curve"], z["frus_xy"]
    dstep = int(ins["step"])
    used, snaps = [], []
    for T in range(20, 101, 10):
        cand = [s for s in range(max(0, T - 4), min(101, T + 5)) if oc[s] and abs(s - dstep) > 6]
        s = min(cand, key=lambda s: abs(s - T)) if cand else T
        p, d = (fx[s], 0.0) if cand else snap(fx[s], cxy)
        used.append(s); snaps.append(d)
        frustum(ax, p, TRAJ(float(tc(s))))
    # decision step: ring on the band + zoom box
    cur = ins["traj_xy"][0] * 0 + z["cand_cur_xy"][0]
    ax.add_patch(Circle(cur, radius=W * 0.009, fc="none", ec=GOLD, lw=1.3, zorder=9))
    box = ins["box_in_main"]
    ax.add_patch(Polygon(box, closed=True, fc="none", ec="#5B6270", lw=0.6, ls=(0, (2.5, 1.5)), zorder=8))
    # magnifier inset (top-left)
    iw, ih = a.inset_w, a.inset_w * ins["rgb_ss"].shape[0] / ins["rgb_ss"].shape[1]
    ix, iy = 0.06, 0.06
    ia = ax_in(fig, ix, iy, iw, ih)
    ss = int(ins["ss"])
    if skin is not None and "tfirst_ss" in ins:
        iimg = down(skin_image(ins["rgb_ss"], ins["hit_ss"], ins["tfirst_ss"], ins["roi_ss"]), ss)
    else:
        iimg = down(np.where(ins["hit_ss"][..., None], ins["rgb_ss"].astype(np.float32) / 255, 1.0), ss)
    hI, wI = iimg.shape[:2]
    ia.imshow(iimg, extent=(0, wI, hI, 0), interpolation="lanczos")
    ia.set_xlim(0, wI); ia.set_ylim(hI, 0)
    frame(ia, "#5B6270", 0.6)
    draw_band(ia, ins["smooth_xy"], ins["smooth_t"], lw=2.4)
    q = ins["cand_xy"]
    order = sorted(shown, key=lambda m: rank[m])
    for m in sorted(shown, key=lambda m: (m == pick, -rank[m])):
        p = q[m][:1] + (q[m] - q[m][:1]) * a.inset_frus
        frustum(ia, p, GOLD if m == pick else CAND_C, lw=1.1 if m == pick else 0.7, fa=0.35 if m == pick else 0.10,
                ls="-" if m == pick else (0, (2.2, 1.3)), zorder=8 if m == pick else 7)
    ia.add_patch(Circle(ins["cur_center_xy"][0], radius=wI * 0.016, fc="white", ec=GOLD, lw=1.3, zorder=9))
    # badges at the far-plane centres, pushed outwards from the apex and apart from each other
    far = []
    for m in order:
        p = q[m][:1] + (q[m] - q[m][:1]) * a.inset_frus
        c = p[1:].mean(0)
        d = c - p[0]
        far.append(c + d / max(np.linalg.norm(d), 1e-6) * wI * 0.035)
    bp = place_badges(np.array(far), None, wI * 0.06)
    bp[:, 0] = np.clip(bp[:, 0], wI * 0.03, wI * 0.97)                 # keep the badges inside the inset
    bp[:, 1] = np.clip(bp[:, 1], hI * 0.07, hI * 0.80)
    for m, b, f0 in zip(order, bp, far):
        if np.linalg.norm(b - f0) > wI * 0.02:
            ia.plot([f0[0], b[0]], [f0[1], b[1]], color=CAND_C, lw=0.4, zorder=19)
        badge(ia, b[0], b[1], rank[m], m == pick, size=4.6)
    txt(fig, ix, iy + ih + 0.025, f"Step {dstep}: candidate views", fontsize=5.4, color=GOLD_D, fontweight="bold",
        ha="left", va="top", zorder=30, bbox=dict(boxstyle="round,pad=0.15,rounding_size=0.2", fc=(1, 1, 1, 0.85), ec="none"))
    # zoom lines: inset corners -> box corners (the two that do not cross the inset)
    to_fig = lambda p: (p[0] / W * LEFT_W, p[1] / H * FIG_H)  # noqa: E731
    for (bxp, cx, cy) in ((box[0], ix + iw, iy), (box[3], ix + iw, iy + ih)):
        bx_, by_ = to_fig(bxp)
        fig.add_artist(plt.Line2D([cx / FIG_W, bx_ / FIG_W], [1 - cy / FIG_H, 1 - by_ / FIG_H], color="#5B6270", lw=0.5, ls=(0, (2.5, 1.5)), zorder=25))
    # legend: step colour bar + coverage at both ends (v3: share of ROI surface first seen early)
    cov = z["cov"]
    bw, bh = 0.62, 0.05
    bx, by = LEFT_W - bw - 0.08, FIG_H - 0.25
    cb = ax_in(fig, bx, by, bw, bh)
    cb.imshow(TRAJ(np.linspace(0, 1, 256))[None], aspect="auto", extent=(0, 1, 0, 1))
    cb.set_xticks([]); cb.set_yticks([])
    for s in cb.spines.values():
        s.set_visible(False)
    lin = TMAP["mode"] != "log"
    txt(fig, bx, by + bh + 0.025, "Step 0" if lin else "0", fontsize=5.4, color=INK, ha="left", va="top")
    txt(fig, bx + bw, by + bh + 0.025, "100", fontsize=5.4, color=INK, ha="right", va="top")
    if TMAP["mode"] == "log":
        for tk in (5, 20):
            xk = bx + bw * float(tc(tk))
            fig.add_artist(plt.Line2D([xk / FIG_W] * 2, [1 - (by + bh) / FIG_H, 1 - (by + bh + 0.02) / FIG_H], color=INK, lw=0.4))
            txt(fig, xk, by + bh + 0.025, str(tk), fontsize=5.4, color=INK, ha="center", va="top")
    if skin is not None:
        cs = np.cumsum(skin["curve"])
        t90 = int(np.argmax(cs >= 0.9))
        txt(fig, bx + bw, by - 0.035, f"90% seen by step {t90}", fontsize=5.4, color=INK, ha="right", va="bottom")
    else:
        txt(fig, bx + bw, by - 0.035, f"Coverage {100 * cov[0]:.0f}% → {100 * cov[100]:.0f}%", fontsize=5.4, color=INK, ha="right", va="bottom")
    info = {"frustum_steps": used, "frustum_snap_px": [round(s, 1) for s in snaps], "spurs_hidden": int(z["n_spurs_hidden"]),
            "on_curve_steps": int(z["on_curve"].sum())}
    if skin is not None:
        cs = np.cumsum(skin["curve"])
        info["skin_roi_seen_by"] = {str(t): round(float(cs[t]), 3) for t in (0, 5, 10, 20, 50, 100)}
    return info, to_fig(cur)


def right_panel(fig, z, shown, rank, pick, gt):
    scores = z["scores"]
    order = sorted(shown, key=lambda m: rank[m])
    hdr, colg = 0.25, 0.05
    bw_ = (RIGHT_W - colg - 0.02) / 2                                  # block width
    tg = 0.012                                                         # gap between the 4 sample tiles
    tw = (bw_ - tg) / 2
    th = tw * 256 / 456
    bh_ = 2 * th + tg
    barg, barh, rowg = 0.022, 0.032, 0.085
    x0 = RIGHT_X + 0.02
    xs = [x0, x0 + bw_ + colg]
    y = hdr
    txt(fig, x0, y - 0.125, "Imagined before moving", fontsize=6.3, color=INK, ha="left", va="bottom", fontweight="bold")
    txt(fig, x0, y - 0.03, "4 samples per candidate", fontsize=4.9, color=MUTED, ha="left", va="bottom")
    lx = x0 + 2 * bw_ + colg                                           # legend, right aligned: [grey] observed  [colour] imagined
    cw_, ch_, yl = 0.10, 0.05, y - 0.055
    x_img_t = lx - 0.31
    x_img_c = x_img_t - 0.025 - cw_
    x_obs_t = x_img_c - 0.07 - 0.30
    x_obs_c = x_obs_t - 0.025 - cw_
    cg = ax_in(fig, x_obs_c, yl - ch_ / 2, cw_, ch_); cg.imshow(np.full((1, 8, 3), 0.68), aspect="auto"); frame(cg, "white", 0.3)
    txt(fig, x_obs_t, yl, "observed", fontsize=4.9, color=MUTED, ha="left", va="center")
    ca = ax_in(fig, x_img_c, yl - ch_ / 2, cw_, ch_); ca.imshow(DEPTH(np.linspace(0.1, 0.9, 32))[None, :, :3], aspect="auto"); frame(ca, "white", 0.3)
    txt(fig, x_img_t, yl, "imagined", fontsize=4.9, color=MUTED, ha="left", va="center")
    smax = float(scores[order].max())
    info = []
    for i, m in enumerate(order):
        r, c = divmod(i, 2)
        yy = y + r * (bh_ + barg + barh + rowg)
        chosen = m == pick
        known = ~z["unknown"][m]
        for q in range(4):
            qr, qc = divmod(q, 2)
            t_ = ax_in(fig, xs[c] + qc * (tw + tg), yy + qr * (th + tg), tw, th)
            t_.imshow(depth_rgb(z["hyp"][m, q], known=known), aspect="auto")
            frame(t_, "white", 0.3)
        # block outline (gold = chosen) and badge
        ob = ax_in(fig, xs[c] - 0.012, yy - 0.012, bw_ + 0.024, bh_ + 0.024)
        ob.patch.set_alpha(0); ob.set_zorder(-1)
        frame(ob, GOLD if chosen else "#C9CDD3", 1.2 if chosen else 0.45)
        badge(fig, (xs[c] + 0.075) / FIG_W, 1 - (yy + 0.075) / FIG_H, rank[m], chosen, size=4.8,
              transform=fig.transFigure, zorder=40)
        b = ax_in(fig, xs[c], yy + bh_ + barg, bw_, barh)
        b.add_patch(Rectangle((0, 0), 1, 1, fc="#ECEEF1", ec="none"))
        b.add_patch(Rectangle((0, 0), float(scores[m]) / smax, 1, fc=GOLD if chosen else "#9AA0A6", ec="none"))
        b.set_xlim(0, 1); b.set_ylim(0, 1); b.axis("off")
        info.append({"cand": int(m), "rank": int(rank[m]), "score_D1": float(scores[m]), "unknown_share": float(z["unknown"][m].mean()),
                     "move": "rotation in place" if np.allclose(z["legal_center"][m], z["cur_center"]) else "move"})
    rows = (len(order) + 1) // 2
    yend = y + rows * (bh_ + barg + barh + rowg) - rowg
    txt(fig, x0 + 2 * bw_ + colg, yend + 0.012, "bar: predicted coverage gain", fontsize=4.9, color=MUTED, ha="right", va="top")
    anchor = {"x": x0 - 0.012, "y": y + bh_ / 2}
    if gt:
        y2 = yend + 0.10 + hdr
        txt(fig, x0, y2 - 0.035, "Real view after moving to", fontsize=6.0, color=INK, ha="left", va="bottom", fontweight="bold")
        badge(fig, (x0 + 1.17) / FIG_W, 1 - (y2 - 0.035 - 0.042) / FIG_H, rank[pick], True, size=4.8, transform=fig.transFigure)
        gh = min(FIG_H - y2 - 0.01, bw_ * 256 / 456)
        gw = gh * 456 / 256
        a1 = ax_in(fig, xs[0], y2, gw, gh); a1.imshow(z[f"rgb_{pick}"], interpolation="lanczos"); frame(a1, GOLD, 1.0)
        g = z[f"z_{pick}"].astype(np.float64); g[g <= 0] = np.nan
        a2 = ax_in(fig, xs[1], y2, gw, gh); a2.imshow(depth_rgb(g, up=3), aspect="auto"); frame(a2, GOLD, 1.0)
        for a_, s_ in ((a1, "RGB"), (a2, "depth")):
            a_.text(0.035, 0.07, s_, transform=a_.transAxes, fontsize=4.8, color=INK, ha="left", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.25", fc=(1, 1, 1, 0.82), ec="none"))
    return info, anchor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="v2.1", choices=("v2.1", "v2.2", "v3"))
    ap.add_argument("--left", default="redeemer_s3_v21_az128")
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--inset_w", type=float, default=1.42)
    ap.add_argument("--inset_frus", type=float, default=1.1, help="candidate frustum size in the inset (fraction of the projected size)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(W1, "left", a.left + ".npz"))
    zs = np.load(os.path.join(W1, "step", f"redeemer_s3_t{a.step}.npz"))
    v3 = a.variant == "v3"
    TMAP["mode"] = "log" if v3 else "linear"
    ins = np.load(os.path.join(W1, "inset", f"{a.left}_t{a.step}_{'v3' if v3 else 'v21'}.npz"))
    skin = np.load(os.path.join(W1, "skin", "redeemer_s3_V3-T0-D1_v3.npz")) if v3 else None
    pick = int(zs["pick"])
    k = 4 if a.variant in ("v2.2", "v3") else 6                       # v3 = v2.2 layout with the first-observation skin
    shown = [int(m) for m in np.argsort(-zs["scores"])[:k]]
    assert pick in shown
    rank = {m: i + 1 for i, m in enumerate(shown)}
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    fig.patch.set_facecolor("white")
    li, cam_in = left_panel(fig, a, z, ins, shown, rank, pick, skin)
    ri, anchor = right_panel(fig, zs, shown, rank, pick, gt=a.variant in ("v2.2", "v3"))
    yb, xv = 0.035, RIGHT_X - 0.03
    xs_ = [cam_in[0], cam_in[0], xv, xv, anchor["x"] - 0.03]
    ys_ = [cam_in[1] - 0.06, yb, yb, anchor["y"], anchor["y"]]
    fig.add_artist(plt.Line2D([v / FIG_W for v in xs_], [1 - v / FIG_H for v in ys_], color=GOLD, lw=0.9, solid_joinstyle="round", zorder=30))
    fig.add_artist(plt.Line2D([(anchor["x"] - 0.028) / FIG_W], [1 - anchor["y"] / FIG_H], color=GOLD, marker=">", ms=3.4, mew=0, ls="none", zorder=31))
    tag = a.variant.replace(".", "")
    base = os.path.join(OUT, f"fig1_teaser_{tag}")
    fig.savefig(base + ".pdf", dpi=600)
    fig.savefig(base + ".png", dpi=600)
    plt.close(fig)
    cov = z["cov"]
    json.dump({"variant": a.variant, "figure_in": [FIG_W, FIG_H], "left": a.left, "step": a.step, "pick": pick, "shown_by_rank": shown,
               "n_candidates": int(len(zs["scores"])), "real_gain_of_step": float(cov[a.step + 1] - cov[a.step]), "left_info": li, "right": ri},
              open(base + ".json", "w"), indent=1)
    print(base, json.dumps(li))


if __name__ == "__main__":
    main()
