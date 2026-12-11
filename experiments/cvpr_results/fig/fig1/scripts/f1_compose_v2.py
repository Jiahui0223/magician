"""Fig. 1 (teaser) v2 layout, true print size (CVPR \\textwidth = 6.875 in; fonts in printed pt). CPU only.
Left (4): real render + the executed 100-step trajectory as a smooth display curve (centripetal Catmull-Rom through every executed
          position, f1_render_left.smooth_path), coloured by step; one decision step is highlighted with its candidate cameras.
Right (2): that SAME decision step: the depth each candidate camera imagines before moving (hypothesis 1 of the planner's K = 4 samples;
          rays already known to the map in grey, imagined rays in colour) with the planner's value as a bar (D1 two-step score, bitwise
          equal to the closed-loop log), and the real view + real depth after moving to the chosen camera.
Inputs: work_dirs/cvpr_results/figs/fig1/left/<LEFT>.npz (f1_render_left.py --cand_step T)
        work_dirs/cvpr_results/figs/fig1/step/<scene>_s<k>_t<T>.npz (f1_step_views.py; replay = fig2/scripts/m3_planner_replay.py)
Output: experiments/cvpr_results/fig/fig1/layout/fig1_teaser_<tag>.{png,pdf,json}"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
W1 = os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig1")
OUT = os.path.join(os.path.dirname(HERE), "layout")
for f in ("Regular", "Bold", "Italic"):
    p = f"/usr/share/fonts/liberation/LiberationSans-{f}.ttf"
    if os.path.exists(p):
        fm.fontManager.addfont(p)
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42})

INK, MUTED, GOLD, GOLD_D = "#1F2328", "#6B7280", "#F2A900", "#C98410"
CAND_C = "#3B4048"
TRAJ = LinearSegmentedColormap.from_list("traj", ["#3D4BD8", "#8A3FD6", "#D93E9C", "#F06A3A", "#F2A900"])
DEPTH = plt.get_cmap("Spectral")
NOHIT = np.array([0.955, 0.96, 0.965])
RANGE = 70.0                                                             # sensor range (scene units): depth >= 70 is not fused

FIG_W, FIG_H = 6.875, 2.62
GAP = 0.06
LEFT_W = (FIG_W - GAP) * 4 / 6
RIGHT_X = LEFT_W + GAP
RIGHT_W = FIG_W - RIGHT_X


def ax_in(fig, x, y, w, h, **kw):
    """axes from inches, origin top-left."""
    return fig.add_axes([x / FIG_W, 1 - (y + h) / FIG_H, w / FIG_W, h / FIG_H], **kw)


def txt(fig, x, y, s, **kw):
    return fig.text(x / FIG_W, 1 - y / FIG_H, s, **kw)


def depth_rgb(d, known=None, up=12):
    """Spectral depth (0 .. RANGE); no hit / beyond range = very light grey; known rays (if given) in neutral grey (lightness ~ depth)."""
    v = np.isfinite(d) & (d > 0) & (d < RANGE)
    dd = np.where(v, d, 0.0)
    rgb = DEPTH(np.clip(dd / RANGE, 0, 1))[..., :3]
    if known is not None:
        g = 0.50 + 0.38 * np.clip(dd / RANGE, 0, 1)
        rgb = np.where((known & v)[..., None], np.stack([g, g, g + 0.02], -1), rgb)
    rgb[~v] = NOHIT
    return np.repeat(np.repeat(rgb, up, 0), up, 1) if up > 1 else rgb


def frame(ax, color, lw):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(lw); s.set_color(color)


def badge(fig_or_ax, x, y, n, chosen, size=5.2, transform=None):
    kw = dict(fontsize=size, fontweight="bold", ha="center", va="center", zorder=20,
              color="white" if chosen else INK,
              bbox=dict(boxstyle="circle,pad=0.18", fc=GOLD if chosen else "white", ec=GOLD_D if chosen else CAND_C, lw=0.6))
    if transform is not None:
        return fig_or_ax.text(x, y, str(n), transform=transform, **kw)
    return fig_or_ax.text(x, y, str(n), **kw)


def left_panel(fig, name, shown, rank, pick, skip_frus=(0, 10), n_frus=10, cand_scale=(0.8, 0.62)):
    z = np.load(os.path.join(W1, "left", name + ".npz"))
    rgb, al = z["rgb"].astype(np.float32) / 255, (z["alpha"].astype(np.float32) / 255)[..., None]
    img = rgb * al + 1.0 * (1 - al)
    H, W = img.shape[:2]
    ax = ax_in(fig, 0, 0, LEFT_W, FIG_H)
    ax.imshow(img, extent=(0, W, H, 0), interpolation="lanczos")
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    # smooth display curve, coloured by step
    cxy, ct, cv = z["smooth_xy"], z["smooth_t"], z["smooth_vis"]
    segs = np.stack([cxy[:-1], cxy[1:]], 1)
    cols = TRAJ(np.clip(0.5 * (ct[:-1] + ct[1:]) / 100, 0, 1))
    cols[~(cv[:-1] & cv[1:]), 3] = 0.35
    ax.add_collection(LineCollection(segs, colors=(0.08, 0.09, 0.12, 0.28), linewidths=3.0, capstyle="round", joinstyle="round", zorder=3))
    ax.add_collection(LineCollection(segs, colors=(1, 1, 1, 0.6), linewidths=2.3, capstyle="round", joinstyle="round", zorder=3.5))
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=1.5, capstyle="round", joinstyle="round", zorder=4))
    # camera frustums every n_frus steps (skipped where the highlighted decision step is drawn)
    fx = z["frus_xy"]
    polys, ecol, fcol, rays = [], [], [], []
    for t in range(0, 101, n_frus):
        if t in skip_frus:
            continue
        p, c = fx[t], TRAJ(t / 100)
        polys.append(p[1:]); fcol.append((*c[:3], 0.28)); ecol.append((*c[:3], 1.0))
        rays += [[p[0], p[i]] for i in range(1, 5)]
        ecol_r = (*c[:3], 1.0)
        ax.add_collection(LineCollection([[p[0], p[i]] for i in range(1, 5)], colors=[ecol_r] * 4, linewidths=0.55, zorder=5))
    ax.add_collection(PolyCollection(polys, facecolors=fcol, edgecolors=ecol, linewidths=0.7, zorder=5.5))
    # highlighted decision step: candidate cameras (grey, dashed) and the chosen one (gold); sizes relative to the stored frustums
    q = z["cand_xy"]
    for m in sorted(shown, key=lambda m: m == pick):
        chosen = m == pick
        p = q[m][:1] + (q[m] - q[m][:1]) * (cand_scale[0] if chosen else cand_scale[1])
        col = GOLD if chosen else CAND_C
        ax.add_patch(plt.Polygon(p[1:], closed=True, fc=(*matplotlib.colors.to_rgb(col), 0.35 if chosen else 0.12), ec=col,
                                 lw=1.0 if chosen else 0.6, ls="-" if chosen else (0, (2.0, 1.2)), zorder=8 if chosen else 7))
        ax.add_collection(LineCollection([[p[0], p[i]] for i in range(1, 5)], colors=col, linewidths=0.9 if chosen else 0.5,
                                         linestyles="-" if chosen else (0, (2.0, 1.2)), zorder=8 if chosen else 7))
    cur = z["cand_cur_xy"]
    ax.add_patch(Circle(cur[0], radius=W * 0.011, fc=(1, 1, 1, 0.0), ec=GOLD, lw=1.3, zorder=9))
    # legend (bottom-right, on the white background): step colour bar + coverage at both ends of the episode
    cov = z["cov"]
    bw, bh = 0.62, 0.05
    bx, by = LEFT_W - bw - 0.08, FIG_H - 0.25
    cb = ax_in(fig, bx, by, bw, bh)
    cb.imshow(TRAJ(np.linspace(0, 1, 256))[None], aspect="auto", extent=(0, 1, 0, 1))
    cb.set_xticks([]); cb.set_yticks([])
    for s in cb.spines.values():
        s.set_visible(False)
    txt(fig, bx, by + bh + 0.025, "Step 0", fontsize=5.4, color=INK, ha="left", va="top")
    txt(fig, bx + bw, by + bh + 0.025, "100", fontsize=5.4, color=INK, ha="right", va="top")
    txt(fig, bx + bw, by - 0.035, f"Coverage {100 * cov[0]:.0f}% → {100 * cov[100]:.0f}%", fontsize=5.4, color=INK, ha="right", va="bottom")
    to_in = lambda p: (p[0] / W * LEFT_W, p[1] / H * FIG_H)  # noqa: E731
    pk = q[pick][:1] + (q[pick] - q[pick][:1]) * cand_scale[0]
    return {"left": name, "cov0": float(cov[0]), "cov100": float(cov[100]), "smooth_visible_share": float(cv.mean()),
            "frustum_every": n_frus, "frustums_skipped": list(skip_frus), "render_px": [int(H), int(W)]}, to_in(cur[0]), to_in(pk[1:].mean(0))


def right_panel(fig, step_name, shown, rank, pick):
    z = np.load(os.path.join(W1, "step", step_name + ".npz"))
    scores = z["scores"]
    top, hdr, colg, rowg, barh, barg = 0.04, 0.15, 0.05, 0.035, 0.035, 0.03
    tw = (RIGHT_W - colg - 0.02) / 2
    th = tw * 256 / 456
    x0 = RIGHT_X + 0.02
    xs = [x0, x0 + tw + colg]
    # block 1: imagined views of the candidates (rank order), value bars
    y = top + hdr
    txt(fig, x0, y - 0.035, "Imagined before moving", fontsize=6.3, color=INK, ha="left", va="bottom", fontweight="bold")
    # legend chips: observed (grey) / imagined (colour)
    lx = x0 + tw + colg + tw                                           # right edge; legend read left to right: [grey] observed  [colour] imagined
    cw_, ch_, yl = 0.10, 0.05, y - 0.045
    w_obs, w_img = 0.30, 0.31                                          # text widths at 4.9 pt (Liberation Sans)
    x_img_t = lx - w_img
    x_img_c = x_img_t - 0.025 - cw_
    x_obs_t = x_img_c - 0.07 - w_obs
    x_obs_c = x_obs_t - 0.025 - cw_
    cg = ax_in(fig, x_obs_c, yl - ch_ / 2, cw_, ch_)
    cg.imshow(np.full((1, 8, 3), 0.68), aspect="auto"); frame(cg, "white", 0.3)
    txt(fig, x_obs_t, yl, "observed", fontsize=4.9, color=MUTED, ha="left", va="center")
    ca = ax_in(fig, x_img_c, yl - ch_ / 2, cw_, ch_)
    ca.imshow(DEPTH(np.linspace(0.1, 0.9, 32))[None, :, :3], aspect="auto"); frame(ca, "white", 0.3)
    txt(fig, x_img_t, yl, "imagined", fontsize=4.9, color=MUTED, ha="left", va="center")
    order = sorted(shown, key=lambda m: rank[m])
    smax = float(scores[order].max())
    info = []
    for i, m in enumerate(order):
        r, c = divmod(i, 2)
        yy = y + r * (th + barg + barh + rowg)
        a = ax_in(fig, xs[c], yy, tw, th)
        known = ~z["unknown"][m]
        a.imshow(depth_rgb(z["hyp"][m, 0], known=known), aspect="auto")
        chosen = m == pick
        frame(a, GOLD if chosen else "#B8BDC4", 1.2 if chosen else 0.4)
        badge(a, 0.075, 0.86, rank[m], chosen, size=4.8, transform=a.transAxes)
        # value bar
        bw_full = tw
        b = ax_in(fig, xs[c], yy + th + barg, bw_full, barh)
        b.add_patch(Rectangle((0, 0), 1, 1, fc="#ECEEF1", ec="none"))
        b.add_patch(Rectangle((0, 0), float(scores[m]) / smax, 1, fc=GOLD if chosen else "#9AA0A6", ec="none"))
        b.set_xlim(0, 1); b.set_ylim(0, 1); b.axis("off")
        info.append({"cand": int(m), "rank": int(rank[m]), "score_D1": float(scores[m]), "unknown_share": float(z["unknown"][m].mean()),
                     "move": "rotation in place" if np.allclose(z["legal_center"][m], z["cur_center"]) else "move"})
    rows = (len(order) + 1) // 2
    ytxt = y + rows * (th + barg + barh + rowg) - rowg + 0.012
    txt(fig, xs[1] + tw, ytxt, "bar: predicted coverage gain", fontsize=4.9, color=MUTED, ha="right", va="top")
    # block 2: real view after moving to the chosen camera
    y2 = ytxt + 0.075 + hdr
    txt(fig, x0, y2 - 0.035, "Real view after moving to", fontsize=6.3, color=INK, ha="left", va="bottom", fontweight="bold")
    badge(fig, (x0 + 1.205) / FIG_W, 1 - (y2 - 0.035 - 0.042) / FIG_H, rank[pick], True, size=4.8)
    a = ax_in(fig, xs[0], y2, tw, th)
    a.imshow(z[f"rgb_{pick}"], interpolation="lanczos"); frame(a, GOLD, 1.2)
    g = z[f"z_{pick}"].astype(np.float64)
    g[g <= 0] = np.nan
    a2 = ax_in(fig, xs[1], y2, tw, th)
    a2.imshow(depth_rgb(g, up=3), aspect="auto"); frame(a2, GOLD, 1.2)
    a.text(0.035, 0.07, "RGB", transform=a.transAxes, fontsize=4.8, color=INK, ha="left", va="bottom",
           bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.25", fc=(1, 1, 1, 0.82), ec="none"))
    a2.text(0.035, 0.07, "depth", transform=a2.transAxes, fontsize=4.8, color=INK, ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.25", fc=(1, 1, 1, 0.82), ec="none"))
    st = json.loads(str(z["stats"]))[pick][0]
    end_y = y2 + th
    return info, {"x": x0, "y": top + hdr + th / 2}, {"pick_hit_agreement_all_rays_h1": st["hit_agree"], "bottom_in": end_y}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", default="redeemer_s3_v2b_az128")
    ap.add_argument("--step", default="redeemer_s3_t3")
    ap.add_argument("--shown", type=int, nargs="+", default=[2, 0, 5, 3], help="candidates drawn (legal index)")
    ap.add_argument("--tag", default="v2")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    zs = np.load(os.path.join(W1, "step", a.step + ".npz"))
    pick = int(zs["pick"])
    assert pick in a.shown
    order = sorted(a.shown, key=lambda m: -float(zs["scores"][m]))
    rank = {m: i + 1 for i, m in enumerate(order)}
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    fig.patch.set_facecolor("white")
    li, cam_in, pick_in = left_panel(fig, a.left, a.shown, rank, pick)
    ri, anchor, extra = right_panel(fig, a.step, a.shown, rank, pick)
    # visual link: gold elbow connector from the highlighted camera, over the top of the scene, to the right panel
    yb = 0.055
    xv = RIGHT_X - 0.03
    xs_ = [cam_in[0], cam_in[0], xv, xv, anchor["x"] - 0.03]
    ys_ = [cam_in[1] - 0.07, yb, yb, anchor["y"], anchor["y"]]
    fig.add_artist(plt.Line2D([v / FIG_W for v in xs_], [1 - v / FIG_H for v in ys_], color=GOLD, lw=0.9, solid_joinstyle="round", zorder=30))
    fig.add_artist(plt.Line2D([(anchor["x"] - 0.028) / FIG_W], [1 - anchor["y"] / FIG_H], color=GOLD, marker=">", ms=3.4, mew=0, ls="none", zorder=31))
    txt(fig, cam_in[0] + 0.04, yb + 0.012, f"Step {int(a.step.rsplit('_t', 1)[1])}: which view next?", fontsize=5.6, color=GOLD_D,
        ha="left", va="top", fontweight="bold")
    base = os.path.join(OUT, f"fig1_teaser_{a.tag}")
    fig.savefig(base + ".pdf", dpi=600)
    fig.savefig(base + ".png", dpi=600)
    plt.close(fig)
    json.dump({"figure_in": [FIG_W, FIG_H], "left_right_ratio": "4:2", "left": li, "step": a.step, "pick": pick, "rank": {str(k): v for k, v in rank.items()},
               "right": ri, **extra}, open(base + ".json", "w"), indent=1)
    print(base, json.dumps(ri))


if __name__ == "__main__":
    main()
