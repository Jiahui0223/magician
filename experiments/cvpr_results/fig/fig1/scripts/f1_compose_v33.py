"""Fig. 1 (teaser) v3.3 = the v2.2 / v3 layout (right panel unchanged: top-4 candidates x K = 4 imagined depths + real view after
moving), with
  * the first-observation skin in 8 DISCRETE step bins (0 | 1 | 2 | 3-4 | 5-7 | 8-12 | 13-20 | 21-100) and a multi-hue palette
    (turbo samples) so neighbouring bins differ clearly; the trajectory band uses the same palette (continuous, piecewise linear in
    the same bins), so a colour means the same step on the band and on the scene;
  * solid 3D camera models (body, viewfinder, lens, glass; Lambert-shaded, back faces culled, painter-sorted; f1_render_left.glyph_data)
    instead of wireframe frustums: a few along the trajectory (executed positions on the band), the 4 candidates of the decision step
    in the magnifier (chosen = gold), numbered like the right panel.
CPU only. Inputs: left npz with --glyph (f1_render_left.py), inset npz with --glyph --skin (f1_render_inset.py), skin npz (f1_skin.py),
step npz (f1_step_views.py). Output: experiments/cvpr_results/fig/fig1/layout/fig1_teaser_v33.{png,pdf,json}"""
import argparse, json, os
import numpy as np
import f1_compose_v21 as C
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle, Polygon

plt = C.plt
EDGES = np.array([0, 1, 2, 3, 5, 8, 13, 21, 101])
NB = len(EDGES) - 1
PAL = [plt.get_cmap("turbo")(x)[:3] for x in np.linspace(0.08, 0.95, NB)]
CMAP = LinearSegmentedColormap.from_list("bins", [(0.0, PAL[0])] + [((i + 0.5) / NB, PAL[i]) for i in range(NB)] + [(1.0, PAL[-1])])
LENS, GLASS = np.array(to_rgb("#3A3F47")), np.array(to_rgb("#9CC3E8"))


def tbin(t):
    return np.clip(np.searchsorted(EDGES, np.asarray(t), side="right") - 1, 0, NB - 1)


def tc(t):
    """step -> colour coordinate, piecewise linear inside the bins (bin centre = the bin's palette colour)."""
    t = np.clip(np.asarray(t, np.float64), 0, 100)
    i = tbin(t)
    return (i + (t - EDGES[i]) / (EDGES[i + 1] - EDGES[i])) / NB


def tq(t):
    return (tbin(t) + 0.5) / NB


# the path band keeps the v2.2 gradient (linear in the step); only the scene skin uses the binned multi-hue palette


def skin_image(rgb, hit, tf, roi, alpha=0.78):
    f = rgb.astype(np.float32) / 255
    lum = (f @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    tint = CMAP(tq(tf))[..., :3].astype(np.float32)
    col = np.clip((1 - alpha) * f + alpha * tint * (0.50 + 0.70 * lum), 0, 1)
    ghost = 0.80 + 0.15 * lum * np.ones(3, np.float32)
    faded = 0.60 * f + 0.40
    out = np.where((roi & (tf >= 0))[..., None], col, np.where(roi[..., None], ghost, faded))
    return np.where(hit[..., None], out, 1.0)


def draw_glyphs(ax, g, cams, body_cols, shift=None, edge_lw=0.3, zorder=6, outline=None):
    """painter-sorted solid camera models: faces of all selected cameras, far to near; kind 0/1 = body colour, 2 = lens, 3 = glass."""
    polys, cols, eds, depth = [], [], [], []
    for ci, cam in enumerate(cams):
        for j in range(g["xy"].shape[1]):
            if not g["vis"][cam, j]:
                continue
            p = g["xy"][cam, j, :g["nv"][j]] + (0 if shift is None else shift[ci])
            k = g["kind"][j]
            base = np.array(body_cols[ci]) if k in (0, 1) else (LENS if k == 2 else GLASS)
            c = np.clip(base * g["shade"][cam, j] + (0.12 if k == 3 else 0.0), 0, 1)
            polys.append(p); cols.append(c); eds.append(np.clip(base * 0.45, 0, 1) if outline is None else outline[ci]); depth.append(g["depth"][cam, j])
    o = np.argsort(-np.array(depth))
    ax.add_collection(PolyCollection([polys[i] for i in o], facecolors=[cols[i] for i in o], edgecolors=[eds[i] for i in o],
                                     linewidths=edge_lw, joinstyle="round", zorder=zorder))


def G(z, prefix):
    return {k: z[f"{prefix}{k}"] for k in ("xy", "nv", "kind", "depth", "vis", "shade")}


def left_panel(fig, a, z, ins, skin, shown, rank, pick):
    H, W = z["rgb"].shape[:2]
    img = C.down(skin_image(skin["rgb_ss"], skin["hit_ss"], skin["tfirst_ss"], skin["roi_ss"]), int(skin["ss"]))
    ax = C.ax_in(fig, 0, 0, C.LEFT_W, C.FIG_H)
    ax.imshow(img, extent=(0, W, H, 0), interpolation="lanczos")
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    cxy, ct = z["smooth_xy"], z["smooth_t"]
    C.draw_band(ax, cxy, ct, lw=1.5)
    # camera models along the trajectory: executed positions on the band near the target steps (else snapped onto the band)
    oc, gt = z["on_curve"], G(z, "glyph_traj_")
    dstep = int(ins["step"])
    used, shifts, cols = [], [], []
    for T in a.cams:
        cand = [s for s in range(max(0, T - 7), min(101, T + 8)) if oc[s] and abs(s - dstep) > 6]
        s = min(cand, key=lambda s: abs(s - T)) if cand else T
        sh = np.zeros(2)
        if not cand:
            q = cxy[np.argmin(((cxy - z["traj_xy"][s]) ** 2).sum(1))]
            sh = q - z["traj_xy"][s]
        used.append(s); shifts.append(sh); cols.append(C.TRAJ(s / 100.0)[:3])
    order = np.argsort([-gt["depth"][s].mean() for s in used])
    draw_glyphs(ax, gt, [used[i] for i in order], [cols[i] for i in order], shift=[shifts[i] for i in order], edge_lw=0.3)
    # decision step: ring on the band + light zoom box
    cur = z["cand_cur_xy"][0]
    ax.add_patch(Circle(cur, radius=W * 0.009, fc="none", ec=C.GOLD, lw=1.3, zorder=9))
    gc = G(z, "glyph_cand_")                                            # dashed box around the candidate positions in the main view
    pts = np.concatenate([gc["xy"][m].reshape(-1, 2) for m in shown] + [cur[None]])
    lo_, hi_ = pts.min(0) - W * 0.015, pts.max(0) + W * 0.015
    box = np.array([[lo_[0], lo_[1]], [hi_[0], lo_[1]], [hi_[0], hi_[1]], [lo_[0], hi_[1]]])
    ax.add_patch(Polygon(box, closed=True, fc="none", ec=(0.36, 0.38, 0.44, 0.75), lw=0.55, ls=(0, (2.5, 1.5)), zorder=8))
    # magnifier
    iw = a.inset_w
    ih = iw * ins["rgb_ss"].shape[0] / ins["rgb_ss"].shape[1]
    ix, iy = 0.06, 0.06
    ia = C.ax_in(fig, ix, iy, iw, ih)
    iimg = C.down(skin_image(ins["rgb_ss"], ins["hit_ss"], ins["tfirst_ss"], ins["roi_ss"]), int(ins["ss"]))
    hI, wI = iimg.shape[:2]
    ia.imshow(iimg, extent=(0, wI, hI, 0), interpolation="lanczos")
    ia.set_xlim(0, wI); ia.set_ylim(hI, 0)
    C.frame(ia, "#5B6270", 0.6)
    keep = ins["smooth_t"] <= int(ins["step"]) + 1e-6                   # the path so far (steps 0 .. decision step)
    C.draw_band(ia, ins["smooth_xy"][keep], ins["smooth_t"][keep], lw=1.8)
    gi = G(ins, "glyph_")
    cams = sorted(shown, key=lambda m: -gi["depth"][m].mean())
    draw_glyphs(ia, gi, cams, [to_rgb(C.GOLD) if m == pick else (0.96, 0.96, 0.97) for m in cams], edge_lw=0.35, zorder=8,
                outline=[to_rgb(C.GOLD_D) if m == pick else (0.25, 0.27, 0.30) for m in cams])
    ia.add_patch(Circle(ins["cur_center_xy"][0], radius=wI * 0.010, fc=C.GOLD, ec="white", lw=0.6, zorder=7.5))
    # badges: up-right of each camera model, pushed apart
    ctr = []
    for m in sorted(shown, key=lambda m: rank[m]):
        pts = gi["xy"][m][gi["vis"][m]].reshape(-1, 2)
        ctr.append(np.array([pts[:, 0].max() + wI * 0.012, pts[:, 1].min() - hI * 0.01]))
    bp = C.place_badges(np.array(ctr), None, wI * 0.055)
    bp[:, 0] = np.clip(bp[:, 0], wI * 0.03, wI * 0.97); bp[:, 1] = np.clip(bp[:, 1], hI * 0.08, hI * 0.92)
    for m, b in zip(sorted(shown, key=lambda m: rank[m]), bp):
        C.badge(ia, b[0], b[1], rank[m], m == pick, size=4.6, zorder=30)
    ia.text(0.985, 0.035, f"Step {dstep}: candidate views", transform=ia.transAxes, fontsize=5.3, color=C.GOLD_D, fontweight="bold",
            ha="right", va="bottom", zorder=40, bbox=dict(boxstyle="round,pad=0.15,rounding_size=0.2", fc=(1, 1, 1, 0.88), ec="none"))
    to_fig = lambda p: (p[0] / W * C.LEFT_W, p[1] / H * C.FIG_H)  # noqa: E731
    for (bxp, cx, cy) in ((box[0], ix + iw, iy), (box[3], ix + iw, iy + ih)):                     # box corners: top-left, bottom-left
        bx_, by_ = to_fig(bxp)
        fig.add_artist(plt.Line2D([cx / C.FIG_W, bx_ / C.FIG_W], [1 - cy / C.FIG_H, 1 - by_ / C.FIG_H], color=(0.36, 0.38, 0.44, 0.7),
                                  lw=0.5, ls=(0, (2.5, 1.5)), zorder=25))
    # legends: path gradient (step along the trajectory) + 8 discrete bins (step at which a surface is first seen)
    bw, bh = 0.86, 0.055
    bx, by = C.LEFT_W - bw - 0.05, C.FIG_H - 0.17
    pb = C.ax_in(fig, bx, by - 0.24, bw, 0.035)
    pb.imshow(C.TRAJ(np.linspace(0, 1, 256))[None], aspect="auto"); pb.set_xticks([]); pb.set_yticks([])
    for sp in pb.spines.values():
        sp.set_visible(False)
    C.txt(fig, bx, by - 0.24 - 0.02, "Path, step 0", fontsize=4.8, color=C.INK, ha="left", va="bottom")
    C.txt(fig, bx + bw, by - 0.24 - 0.02, "100", fontsize=4.8, color=C.INK, ha="right", va="bottom")
    for i in range(NB):
        r = C.ax_in(fig, bx + i * bw / NB, by, bw / NB, bh)
        r.imshow(np.array(PAL[i])[None, None], aspect="auto"); r.set_xticks([]); r.set_yticks([])
        for sp in r.spines.values():
            sp.set_color("white"); sp.set_linewidth(0.4)
    for i, e in enumerate(EDGES):
        C.txt(fig, bx + i * bw / NB, by + bh + 0.02, str(100 if e == 101 else e), fontsize=4.8, color=C.INK, ha="center", va="top")
    C.txt(fig, bx, by - 0.025, "Surface first seen at step", fontsize=4.8, color=C.INK, ha="left", va="bottom")
    cs = np.cumsum(skin["curve"])
    info = {"camera_model_steps": used, "camera_model_snap_px": [round(float(np.linalg.norm(s)), 1) for s in shifts],
            "bin_edges": EDGES.tolist(), "bin_area_share": [round(float(skin["curve"][a_:b_].sum()), 3) for a_, b_ in zip(EDGES[:-1], EDGES[1:])],
            "roi_seen_by": {str(t): round(float(cs[t]), 3) for t in (0, 2, 5, 10, 20, 100)}}
    return info, to_fig(cur)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", default="redeemer_s3_v33_az128")
    ap.add_argument("--inset", default="redeemer_s3_v33_az128_t2_v33")
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--cams", type=int, nargs="+", default=[30, 45, 60, 80, 100])
    ap.add_argument("--inset_w", type=float, default=1.42)
    ap.add_argument("--tag", default="v33")
    a = ap.parse_args()
    z = np.load(os.path.join(C.W1, "left", a.left + ".npz"))
    ins = np.load(os.path.join(C.W1, "inset", a.inset + ".npz"))
    skin = np.load(os.path.join(C.W1, "skin", "redeemer_s3_V3-T0-D1_v3.npz"))
    zs = np.load(os.path.join(C.W1, "step", f"redeemer_s3_t{a.step}.npz"))
    pick = int(zs["pick"])
    shown = [int(m) for m in np.argsort(-zs["scores"])[:4]]
    rank = {m: i + 1 for i, m in enumerate(shown)}
    fig = plt.figure(figsize=(C.FIG_W, C.FIG_H))
    fig.patch.set_facecolor("white")
    li, cam_in = left_panel(fig, a, z, ins, skin, shown, rank, pick)
    ri, anchor = C.right_panel(fig, zs, shown, rank, pick, gt=True)
    yb, xv = 0.035, C.RIGHT_X - 0.03
    xs_ = [cam_in[0], cam_in[0], xv, xv, anchor["x"] - 0.03]
    ys_ = [cam_in[1] - 0.06, yb, yb, anchor["y"], anchor["y"]]
    fig.add_artist(plt.Line2D([v / C.FIG_W for v in xs_], [1 - v / C.FIG_H for v in ys_], color=C.GOLD, lw=0.9, solid_joinstyle="round", zorder=30))
    fig.add_artist(plt.Line2D([(anchor["x"] - 0.028) / C.FIG_W], [1 - anchor["y"] / C.FIG_H], color=C.GOLD, marker=">", ms=3.4, mew=0, ls="none", zorder=31))
    base = os.path.join(C.OUT, f"fig1_teaser_{a.tag}")
    fig.savefig(base + ".pdf", dpi=600)
    fig.savefig(base + ".png", dpi=600)
    plt.close(fig)
    json.dump({"variant": "v3.3", "left": a.left, "inset": a.inset, "step": a.step, "pick": pick, "shown_by_rank": shown, "left_info": li, "right": ri},
              open(base + ".json", "w"), indent=1)
    print(base, json.dumps(li))


if __name__ == "__main__":
    main()
