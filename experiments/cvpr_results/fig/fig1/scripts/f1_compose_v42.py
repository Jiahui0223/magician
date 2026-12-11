"""Fig. 1 teaser V4.2 (user, 2026-11-14): compact mosaic like V4b (the page is filled, no floating islands), five scenes in blue-dominant
views (most of the visible surface first seen within the first 20 steps), straight seams with a common slight slant (f1_v42_layout).
Each tile = real render of a Table 1 V3-T0-D1 episode at the tile's own aspect, 4-colour first-seen skin (v3.5 colours), path band in the
matched gradient (f1_palette), DSLR cameras at on-curve steps (round-robin per colour), light page-level sky gradient behind the meshes.
  --pick : choose the camera steps per tile -> work_dirs/cvpr_results/figs/fig1/v42_cams.json (then f1_render_cams --palette pal4 --tag v42)
  default: compose. CPU only. Output: experiments/cvpr_results/fig/fig1/layout/fig1_teaser_<tag>.{png,pdf,json}"""
import argparse, json, os
import numpy as np
import f1_compose_v21 as C
import f1_palette as FP
import f1_v42_layout as L
from f1_compose_v34 import skin4
from matplotlib.patches import Polygon
from matplotlib.colors import to_rgb
import matplotlib.patheffects as pe

C.TRAJ = FP.traj_cmap()
plt = C.plt
PAL4 = FP.pal4_rgb()
TILES = {"A": ("alhambra_s1", "alhambra_s1_v42_az045", "Alhambra"), "B": ("dunnottar_s2", "dunnottar_s2_v42_az270", "Dunnottar"),
         "C": ("pantheon_s1", "pantheon_s1_v42_az315", "Pantheon"), "D": ("eiffel_s2", "eiffel_s2_v42_az045", "Eiffel Tower"),
         "E": ("redeemer_s0", "redeemer_s0_v42_az045", "Christ the Redeemer")}
LT = dict(path_effects=[pe.withStroke(linewidth=0.8, foreground=(1, 1, 1, 0.85))])
EDGES, PURE = FP.EDGES, (10, 35.5, 60.5, 85.5)


def legend_box(a):
    return a.legend_x - 0.05, a.legend_y - 0.02, a.legend_w + 0.10, 0.52


def pick(a):
    out = {}
    lx, ly, lw, lh = legend_box(a)
    for s, (case, left, _) in TILES.items():
        z = np.load(os.path.join(C.W1, "left", left + ".npz"))
        m = json.loads(str(z["meta"]))
        H, W = m["size"]
        x0, y0, w, h = L.bbox(s)
        p = z["traj_xy"] / np.array([W, H]) * np.array([w, h]) + np.array([x0, y0])
        ok = z["on_curve"] & z["traj_vis"] & L.inside(s, p, a.margin_seam)
        ok &= ~((p[:, 0] > lx) & (p[:, 0] < lx + lw) & (p[:, 1] > ly) & (p[:, 1] < ly + lh))
        cands = [sorted([t for t in range(e0, min(e1, 101)) if ok[t]], key=lambda t: abs(t - pc)) for e0, e1, pc in zip(EDGES[:-1], EDGES[1:], PURE)]
        sel = []
        for _ in range(2):
            for cand in cands:
                for t in cand:
                    if t not in sel and all(np.linalg.norm(p[t] - p[q]) >= a.min_d for q in sel):
                        sel.append(t)
                        break
        size = a.cam_ref * m["margin"] * m["rad"] / min(w, h)
        out[s] = {"left": left, "steps": sorted(sel), "size": round(size, 2)}
        print(s, left, "steps", sorted(sel), "size", round(size, 2))
    json.dump(out, open(os.path.join(C.W1, "v42_cams.json"), "w"), indent=1)


def tile(fig, s, a):
    case, left, label = TILES[s]
    z = np.load(os.path.join(C.W1, "left", left + ".npz"))
    sk = np.load(os.path.join(C.W1, "skin", f"{case}_V3-T0-D1_v42.npz"))
    H, W = z["rgb"].shape[:2]
    x0, y0, w, h = L.bbox(s)
    ax = fig.add_axes([x0 / L.FIG_W, 1 - (y0 + h) / L.FIG_H, w / L.FIG_W, h / L.FIG_H])
    edges = np.array(EDGES)
    ss = int(sk["ss"])
    img = C.down(skin4(sk["rgb_ss"], sk["hit_ss"], sk["tfirst_ss"], sk["roi_ss"], edges), ss)
    al = sk["hit_ss"].astype(np.float32).reshape(img.shape[0], ss, img.shape[1], ss).mean((1, 3))[..., None]
    top, bot = np.array(to_rgb(a.sky_top)), np.array(to_rgb(a.sky_bottom))
    fy = ((np.arange(img.shape[0]) / img.shape[0]) * h + y0) / L.FIG_H
    bg = (top[None] * (1 - fy[:, None]) + bot[None] * fy[:, None])[:, None, :]
    img = np.clip(img - (1 - al) * (1 - bg), 0, 1)
    ax.imshow(img, extent=(0, W, H, 0), interpolation="lanczos")
    C.draw_band(ax, z["smooth_xy"], z["smooth_t"], lw=a.band_lw)
    cp = os.path.join(C.W1, "cams", f"{left}_main_v42.npz")
    if os.path.exists(cp):
        ax.imshow(np.clip(np.load(cp)["rgba"], 0, 1), extent=(0, W, H, 0), interpolation="lanczos", zorder=6)
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    clip = Polygon((L.region(s) - np.array([x0, y0])) / np.array([w, h]) * np.array([W, H]), closed=True, transform=ax.transData)
    for art in ax.get_children():
        if hasattr(art, "set_clip_path") and art is not ax.patch:
            art.set_clip_path(clip)
    curve = np.asarray(sk["curve"], np.float64)
    return {"left": left, "bin_area_share": [round(float(curve[e0:e1].sum()), 3) for e0, e1 in zip(edges[:-1], edges[1:])]}


def legend(fig, a):
    bx, by, bw = a.legend_x, a.legend_y, a.legend_w
    pb = C.ax_in(fig, bx, by + 0.10, bw, 0.032)
    pb.imshow(C.TRAJ(np.linspace(0, 1, 256))[None], aspect="auto"); pb.axis("off")
    C.txt(fig, bx, by + 0.085, "Path, step 0", fontsize=4.8, color=C.INK, ha="left", va="bottom", zorder=20, **LT)
    C.txt(fig, bx + bw, by + 0.085, "100", fontsize=4.8, color=C.INK, ha="right", va="bottom", zorder=20, **LT)
    nb = len(EDGES) - 1
    yb = by + 0.29
    for i in range(nb):
        r_ = C.ax_in(fig, bx + i * bw / nb, yb, bw / nb, 0.05)
        r_.imshow(np.array(PAL4[i])[None, None], aspect="auto"); r_.set_xticks([]); r_.set_yticks([])
        for sp in r_.spines.values():
            sp.set_color("white"); sp.set_linewidth(0.5)
        C.txt(fig, bx + (i + 0.5) * bw / nb, yb + 0.068, f"{EDGES[i]}–{min(EDGES[i + 1] - 1, 100)}", fontsize=4.8, color=C.INK, ha="center", va="top", zorder=20, **LT)
    C.txt(fig, bx, yb - 0.02, "Surface first seen at step", fontsize=4.8, color=C.INK, ha="left", va="bottom", zorder=20, **LT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick", action="store_true")
    ap.add_argument("--min_d", type=float, default=0.22)
    ap.add_argument("--margin_seam", type=float, default=0.10)
    ap.add_argument("--cam_ref", type=float, default=4.8 * 2.62 / (0.85 * 62.9) * 0.75)
    ap.add_argument("--band_lw", type=float, default=1.25)
    ap.add_argument("--sky_top", default="#E3EAF3")
    ap.add_argument("--sky_bottom", default="#F3F5F8")
    ap.add_argument("--legend_x", type=float, default=1.22)
    ap.add_argument("--legend_y", type=float, default=0.03)
    ap.add_argument("--legend_w", type=float, default=1.04)
    ap.add_argument("--labels", type=int, default=1)
    ap.add_argument("--tag", default="v42")
    a = ap.parse_args()
    if a.pick:
        return pick(a)
    fig = plt.figure(figsize=(L.FIG_W, L.FIG_H), dpi=600)
    fig.patch.set_facecolor("white")
    info = {s: tile(fig, s, a) for s in "ABCDE"}
    ov = fig.add_axes([0, 0, 1, 1], zorder=10)
    ov.set_xlim(0, L.FIG_W); ov.set_ylim(L.FIG_H, 0); ov.axis("off"); ov.patch.set_alpha(0)
    for sm in L.seams():
        ov.plot(sm[:, 0], sm[:, 1], color="white", lw=L.GAP * 72, solid_capstyle="projecting")
    legend(fig, a)
    if a.labels:
        H = L.FIG_H
        pos = {"A": (0.07, H - 0.06, "left"), "B": (L.vx(1, 0) - 0.07, 0.17, "right"), "C": (L.vx(0, H) + 0.07, H - 0.06, "left"),
               "D": (L.vx(2, H) - 0.06, H - 0.06, "right"), "E": (L.FIG_W - 0.06, H - 0.06, "right")}
        for s, (x, y, ha) in pos.items():
            C.txt(fig, x, y, TILES[s][2], fontsize=5.0, color=C.INK, fontstyle="italic", ha=ha, va="bottom", zorder=20, **LT)
    base = os.path.join(C.OUT, f"fig1_teaser_{a.tag}")
    fig.savefig(base + ".pdf", dpi=600)
    fig.savefig(base + ".png", dpi=600)
    plt.close(fig)
    json.dump({"variant": a.tag, "inputs": vars(a), "tiles": info}, open(base + ".json", "w"), indent=1)
    print(base, json.dumps(info))


if __name__ == "__main__":
    main()
