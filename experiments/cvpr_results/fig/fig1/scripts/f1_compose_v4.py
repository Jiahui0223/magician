"""Fig. 1 teaser V4 (user, 2026-11-14): collage of four left-panel-style scenes, no right panel. Each slot = real render of a Table 1
V3-T0-D1 episode with the 4-colour first-observation skin (v3.5 colours, bins 0-20 | 21-50 | 51-70 | 71-100), the executed path as one
gradient band in the matched colours (f1_palette) and DSLR camera models at on-curve steps (f1_v4_pick, f1_render_cams --palette pal4),
rendered at the slot's own aspect ratio and clipped by flowing seams (f1_v4_layout: two S curves + a wave in the middle column).
One shared transparent legend (v3.8 style) in the sky of slot D. CPU only.
Output: experiments/cvpr_results/fig/fig1/layout/fig1_teaser_<tag>.{png,pdf,json}"""
import argparse, json, os
import numpy as np
import f1_compose_v21 as C
import f1_palette as FP
import f1_v4_layout as L
from f1_compose_v34 import skin4
from matplotlib.patches import Polygon
import matplotlib.patheffects as pe
from matplotlib.colors import to_rgb

C.TRAJ = FP.traj_cmap()
plt = C.plt
PAL4 = FP.pal4_rgb()
SCENES = {"A": ("alhambra_s1", "Alhambra"), "B": ("pantheon_s1", "Pantheon"), "C": ("dunnottar_s2", "Dunnottar"), "D": ("redeemer_s0", "Christ the Redeemer")}
LT = dict(path_effects=[pe.withStroke(linewidth=0.8, foreground=(1, 1, 1, 0.85))])


def slot(fig, s, cams, a):
    case, label = SCENES[s]
    name = cams[s]["left"]
    z = np.load(os.path.join(C.W1, "left", name + ".npz"))
    sk = np.load(os.path.join(C.W1, "skin", f"{case}_V3-T0-D1_v4.npz"))
    cm = np.load(os.path.join(C.W1, "cams", f"{name}_main_v4.npz"))
    H, W = z["rgb"].shape[:2]
    x0, y0, w, h = L.bbox(s)
    ax = fig.add_axes([x0 / L.FIG_W, 1 - (y0 + h) / L.FIG_H, w / L.FIG_W, h / L.FIG_H])
    edges = np.array(FP.EDGES)
    img = C.down(skin4(sk["rgb_ss"], sk["hit_ss"], sk["tfirst_ss"], sk["roi_ss"], edges), int(sk["ss"]))
    if a.sky:                                                            # V4b: light sky gradient instead of white, so the seams show
        ss = int(sk["ss"])
        al = sk["hit_ss"].astype(np.float32).reshape(img.shape[0], ss, img.shape[1], ss).mean((1, 3))[..., None]
        top, bot = np.array(to_rgb(a.sky_top)), np.array(to_rgb(a.sky_bottom))
        fy = ((np.arange(img.shape[0]) / img.shape[0]) * h + y0) / L.FIG_H                 # page-level gradient: tiles line up
        bg = (top[None] * (1 - fy[:, None]) + bot[None] * fy[:, None])[:, None, :]
        img = np.clip(img - (1 - al) * (1 - bg), 0, 1)
    ax.imshow(img, extent=(0, W, H, 0), interpolation="lanczos")
    C.draw_band(ax, z["smooth_xy"], z["smooth_t"], lw=a.band_lw)
    rgba = cm["rgba"]
    ax.imshow(np.clip(rgba, 0, 1), extent=(0, W, H, 0), interpolation="lanczos", zorder=6)
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    poly = (L.region(s) - np.array([x0, y0])) / np.array([w, h]) * np.array([W, H])
    clip = Polygon(poly, closed=True, transform=ax.transData)
    for art in ax.get_children():
        if hasattr(art, "set_clip_path") and art is not ax.patch:
            art.set_clip_path(clip)
    curve = np.asarray(sk["curve"], np.float64)
    return {"left": name, "steps": cams[s]["steps"], "bin_area_share": [round(float(curve[e0:e1].sum()), 3) for e0, e1 in zip(edges[:-1], edges[1:])]}


def seams(fig):
    ov = fig.add_axes([0, 0, 1, 1], zorder=10)
    ov.set_xlim(0, L.FIG_W); ov.set_ylim(L.FIG_H, 0); ov.axis("off"); ov.patch.set_alpha(0)
    y = np.linspace(-0.02, L.FIG_H + 0.02, 400)
    lw = L.GAP * 72
    for f in (L.x1, L.x2):
        ov.plot(f(y), y, color="white", lw=lw, solid_capstyle="butt")
    xs = np.linspace(2.0, 5.4, 400)
    m = (xs > L.x1(L.yh(xs))) & (xs < L.x2(L.yh(xs)))
    ov.plot(xs[m], L.yh(xs[m]), color="white", lw=lw, solid_capstyle="round")
    return ov


def legend(fig, a):
    bx, by, bw = a.legend_x, a.legend_y, a.legend_w
    pb = C.ax_in(fig, bx, by + 0.10, bw, 0.032)
    pb.imshow(C.TRAJ(np.linspace(0, 1, 256))[None], aspect="auto"); pb.axis("off")
    C.txt(fig, bx, by + 0.085, "Path, step 0", fontsize=4.8, color=C.INK, ha="left", va="bottom", zorder=20, **LT)
    C.txt(fig, bx + bw, by + 0.085, "100", fontsize=4.8, color=C.INK, ha="right", va="bottom", zorder=20, **LT)
    nb = len(FP.EDGES) - 1
    yb = by + 0.29
    for i in range(nb):
        r_ = C.ax_in(fig, bx + i * bw / nb, yb, bw / nb, 0.05)
        r_.imshow(np.array(PAL4[i])[None, None], aspect="auto"); r_.set_xticks([]); r_.set_yticks([])
        for sp in r_.spines.values():
            sp.set_color("white"); sp.set_linewidth(0.5)
        C.txt(fig, bx + (i + 0.5) * bw / nb, yb + 0.068, f"{FP.EDGES[i]}–{min(FP.EDGES[i + 1] - 1, 100)}", fontsize=4.8, color=C.INK,
              ha="center", va="top", zorder=20, **LT)
    C.txt(fig, bx, yb - 0.02, "Surface first seen at step", fontsize=4.8, color=C.INK, ha="left", va="bottom", zorder=20, **LT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--band_lw", type=float, default=1.3)
    ap.add_argument("--labels", type=int, default=1, help="1 = small scene names")
    ap.add_argument("--legend_x", type=float, default=5.66)
    ap.add_argument("--legend_y", type=float, default=0.02)
    ap.add_argument("--legend_w", type=float, default=1.12)
    ap.add_argument("--sky", type=int, default=0, help="1 = light sky gradient behind the meshes (V4b)")
    ap.add_argument("--sky_top", default="#E3EAF3")
    ap.add_argument("--sky_bottom", default="#F3F5F8")
    ap.add_argument("--tag", default="v4")
    a = ap.parse_args()
    cams = json.load(open(os.path.join(C.W1, "v4_cams.json")))
    fig = plt.figure(figsize=(L.FIG_W, L.FIG_H), dpi=600)
    fig.patch.set_facecolor("white")
    info = {s: slot(fig, s, cams, a) for s in "ABCD"}
    seams(fig)
    legend(fig, a)
    if a.labels:
        pos = {"A": (0.07, 2.55, "left", "bottom"), "B": (4.80, 0.07, "right", "top"), "C": (2.55, 2.55, "left", "bottom"), "D": (6.80, 2.55, "right", "bottom")}
        for s, (x, y, ha, va) in pos.items():
            C.txt(fig, x, y, SCENES[s][1], fontsize=5.2, color=C.INK, fontstyle="italic", ha=ha, va=va, zorder=20, **LT)
    base = os.path.join(C.OUT, f"fig1_teaser_{a.tag}")
    fig.savefig(base + ".pdf", dpi=600)
    fig.savefig(base + ".png", dpi=600)
    plt.close(fig)
    json.dump({"variant": a.tag, "inputs": vars(a), "slots": info}, open(base + ".json", "w"), indent=1)
    print(base, json.dumps(info))


if __name__ == "__main__":
    main()
