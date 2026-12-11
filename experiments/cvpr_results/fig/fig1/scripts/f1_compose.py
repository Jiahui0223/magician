"""Fig. 1 (teaser) layout, drawn at true print size (CVPR \\textwidth = 6.875 in; fonts in printed pt). CPU only, reads:
  left : work_dirs/cvpr_results/figs/fig1/left/<LEFT>.npz   (f1_render_left.py: real render + projected executed trajectory)
  right: work_dirs/cvpr_results/figs/fig1/tiles/<case>.npz  (f1_render_tiles.py: real candidate-view RGB + the model's 4 depth hypotheses
         copied from the EXP9 Fig. 4 v4 sources; hypothesis 1 is shown in front, 2-4 as the cards behind it)
Left : right width = 4 : 2. Output: experiments/cvpr_results/fig/fig1/layout/fig1_teaser_<tag>.{png,pdf}
Usage: f1_compose.py [--left redeemer_s3_final_az135] [--cases c1 c2 c3 c4] [--stack 1|0] [--tag v1]"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
W1 = os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig1")
OUT = os.path.join(os.path.dirname(HERE), "layout")
for f in ("Regular", "Bold", "Italic"):
    p = f"/usr/share/fonts/liberation/LiberationSans-{f}.ttf"
    if os.path.exists(p):
        fm.fontManager.addfont(p)
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42})

INK = "#1F2328"
TRAJ = LinearSegmentedColormap.from_list("traj", ["#3D4BD8", "#8A3FD6", "#D93E9C", "#F06A3A", "#F2A900"])
DEPTH = plt.get_cmap("Spectral")
NOHIT = np.array([0.93, 0.94, 0.95])

FIG_W, FIG_H = 6.875, 2.62
GAP = 0.06
LEFT_W = (FIG_W - GAP) * 4 / 6
RIGHT_X = LEFT_W + GAP
RIGHT_W = FIG_W - RIGHT_X
HEAD_H = 0.13
COL_GAP, ROW_GAP = 0.04, 0.035


def ax_in(fig, x, y, w, h, **kw):
    """axes from inches, origin top-left."""
    return fig.add_axes([x / FIG_W, 1 - (y + h) / FIG_H, w / FIG_W, h / FIG_H], **kw)


def depth_rgb(d, v, vmin, vmax, up=12):
    rgb = DEPTH(np.clip((d - vmin) / (vmax - vmin), 0, 1))[..., :3]
    rgb[~v] = NOHIT
    return np.repeat(np.repeat(rgb, up, 0), up, 1)                      # nearest-neighbour upsampling: crisp in every PDF viewer


def left_panel(fig, name, n_frus=10):
    z = np.load(os.path.join(W1, "left", name + ".npz"))
    rgb, al = z["rgb"].astype(np.float32) / 255, (z["alpha"].astype(np.float32) / 255)[..., None]
    img = rgb * al + 1.0 * (1 - al)
    H, W = img.shape[:2]
    ax = ax_in(fig, 0, 0, LEFT_W, FIG_H)
    ax.imshow(img, extent=(0, W, H, 0), interpolation="lanczos")
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    px_per_pt = W / (LEFT_W * 72)
    # trajectory: dense segments coloured by time; a soft dark under-stroke keeps it readable on sky and on vegetation
    sxy, svis = z["seg_xy"], z["seg_vis"]
    S = sxy.shape[1]
    segs = np.stack([sxy[:, :-1], sxy[:, 1:]], 2).reshape(-1, 2, 2)
    tt = (np.arange(100)[:, None] + np.linspace(0, 1, S)[None, :-1]).reshape(-1) / 100
    vis = (svis[:, :-1] & svis[:, 1:]).reshape(-1)
    cols = TRAJ(tt)
    cols[~vis, 3] = 0.35
    ax.add_collection(LineCollection(segs, colors=(0.08, 0.09, 0.12, 0.30), linewidths=2.9, capstyle="round", joinstyle="round", zorder=3))
    ax.add_collection(LineCollection(segs, colors=(1, 1, 1, 0.55), linewidths=2.2, capstyle="round", joinstyle="round", zorder=3.5))
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=1.45, capstyle="round", joinstyle="round", zorder=4))
    txy = z["traj_xy"]
    ax.scatter(txy[:, 0], txy[:, 1], s=1.6, c=TRAJ(np.arange(101) / 100), edgecolors="none", zorder=4.5)
    # camera frustums every n_frus steps
    fx = z["frus_xy"]
    polys, ecol, fcol, rays = [], [], [], []
    for t in range(0, 101, n_frus):
        p = fx[t]
        c = TRAJ(t / 100)
        polys.append(p[1:])
        fcol.append((*c[:3], 0.28)); ecol.append((*c[:3], 1.0))
        for i in range(1, 5):
            rays.append((p[0], p[i], c))
    ax.add_collection(LineCollection([[a, b] for a, b, _ in rays], colors=[(*c[:3], 1.0) for *_, c in rays], linewidths=0.55, zorder=5))
    ax.add_collection(PolyCollection(polys, facecolors=fcol, edgecolors=ecol, linewidths=0.7, zorder=5.5))
    # start marker
    ax.scatter([txy[0, 0]], [txy[0, 1]], s=16, facecolors="white", edgecolors=TRAJ(0.0), linewidths=1.1, zorder=6)
    # legend (top-left, on the white background): step colour bar + coverage at both ends of the episode
    cov = z["cov"]
    bx, by, bw, bh = 0.10, 0.17, 0.85, 0.055
    cb = ax_in(fig, bx, by, bw, bh)
    cb.imshow(TRAJ(np.linspace(0, 1, 256))[None], aspect="auto", extent=(0, 1, 0, 1))
    cb.set_xticks([]); cb.set_yticks([])
    for s in cb.spines.values():
        s.set_visible(False)
    fig.text(bx / FIG_W, 1 - (by - 0.035) / FIG_H, "Step 0", fontsize=5.6, color=INK, ha="left", va="bottom")
    fig.text((bx + bw) / FIG_W, 1 - (by - 0.035) / FIG_H, "100", fontsize=5.6, color=INK, ha="right", va="bottom")
    fig.text((bx + bw + 0.08) / FIG_W, 1 - (by + bh / 2) / FIG_H, f"Coverage {100 * cov[0]:.0f}% → {100 * cov[100]:.0f}%",
             fontsize=5.6, color=INK, ha="left", va="center")
    return {"left": name, "cov0": float(cov[0]), "cov100": float(cov[100]), "traj_visible_share": float(svis.mean()), "frustum_every": n_frus,
            "render_px": [int(H), int(W)], "ppi_print": float(W / LEFT_W)}


def right_panel(fig, cases, stack=False):
    n = len(cases)
    th = (FIG_H - HEAD_H - (n - 1) * ROW_GAP) / n                      # rows fill the height below the header
    tw = min((RIGHT_W - COL_GAP) / 2, th * 456 / 256)
    th = tw * 256 / 456
    x0 = RIGHT_X + (RIGHT_W - 2 * tw - COL_GAP) / 2
    y0 = HEAD_H + (FIG_H - HEAD_H - n * th - (n - 1) * ROW_GAP) / 2
    fig.text((x0 + tw / 2) / FIG_W, 1 - (y0 - 0.03) / FIG_H, "Real future view", fontsize=6.2, color=INK, ha="center", va="bottom")
    fig.text((x0 + tw + COL_GAP + tw / 2) / FIG_W, 1 - (y0 - 0.03) / FIG_H, "Imagined by ours", fontsize=6.2, color=INK,
             ha="center", va="bottom", fontweight="bold")
    info = []
    for r, case in enumerate(cases):
        z = np.load(os.path.join(W1, "tiles", case + ".npz"))
        y = y0 + r * (th + ROW_GAP)
        a = ax_in(fig, x0, y, tw, th)
        a.imshow(z["rgb_hi"], interpolation="lanczos")
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_linewidth(0.4); s.set_color("#9AA0A6")
        a.text(0.035, 0.07, "Outdoor" if case.startswith("outdoor") else "Indoor", transform=a.transAxes, fontsize=4.8, color=INK,
               ha="left", va="bottom", bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.25", fc=(1, 1, 1, 0.82), ec="none"))
        vmin, vmax = float(z["vmin"]), float(z["vmax"])
        x2 = x0 + tw + COL_GAP
        if stack:
            off_x, off_y, k_back = 0.028, 0.022, 3
            fw, fh = tw - k_back * off_x, th - k_back * off_y
            for k in range(k_back, 0, -1):                                   # cards behind: hypotheses 4, 3, 2
                b = ax_in(fig, x2 + k * off_x, y + (k_back - k) * off_y, fw, fh)
                b.imshow(depth_rgb(z["hyp_depth"][k], z["hyp_valid"][k], vmin, vmax), aspect="auto")
                b.set_xticks([]); b.set_yticks([])
                for s in b.spines.values():
                    s.set_linewidth(0.6); s.set_color("white")
                b.add_patch(Rectangle((0, 0), 1, 1, transform=b.transAxes, fc=(1, 1, 1, 0.25), ec="none"))
            f = ax_in(fig, x2, y + k_back * off_y, fw, fh)
        else:
            f = ax_in(fig, x2, y, tw, th)
        f.imshow(depth_rgb(z["hyp_depth"][0], z["hyp_valid"][0], vmin, vmax), aspect="auto")
        f.set_xticks([]); f.set_yticks([])
        for s in f.spines.values():
            s.set_linewidth(0.7); s.set_color("white")
        m = json.loads(str(z["meta_json"]))
        u = z["unknown"]
        info.append({"case": case, "src": str(z["src"]), "unknown_share": float(u.mean()), "vmin": vmin, "vmax": vmax,
                     "unit": m.get("depth_unit", "scene units" if case.startswith("outdoor") else "m"), "front_hypothesis": 1,
                     "behind": [2, 3, 4] if stack else []})
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", default="redeemer_s3_in075_az135")
    ap.add_argument("--cases", nargs="+", default=["outdoor_colosseum_s1_t0", "outdoor_alhambra_s4_t0", "indoor_TbHJrupSAjP_L2_S2_t10",
                                                   "indoor_oLBMNvg9in8_L2_S50_t10"])
    ap.add_argument("--stack", type=int, default=0)
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    fig.patch.set_facecolor("white")
    li = left_panel(fig, a.left)
    ri = right_panel(fig, a.cases, bool(a.stack))
    # thin divider between the two halves
    fig.add_artist(plt.Line2D([(LEFT_W + GAP / 2) / FIG_W] * 2, [0.06, 0.94], color="#D0D4D9", lw=0.5))
    base = os.path.join(OUT, f"fig1_teaser_{a.tag}")
    fig.savefig(base + ".pdf", dpi=600)
    fig.savefig(base + ".png", dpi=600)
    plt.close(fig)
    json.dump({"figure_in": [FIG_W, FIG_H], "left_right_ratio": "4:2", "left": li, "right": ri}, open(base + ".json", "w"), indent=1)
    print(base, json.dumps(li))


if __name__ == "__main__":
    main()
