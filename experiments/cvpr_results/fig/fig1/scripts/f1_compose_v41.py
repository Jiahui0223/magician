"""Fig. 1 teaser V4.1 (user, 2026-11-14: content-aware, free layout instead of fixed S seams): five scenes as floating 'islands'.
Each scene is rendered with an organic island crop around its evaluation box (f1_render_left --crop, display only; the first-observation
test still uses the real full-mesh depth, f1_skin), so its own silhouette is the tile boundary. Islands are placed by hand according to
their shape (wide sites in the middle column, the two towers on the right), may overlap (draw order = depth), and cast a soft shadow on
a light sky gradient. Each island keeps the left-panel look: 4-colour first-seen skin (v3.5 colours), path band in the matched gradient,
DSLR cameras at on-curve steps (2 per colour where possible). One shared transparent legend.
  --pick : choose the camera steps per island and write work_dirs/cvpr_results/figs/fig1/v41_cams.json (then f1_render_cams --tag v41)
  default: compose. CPU only. Output: experiments/cvpr_results/fig/fig1/layout/fig1_teaser_<tag>.{png,pdf,json}"""
import argparse, json, os
import numpy as np
import f1_compose_v21 as C
import f1_palette as FP
from f1_compose_v34 import skin4
from matplotlib.colors import to_rgb
import matplotlib.patheffects as pe
from PIL import Image, ImageFilter

C.TRAJ = FP.traj_cmap()
plt = C.plt
PAL4 = FP.pal4_rgb()
FIG_W, FIG_H = 6.875, 2.62
# island: case, left npz, page box (x, y, w, h inches; must match the render size aspect), label, label anchor (x, y, ha)
ISL = {
    "dunnottar": ("dunnottar_s2", "dunnottar_s2_v41_az225", (2.25, 0.00, 2.60, 1.60), "Dunnottar", (4.70, 0.10, "right")),
    "alhambra": ("alhambra_s1", "alhambra_s1_v41_az135", (0.00, 0.118, 2.75, 2.502), "Alhambra", (0.08, 2.55, "left")),
    "pantheon": ("pantheon_s1", "pantheon_s1_v41_az000", (2.40, 1.05, 2.55, 1.57), "Pantheon", (2.62, 2.55, "left")),
    "eiffel": ("eiffel_s2", "eiffel_s2_v41_az090", (4.60, 0.00, 1.15, 2.62), "Eiffel Tower", (5.18, 2.55, "center")),
    "redeemer": ("redeemer_s0", "redeemer_s0_v41_az315", (5.48, -0.06, 1.40, 2.557), "Christ the Redeemer", (6.80, 2.55, "right")),
}
ORDER = ["dunnottar", "alhambra", "pantheon", "eiffel", "redeemer"]           # back to front
LEGEND = (0.10, 0.05, 1.12)                                                    # x, y, width (inches): top-left sky
LT = dict(path_effects=[pe.withStroke(linewidth=0.8, foreground=(1, 1, 1, 0.85))])
EDGES, PURE = FP.EDGES, (10, 35.5, 60.5, 85.5)


def page_xy(z, box):
    H, W = json.loads(str(z["meta"]))["size"]
    x, y, w, h = box
    return z["traj_xy"] / np.array([W, H]) * np.array([w, h]) + np.array([x, y])


def pick(a):
    out = {}
    lx, ly, lw = LEGEND
    for key, (case, left, box, _, _) in ISL.items():
        z = np.load(os.path.join(C.W1, "left", left + ".npz"))
        m = json.loads(str(z["meta"]))
        p = page_xy(z, box)
        x, y, w, h = box
        ok = z["on_curve"] & z["traj_vis"]
        ok &= (p[:, 0] > x + 0.08) & (p[:, 0] < x + w - 0.08) & (p[:, 1] > y + 0.08) & (p[:, 1] < y + h - 0.08)
        ok &= ~((p[:, 0] < lx + lw + 0.1) & (p[:, 1] < ly + 0.55))
        cands = [sorted([t for t in range(e0, min(e1, 101)) if ok[t]], key=lambda t: abs(t - pc)) for e0, e1, pc in zip(EDGES[:-1], EDGES[1:], PURE)]
        sel = []
        for _ in range(2):
            for cand in cands:
                for t in cand:
                    if t not in sel and all(np.linalg.norm(p[t] - p[q]) >= a.min_d for q in sel):
                        sel.append(t)
                        break
        size = a.cam_ref * m["margin"] * m["rad"] / min(w, h)
        out[key] = {"left": left, "steps": sorted(sel), "size": round(size, 2)}
        print(key, left, "steps", sorted(sel), "size", round(size, 2))
    json.dump(out, open(os.path.join(C.W1, "v41_cams.json"), "w"), indent=1)


def island(fig, key, cams, a, zorder):
    case, left, box, label, lab = ISL[key]
    z = np.load(os.path.join(C.W1, "left", left + ".npz"))
    sk = np.load(os.path.join(C.W1, "skin", f"{case}_V3-T0-D1_v41.npz"))
    H, W = z["rgb"].shape[:2]
    x, y, w, h = box
    ax = fig.add_axes([x / FIG_W, 1 - (y + h) / FIG_H, w / FIG_W, h / FIG_H], zorder=zorder)
    ax.patch.set_alpha(0)
    edges = np.array(EDGES)
    ss = int(sk["ss"])
    img = C.down(skin4(sk["rgb_ss"], sk["hit_ss"], sk["tfirst_ss"], sk["roi_ss"], edges), ss)
    al = sk["hit_ss"].astype(np.float32).reshape(img.shape[0], ss, img.shape[1], ss).mean((1, 3))
    rgb = np.where(al[..., None] > 1e-3, (img - (1 - al[..., None])) / np.maximum(al[..., None], 1e-3), 1.0)   # un-premultiply (white)
    # soft shadow: blurred silhouette, offset down-right
    sh = Image.fromarray((al * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(a.shadow_blur * W / w))
    sh = np.asarray(sh).astype(np.float32) / 255 * a.shadow_alpha
    dx, dy = a.shadow_dx * W / w, a.shadow_dy * H / h
    ax.imshow(np.dstack([np.full(sh.shape + (3,), 0.18), sh]), extent=(dx, W + dx, H + dy, dy), interpolation="bilinear", zorder=1)
    ax.imshow(np.dstack([np.clip(rgb, 0, 1), al]), extent=(0, W, H, 0), interpolation="lanczos", zorder=2)
    C.draw_band(ax, z["smooth_xy"], z["smooth_t"], lw=a.band_lw)
    cm_ = os.path.join(C.W1, "cams", f"{left}_main_v41.npz")
    if os.path.exists(cm_):
        ax.imshow(np.clip(np.load(cm_)["rgba"], 0, 1), extent=(0, W, H, 0), interpolation="lanczos", zorder=6)
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    if a.labels:
        C.txt(fig, lab[0], lab[1], label, fontsize=5.2, color=C.INK, fontstyle="italic", ha=lab[2], va="bottom", zorder=100, **LT)
    curve = np.asarray(sk["curve"], np.float64)
    return {"left": left, "box": box, "bin_area_share": [round(float(curve[e0:e1].sum()), 3) for e0, e1 in zip(edges[:-1], edges[1:])],
            "cams": cams.get(key, {}).get("steps")}


def legend(fig, a):
    bx, by, bw = LEGEND
    pb = fig.add_axes([bx / FIG_W, 1 - (by + 0.10 + 0.032) / FIG_H, bw / FIG_W, 0.032 / FIG_H], zorder=90)
    pb.imshow(C.TRAJ(np.linspace(0, 1, 256))[None], aspect="auto"); pb.axis("off")
    C.txt(fig, bx, by + 0.085, "Path, step 0", fontsize=4.8, color=C.INK, ha="left", va="bottom", zorder=100, **LT)
    C.txt(fig, bx + bw, by + 0.085, "100", fontsize=4.8, color=C.INK, ha="right", va="bottom", zorder=100, **LT)
    nb = len(EDGES) - 1
    yb = by + 0.29
    for i in range(nb):
        r_ = fig.add_axes([(bx + i * bw / nb) / FIG_W, 1 - (yb + 0.05) / FIG_H, bw / nb / FIG_W, 0.05 / FIG_H], zorder=90)
        r_.imshow(np.array(PAL4[i])[None, None], aspect="auto"); r_.set_xticks([]); r_.set_yticks([])
        for sp in r_.spines.values():
            sp.set_color("white"); sp.set_linewidth(0.5)
        C.txt(fig, bx + (i + 0.5) * bw / nb, yb + 0.068, f"{EDGES[i]}–{min(EDGES[i + 1] - 1, 100)}", fontsize=4.8, color=C.INK, ha="center", va="top", zorder=100, **LT)
    C.txt(fig, bx, yb - 0.02, "Surface first seen at step", fontsize=4.8, color=C.INK, ha="left", va="bottom", zorder=100, **LT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick", action="store_true")
    ap.add_argument("--min_d", type=float, default=0.22)
    ap.add_argument("--cam_ref", type=float, default=4.8 * 2.62 / (0.85 * 62.9) * 0.85 * 0.8)
    ap.add_argument("--band_lw", type=float, default=1.25)
    ap.add_argument("--shadow_blur", type=float, default=0.035)
    ap.add_argument("--shadow_alpha", type=float, default=0.30)
    ap.add_argument("--shadow_dx", type=float, default=0.02)
    ap.add_argument("--shadow_dy", type=float, default=0.05)
    ap.add_argument("--sky_top", default="#E3EAF3")
    ap.add_argument("--sky_bottom", default="#F7F8FA")
    ap.add_argument("--labels", type=int, default=1)
    ap.add_argument("--tag", default="v41")
    a = ap.parse_args()
    if a.pick:
        return pick(a)
    cp = os.path.join(C.W1, "v41_cams.json")
    cams = json.load(open(cp)) if os.path.exists(cp) else {}
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=600)
    bg = fig.add_axes([0, 0, 1, 1], zorder=-10)
    top, bot = np.array(to_rgb(a.sky_top)), np.array(to_rgb(a.sky_bottom))
    t = np.linspace(0, 1, 256)[:, None, None]
    bg.imshow(top * (1 - t) + bot * t, aspect="auto", extent=(0, 1, 1, 0)); bg.axis("off")
    info = {k: island(fig, k, cams, a, zorder=i) for i, k in enumerate(ORDER)}
    legend(fig, a)
    base = os.path.join(C.OUT, f"fig1_teaser_{a.tag}")
    fig.savefig(base + ".pdf", dpi=600)
    fig.savefig(base + ".png", dpi=600)
    plt.close(fig)
    json.dump({"variant": a.tag, "inputs": vars(a), "islands": info, "order": ORDER}, open(base + ".json", "w"), indent=1)
    print(base, json.dumps(info))


if __name__ == "__main__":
    main()
