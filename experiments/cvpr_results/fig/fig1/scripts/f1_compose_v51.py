"""Fig. 1 teaser V5-1 / V5-2 (user 2026-11-16, after fig1_teaser_v5): one mosaic of four tiles, no numbers.
  left  : V4.9 tile A (Alhambra s1, with the V4.9 legend at its top-left) and tile D (Eiffel s2), unchanged; D is moved left so that
          its left seam is A's right seam (both seams have the V4.2 slant, so a pure translation by vx(1) - vx(0) = 2.30 in).
  right : Neuschwanstein s3 (unseen Test scene; Cov@20 gain +0.181 = the median of the 27 unseen outdoor episodes), the WHOLE scene
          rendered like the left tiles (surface outside the evaluation ROI faded, never-observed ROI surface ghost grey), MAGICIAN on
          the top tile, Ours on the bottom tile, same camera (f1 az 90 / el 35, f1_v5_compare.py --tag v51wide), separated by a seam
          with the V4.9 middle-seam slant. Surface observed in steps 0-20:
            v5-1: real texture (the Fig. 6 look);
            v5-2: the blue 0-20 skin colour of the left tiles (skin4, same alpha), i.e. the right tiles show the left tiles' blue part.
          Title "Surface observed after the first 20 steps" in the 0-20 blue. Red ellipse = largest connected region seen by Ours and
          not by MAGICIAN (rule of fig1_teaser_v5), drawn on both tiles at the same place (same camera, same tile size).
CPU only (seen2scene env). Output: experiments/cvpr_results/fig/fig1/layout/fig1_teaser_v5-{1,2}.{png,pdf,json}"""
import argparse, json, os
import numpy as np
import f1_compose_v21 as C
import f1_compose_v49 as V
import f1_compose_v5 as V5
import f1_palette as FP
import f1_v42_layout as L
from matplotlib.patches import Ellipse, Polygon
import matplotlib.patheffects as pe

plt = C.plt
H, W = L.FIG_H, L.FIG_W
SH = L.vx(1, 0) - L.vx(0, 0)                                              # 2.30 in: D moves left onto A's right seam
_REG = {s: V5._region(s) for s in "AD"}                                  # V5 patched L.region / L.bbox on import: use the ORIGINAL
_BOX = {"D": V5._BBOX["D"]}                                              #   V4.2 geometry kept by V5
_BOX["A"] = (0.0, 0.0, L.vx(0, 0) + 0.06, H)                              # = original L.bbox("A") (x0 clamped at 0)
YL, YR = 1.375, 1.245                                                    # right seam between the two castle tiles (V4.9 middle-seam slant)
PAD = 0.06


def sx(y):
    return L.vx(2, np.asarray(y)) - SH                                   # D's right seam after the move (3.56 at the top, 3.42 at the bottom)


def region(slot):
    if slot == "A":
        return _REG["A"]
    if slot == "D":
        return _REG["D"] - np.array([SH, 0.0])
    if slot == "T":
        return np.array([[sx(0), 0], [W, 0], [W, YR], [sx(YL), YL]])
    return np.array([[sx(YL), YL], [W, YR], [W, H], [sx(H), H]])


def bbox(slot, pad=PAD):
    if slot == "A":
        return _BOX["A"]
    if slot == "D":
        x0, y0, w, h = _BOX["D"]
        return x0 - SH, y0, w, h
    x0 = float(sx(H)) - pad
    hh = YL + pad
    return (x0, 0.0, W - x0, hh) if slot == "T" else (x0, H - hh, W - x0, hh)


L.region, L.bbox = region, bbox
BLUE = np.asarray(FP.pal4_rgb()[0], np.float32)


def scene_image(z, which, mode, ctx=0.60):
    f = z["rgb_0"].astype(np.float32) / 255
    hit, roi, tf = z["hit_0"], z["roi_0"], z[f"tf{which}_0"]
    lum = (f @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    seen = roi & (tf >= 0) & (tf <= V5.STEP)
    col = f if mode == "tex" else np.clip(0.22 * f + 0.78 * BLUE * (0.50 + 0.70 * lum), 0, 1)   # = skin4 colour of the 0-20 bin
    ghost = 0.80 + 0.15 * lum * np.ones(3, np.float32)
    faded = ctx * f + (1 - ctx)                                           # left tiles: 0.60 (skin4); the dark forest -> lighter
    out = np.where(seen[..., None], col, np.where(roi[..., None], ghost, faded))
    return np.where(hit[..., None], out, 1.0), seen


def place(fig, slot, img_ss, hit_ss, ss, ell=None):
    """same handling as f1_compose_v49.tile (transparent page): Lanczos down on white, un-premultiply the edge pixels, clip to the tile."""
    img = C.down(img_ss, ss)
    al = hit_ss.astype(np.float32).reshape(img.shape[0], ss, img.shape[1], ss).mean((1, 3))[..., None]
    rgb_ = np.clip((img - (1 - al)) / np.maximum(al, 1e-3), 0, 1)
    img = np.concatenate([np.where(al > 1e-3, rgb_, 1.0), al], -1)
    x0, y0, w, h = L.bbox(slot)
    Hh, Ww = img.shape[:2]
    ax = fig.add_axes([x0 / W, 1 - (y0 + h) / H, w / W, h / H])
    ax.imshow(img, extent=(0, Ww, Hh, 0), interpolation="lanczos")
    if ell is not None:
        e = Ellipse((ell[0], ell[1]), ell[2], ell[3], fill=False, ec=V5.RED, lw=1.0, zorder=7)
        e.set_path_effects([pe.Stroke(linewidth=1.9, foreground="white"), pe.Normal()])
        ax.add_patch(e)
    ax.set_xlim(0, Ww); ax.set_ylim(Hh, 0); ax.axis("off")
    clip = Polygon((L.region(slot) - np.array([x0, y0])) / np.array([w, h]) * np.array([Ww, Hh]), closed=True, transform=ax.transData)
    for art in ax.get_children():
        if hasattr(art, "set_clip_path") and art is not ax.patch:
            art.set_clip_path(clip)
    return ax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="tex", choices=("tex", "blue"))
    ap.add_argument("--band_lw", type=float, default=1.25)
    ap.add_argument("--occ_alpha", type=float, default=0.32)
    ap.add_argument("--occ_min_px", type=float, default=10.0)
    ap.add_argument("--legend_x", type=float, default=0.10)                 # V4.9 legend, unchanged
    ap.add_argument("--legend_y", type=float, default=0.03)
    ap.add_argument("--legend_w", type=float, default=1.04)
    ap.add_argument("--castle", default="neuschwanstein_s3_v51wide_b")   # margin 0.72, target shift (0, -9, 0): castle inside both tiles
    ap.add_argument("--ctx", type=float, default=0.45, help="weight of the real texture outside the ROI (left tiles 0.60)")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    a.tag = a.tag or {"tex": "fig1_teaser_v5-1", "blue": "fig1_teaser_v5-2"}[a.mode]
    a.bg, a.sky_top, a.sky_bottom = "transparent", "#E3EAF3", "#F3F5F8"
    fig = plt.figure(figsize=(W, H), dpi=600)
    fig.patch.set_alpha(0.0)
    info = {s: V.tile(fig, s, a) for s in "AD"}
    z = np.load(os.path.join(V5.CMP, a.castle + ".npz"))
    ss = int(json.loads(str(z["meta"]))["ss"])
    img_m, seen_m = scene_image(z, "m", a.mode, a.ctx)
    img_o, seen_o = scene_image(z, "o", a.mode, a.ctx)
    ell, ell_share = V5.ours_only_ellipse(seen_o, seen_m, z["roi_0"], ss)
    for slot, img in (("T", img_m), ("B", img_o)):
        x0, y0, w, h = L.bbox(slot)
        assert abs(img.shape[1] / ss / w - 600) < 1.5 and abs(img.shape[0] / ss / h - 600) < 1.5, (slot, img.shape, w, h)
        place(fig, slot, img, z["hit_0"], ss, ell)
    ov = fig.add_axes([0, 0, 1, 1], zorder=10)
    ov.set_xlim(0, W); ov.set_ylim(H, 0); ov.axis("off"); ov.patch.set_alpha(0)
    lw = L.GAP * 72
    ov.plot([L.vx(0, -0.05), L.vx(0, H + 0.05)], [-0.05, H + 0.05], color="white", lw=lw, solid_capstyle="projecting")
    ov.plot([sx(-0.05), sx(H + 0.05)], [-0.05, H + 0.05], color="white", lw=lw, solid_capstyle="projecting")
    ov.plot([float(sx(YL)), W + 0.05], [YL, YR], color="white", lw=lw, solid_capstyle="projecting")
    V.legend(fig, a)
    lab = dict(fontsize=5.0, color=C.INK, zorder=20, **V.LT)
    C.txt(fig, float(L.vx(0, 0.17)) - 0.07, 0.17, "Alhambra", fontstyle="italic", ha="right", va="bottom", **lab)        # V4.9 rule
    C.txt(fig, float(sx(0.17)) - 0.07, 0.17, "Eiffel Tower", fontstyle="italic", ha="right", va="bottom", **lab)
    C.txt(fig, W - 0.07, 0.17, "Neuschwanstein Castle", fontstyle="italic", ha="right", va="bottom", **lab)
    xl = lambda y: float(sx(y)) + 0.09                                    # noqa: E731  left inset of the right tiles
    C.txt(fig, xl(0.17), 0.17, f"Surface observed after the first {V5.STEP} steps", fontsize=5.6, fontweight="bold",
          color=tuple(BLUE), ha="left", va="bottom", zorder=20, path_effects=[pe.withStroke(linewidth=1.0, foreground=(1, 1, 1, 0.9))])
    C.txt(fig, xl(0.33), 0.33, "MAGICIAN", fontsize=5.4, fontweight="bold", ha="left", va="bottom", **{k: v for k, v in lab.items() if k != "fontsize"})
    yb = YL + 0.17
    C.txt(fig, xl(yb), yb, "Ours", fontsize=5.4, fontweight="bold", ha="left", va="bottom", **{k: v for k, v in lab.items() if k != "fontsize"})
    base = os.path.join(C.OUT, a.tag)
    fig.savefig(base + ".pdf", dpi=600, transparent=True)
    fig.savefig(base + ".png", dpi=600, transparent=True)
    plt.close(fig)
    roi = z["roi_0"]
    rec = {"mode": a.mode, "castle": a.castle, "ellipse_display_px": ell, "ellipse_region_share_of_frame": round(ell_share, 4),
           "visible_roi_seen_by_20": {"mag": round(float(seen_m.sum() / roi.sum()), 3), "ours": round(float(seen_o.sum() / roi.sum()), 3)},
           "cov20_official": {"mag": float(z["cov_mag"][V5.STEP]), "ours": float(z["cov_ours"][V5.STEP])}}
    json.dump({"variant": a.tag, "inputs": vars(a), "tiles": info, "right": rec}, open(base + ".json", "w"), indent=1, default=str)
    print(base, json.dumps(rec, default=str))


if __name__ == "__main__":
    main()
