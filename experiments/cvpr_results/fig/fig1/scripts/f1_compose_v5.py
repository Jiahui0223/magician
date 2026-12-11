"""Fig. 1 teaser V5 (user 2026-11-16; file name was fig6_teaser_v5 until 2026-11-17): merge the Fig. 6 comparison into the teaser.
  left  : the V4.9 tiles D (Eiffel Tower, Eiffel s2) and E (Christ the Redeemer, Redeemer s0), unchanged (same renders, skins, paths,
          cameras, labels), moved to the left edge; tile D gets a straight page edge (its render already covers that area).
          The V4.9 legend moves to the empty sky at the top-left of tile D (compact 2 x 2 layout of the four first-seen bins).
  right : MAGICIAN vs Ours, surface observed after the first 20 steps (Fig. 6 idea, real texture), same figure camera for both methods:
          * Eiffel Tower s2 from the SAME camera as tile D (skins eiffel_s2_V3-T0-D1_v42 and eiffel_s2_MAG-B_v5, f1_skin.py);
          * Neuschwanstein s3 (unseen Test scene; Cov@20 gain +0.181 = 13th of 27 unseen outdoor episodes, the median is +0.178),
            view az 90 / el 35 = the best of a 3 x 2 grid around the Fig. 6 view by the Fig. 6 rule (most visible ROI pixels seen by
            exactly one method, symmetric), f1_v5_compare.py.
          Observed by step 20 = real texture; ROI surface not yet observed = the same pale "ghost" grey as the never-seen surface of the
          left skins; outside the evaluation ROI = not drawn (Fig. 6 shows the ROI only).
          Red ellipse (rule, not hand-placed): the largest connected region of visible ROI surface observed by Ours but not by MAGICIAN
          (closing 9 px at display size), drawn on both panels of the pair.
          Numbers = official Cov@20 of the two Table 1 episodes (whole scene, not only this view).
CPU only (seen2scene env). Output: experiments/cvpr_results/fig/fig1/layout/<tag>.{png,pdf,json} (default fig1_teaser_v5)"""
import argparse, json, os
import numpy as np
from scipy import ndimage
import f1_compose_v21 as C
import f1_compose_v49 as V
import f1_palette as FP
import f1_v42_layout as L
from matplotlib.patches import Ellipse
import matplotlib.patheffects as pe

plt = C.plt
H = L.FIG_H
X0D = L.bbox("D")[0]                                                    # 4.50: left edge of the tile-D render
XR = L.FIG_W - X0D                                                       # 2.375: right edge of the moved tile E
_region = L.region
_BBOX = {s_: L.bbox(s_) for s_ in "DE"}                                    # original render boxes, computed BEFORE patching


def region(slot):
    if slot == "D":
        p = np.array([[X0D, 0], [L.vx(2, 0), 0], [L.vx(2, H), H], [X0D, H]])
    else:
        p = _region(slot)
    return p - np.array([X0D, 0.0])


def bbox(slot, pad=0.06):
    assert pad == 0.06
    x0, y0, w, h = _BBOX[slot]
    return x0 - X0D, y0, w, h


L.region, L.bbox = region, bbox                                          # V.tile() places and clips the tiles with these
SKIN = os.path.join(C.W1, "skin")
CMP = os.path.join(C.W1, "compare")
STEP = 20
RED = "#E41A1C"
OURS_BLUE = FP.pal4_rgb()[0]


def ghost(f):
    lum = (f @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    return 0.80 + 0.15 * lum * np.ones(3, np.float32)                   # = never-seen ROI surface of the left skins (skin4)


def panel(rgb8, roi, tf, ss):
    """RGBA at display size: ROI surface observed by step STEP in real texture, the rest of the ROI ghost grey, non-ROI transparent."""
    f = rgb8.astype(np.float32) / 255
    seen = roi & (tf >= 0) & (tf <= STEP)
    rgb = np.where(seen[..., None], f, ghost(f))
    a = roi.astype(np.float32)
    pm = np.concatenate([rgb * a[..., None], a[..., None]], -1)          # premultiplied, then Lanczos down, then un-premultiply
    out = []
    from PIL import Image
    for c in range(4):
        im = Image.fromarray(np.ascontiguousarray(pm[..., c], dtype=np.float32), mode="F")
        out.append(np.asarray(im.resize((pm.shape[1] // ss, pm.shape[0] // ss), Image.BOX), dtype=np.float32))   # box = exact ss x ss mean, no ringing at the cut-out edge
    pm = np.clip(np.stack(out, -1), 0, 1)
    pm[..., 3][pm[..., 3] < 0.02] = 0.0
    al = pm[..., 3:]
    rgb = np.where(al > 1e-3, np.clip(pm[..., :3] / np.maximum(al, 1e-3), 0, 1), 1.0)   # transparent px white (as the V4.9 tiles): no dark fringe from imshow interpolation
    return np.concatenate([rgb, al], -1), seen


def ours_only_ellipse(seen_o, seen_m, roi, ss, close_px=9):
    """largest connected region (display px) of ROI surface seen by Ours and not by MAGICIAN -> ellipse (cx, cy, w, h) around its bbox."""
    m = (seen_o & ~seen_m & roi).astype(np.float32)
    m = m.reshape(m.shape[0] // ss, ss, m.shape[1] // ss, ss).mean((1, 3)) > 0.5
    m = ndimage.binary_closing(m, structure=np.ones((3, 3)), iterations=close_px // 2 + 1)
    lab, n = ndimage.label(m)
    if n == 0:
        return None, 0.0
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    ys, xs = np.nonzero(lab == k)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    return (0.5 * (x0 + x1), 0.5 * (y0 + y1), 1.10 * (x1 - x0 + 1), 1.06 * (y1 - y0 + 1)), float(sizes[k - 1] / max(m.size, 1))


def crop_box(alpha, pad=4):
    ys, xs = np.nonzero(alpha > 0.02)
    return max(ys.min() - pad, 0), min(ys.max() + pad + 1, alpha.shape[0]), max(xs.min() - pad, 0), min(xs.max() + pad + 1, alpha.shape[1])


def load_pair(kind):
    if kind == "eiffel":
        so, sm = np.load(os.path.join(SKIN, "eiffel_s2_V3-T0-D1_v42.npz")), np.load(os.path.join(SKIN, "eiffel_s2_MAG-B_v5.npz"))
        assert str(so["left"]) == str(sm["left"]) == "eiffel_s2_v42_az045" and np.array_equal(so["hit_ss"], sm["hit_ss"])
        assert np.array_equal(so["roi_ss"], sm["roi_ss"])
        dpx = (np.abs(so["rgb_ss"].astype(np.int16) - sm["rgb_ss"].astype(np.int16)).max(-1) > 0).mean()
        assert dpx < 1e-3, dpx                                          # 0.03 %: texture-seam pixels, v42 rendered on a P100, v5 on an L40S;
        #                                                                 geometry (hit, ROI) identical -> both panels use the tile-D texture
        ss = int(so["ss"])
        rgb, roi, tfo, tfm = so["rgb_ss"], so["roi_ss"], so["tfirst_ss"], sm["tfirst_ss"]
        cov = (np.asarray(sm["cov"]), np.asarray(so["cov"]))
        name, px_per_in = "Eiffel Tower", 600.0                         # same scale as tile D (render px / in)
    else:
        z = np.load(os.path.join(CMP, "neuschwanstein_s3_v5.npz"))
        ss = int(json.loads(str(z["meta"]))["ss"])
        rgb, roi, tfo, tfm = z["rgb_0"], z["roi_0"], z["tfo_0"], z["tfm_0"]
        cov = (np.asarray(z["cov_mag"]), np.asarray(z["cov_ours"]))
        name, px_per_in = "Neuschwanstein Castle", None
    pm, seen_m = panel(rgb, roi, tfm, ss)
    po, seen_o = panel(rgb, roi, tfo, ss)
    ell, share = ours_only_ellipse(seen_o, seen_m, roi, ss)
    r0, r1, c0, c1 = crop_box(np.maximum(pm[..., 3], po[..., 3]))
    pm, po = pm[r0:r1, c0:c1], po[r0:r1, c0:c1]
    ell = (ell[0] - c0, ell[1] - r0, ell[2], ell[3]) if ell else None
    vis = {k: round(float((s & roi).sum() / max(roi.sum(), 1)), 3) for k, s in (("mag", seen_m), ("ours", seen_o))}
    return {"mag": pm, "ours": po, "ell": ell, "ell_share": share, "cov20": (float(cov[0][STEP]), float(cov[1][STEP])), "name": name,
            "px_per_in": px_per_in, "visible_roi_seen_by_20": vis}


def show(fig, img, x, y, w, h, ell=None, zorder=5):
    ax = C.ax_in(fig, x, y, w, h)
    ax.imshow(img, extent=(0, img.shape[1], img.shape[0], 0), interpolation="lanczos")
    if ell is not None:
        e = Ellipse((ell[0], ell[1]), ell[2], ell[3], fill=False, ec=RED, lw=0.9, zorder=zorder + 2, clip_on=False)
        e.set_path_effects([pe.Stroke(linewidth=1.9, foreground="white"), pe.Normal()])
        ax.add_patch(e)
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0); ax.axis("off")
    ax.patch.set_alpha(0)
    return ax


LT = V.LT


def text_w(s_, size, weight="normal"):
    """width (in) of a text line in the figure font."""
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    fp = FontProperties(family=plt.rcParams["font.family"], weight=weight)
    return TextPath((0, 0), s_, size=size, prop=fp).get_extents().width / 72.0


def label(fig, x, y, s, **kw):
    kw = {"fontsize": 5.0, "color": C.INK, "zorder": 30, **LT, **kw}
    return C.txt(fig, x, y, s, **kw)


def legend_left(fig, x, y, w):
    """V4.9 legend content, compact: path gradient bar + four first-seen bins in a 2 x 2 grid (V4.9: one row of four)."""
    pb = C.ax_in(fig, x, y + 0.085, w, 0.03)
    pb.imshow(C.TRAJ(np.linspace(0, 1, 256))[None], aspect="auto"); pb.axis("off")
    label(fig, x, y + 0.075, "Path, step 0", fontsize=4.6, ha="left", va="bottom")
    label(fig, x + w, y + 0.075, "100", fontsize=4.6, ha="right", va="bottom")
    label(fig, x, y + 0.215, "Newly Covered", fontsize=4.6, ha="left", va="bottom")
    label(fig, x, y + 0.285, "Surfaces (Steps)", fontsize=4.6, ha="left", va="bottom")
    pal = FP.pal4_rgb()
    cw = 0.27
    for i in range(4):
        cx, cy = x + (i % 2) * cw, y + 0.32 + (i // 2) * 0.09
        r_ = C.ax_in(fig, cx, cy, 0.068, 0.045)
        r_.imshow(np.array(pal[i])[None, None], aspect="auto"); r_.set_xticks([]); r_.set_yticks([])
        for sp in r_.spines.values():
            sp.set_color("white"); sp.set_linewidth(0.5)
        e0, e1 = V.EDGES[i], min(V.EDGES[i + 1] - 1, 100)
        label(fig, cx + 0.088, cy + 0.0225, f"{e0}–{e1}", fontsize=4.6, ha="left", va="center")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--band_lw", type=float, default=1.25)
    ap.add_argument("--occ_alpha", type=float, default=0.32)
    ap.add_argument("--occ_min_px", type=float, default=10.0)
    ap.add_argument("--legend_x", type=float, default=0.05)
    ap.add_argument("--legend_y", type=float, default=0.03)
    ap.add_argument("--legend_w", type=float, default=0.52)
    ap.add_argument("--tag", default="fig1_teaser_v5")
    a = ap.parse_args()
    a.bg, a.sky_top, a.sky_bottom = "transparent", "#E3EAF3", "#F3F5F8"
    fig = plt.figure(figsize=(L.FIG_W, L.FIG_H), dpi=600)
    fig.patch.set_alpha(0.0)
    info = {s: V.tile(fig, s, a) for s in "DE"}
    ov = fig.add_axes([0, 0, 1, 1], zorder=10)
    ov.set_xlim(0, L.FIG_W); ov.set_ylim(L.FIG_H, 0); ov.axis("off"); ov.patch.set_alpha(0)
    ov.plot([L.vx(2, -0.05) - X0D, L.vx(2, H + 0.05) - X0D], [-0.05, H + 0.05], color="white", lw=L.GAP * 72, solid_capstyle="projecting")
    for s, nm in (("D", "Eiffel Tower"), ("E", "Christ the Redeemer")):        # V4.9 rule: 0.07 in left of the right edge, 0.17 in below the top
        xr = (L.vx(2, 0.17) - X0D) if s == "D" else XR
        label(fig, xr - 0.07, 0.17, nm, fontstyle="italic", ha="right", va="bottom")
    legend_left(fig, a.legend_x, a.legend_y, a.legend_w)
    # ---------------- right block
    E, N = load_pair("eiffel"), load_pair("neusch")
    RX0, RX1, TOP, BOT = XR + 0.13, L.FIG_W - 0.06, 0.32, 0.16
    label(fig, 0.5 * (RX0 + RX1), 0.115, f"Surface observed after the first {STEP} steps", fontsize=5.6, fontweight="bold", ha="center", va="bottom")
    # Eiffel: two tall panels side by side, at the scale of tile D (capped by the available height)
    eh_px, ew_px = E["mag"].shape[:2]
    sc = min(1.0 / E["px_per_in"], (H - TOP - BOT) / eh_px)
    ew, eh = ew_px * sc, eh_px * sc
    GAPP = 0.04
    ey = TOP + 0.5 * ((H - TOP - BOT) - eh)
    xs_e = [RX0, RX0 + ew + GAPP]
    for x, key in zip(xs_e, ("mag", "ours")):
        show(fig, E[key], x, ey, ew, eh, E["ell"] if key == "mag" else None)
    # Neuschwanstein: two wide panels stacked, in the remaining width
    nx0 = xs_e[1] + ew + 0.12
    nw_avail = RX1 - nx0
    nh_px, nw_px = N["mag"].shape[:2]
    VG = 0.17
    sc_n = min(nw_avail / nw_px, ((H - TOP - BOT) - VG) / 2 / nh_px)
    nw, nh = nw_px * sc_n, nh_px * sc_n
    nx = nx0 + 0.5 * (nw_avail - nw)
    ny = [TOP + 0.5 * ((H - TOP - BOT) - 2 * nh - VG), 0]
    ny[1] = ny[0] + nh + VG
    for y, key in zip(ny, ("mag", "ours")):
        show(fig, N[key], nx, y, nw, nh, N["ell"] if key == "mag" else None)
    # labels: method name at the top-left of every panel, Cov@20 under it; scene name above each pair
    meth = {"mag": "MAGICIAN", "ours": "Ours"}
    for P_, boxes in ((E, [(x, ey, ew, eh) for x in xs_e]), (N, [(nx, y, nw, nh) for y in ny])):
        for (x, y, w, h), key, cv in zip(boxes, ("mag", "ours"), P_["cov20"]):
            t1 = label(fig, x + 0.02, y - 0.035, meth[key], fontsize=5.2, fontweight="bold", ha="left", va="bottom",
                       color=C.INK if key == "mag" else OURS_BLUE)
            label(fig, x + 0.02 + text_w(meth[key], 5.2, "bold") + 0.035, y - 0.035, f"Cov@{STEP} = {cv:.2f}", fontsize=4.8, ha="left",
                  va="bottom", color=C.MUTED)
    label(fig, xs_e[0] + ew + 0.5 * GAPP, H - 0.035, E["name"], fontstyle="italic", ha="center", va="bottom")
    label(fig, nx + 0.5 * nw, H - 0.035, N["name"], fontstyle="italic", ha="center", va="bottom")
    base = os.path.join(C.OUT, a.tag)
    fig.savefig(base + ".pdf", dpi=600, transparent=True)
    fig.savefig(base + ".png", dpi=600, transparent=True)
    plt.close(fig)
    rec = {k: {kk: (vv if kk not in ("mag", "ours") else list(vv.shape)) for kk, vv in P_.items()} for k, P_ in (("eiffel_s2", E), ("neuschwanstein_s3", N))}
    json.dump({"variant": a.tag, "inputs": vars(a), "tiles": info, "right": rec}, open(base + ".json", "w"), indent=1, default=str)
    print(base, json.dumps({k: {"cov20 mag/ours": v["cov20"], "visible_roi_seen_by_20": v["visible_roi_seen_by_20"], "ell_share": round(v["ell_share"], 4)}
                            for k, v in rec.items()}))


if __name__ == "__main__":
    main()
