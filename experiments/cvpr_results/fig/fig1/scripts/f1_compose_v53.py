"""Fig. 1 teaser V5-3 (user 2026-11-17, from V5-2 = layout/fig1_teaser_v5-2, blue mode).
  left  : two more scenes -> the four V4.9 tiles A Alhambra | B Dunnottar / C Pantheon | D Eiffel Tower with everything of V4.9
          unchanged (renders, skins, path bands, camera models, seams, legend, scene-name rule). The V4.9 page geometry is scaled by S
          (default 0.89) so that the four tiles leave a right column for the castle; the path band width is scaled by S as well, fonts
          are not (printed pt).
  right : Neuschwanstein s3, same render and camera as V5-2 (neuschwanstein_s3_v51wide_b, f1 az 90 / el 35), WITHOUT background:
          only the evaluation-ROI surface is drawn -- observed by step 20 = the 0-20 blue skin colour of V5-2, not yet observed = the
          ghost grey of the never-seen surface; everything outside the ROI (forest, hill) is not drawn. Both panels = the same crop
          (union of the two ROI masks) at the same scale and the same x. MAGICIAN on top, "Seen2Map (Ours)" below (user wording).
          Title "Surface observed after the first 20 steps" in the 0-20 blue, as V5-2.
  ellipse: rule of V5 (largest connected region of ROI surface seen by Ours and not by MAGICIAN, f1_compose_v5.ours_only_ellipse),
          pure red, no white halo (user 2026-11-16, Fig. 6 v5), on both panels.
  castle scale c and position are chosen by rule, not by hand: the largest c (steps of 0.01), then the smallest top offset, such that
          (i) every castle pixel lies inside its tile >= MARGIN from the seams and the page edge, (ii) a seam with the V4.9 middle-seam
          slant fits between the two castles with the same margin, (iii) no castle pixel and no ellipse point is within 1 pt of a text
          box, (iv) each ellipse lies inside its tile.
CPU only (seen2scene env). Output: experiments/cvpr_results/fig/fig1/layout/fig1_teaser_v5-3.{png,pdf,json}"""
import argparse, json, os
import numpy as np
import f1_v42_layout as L

W, H0 = L.FIG_W, L.FIG_H                                                 # V4.9 page: 6.875 x 2.62 in
REG0 = {s: L.region(s) for s in "ABCD"}                                  # original V4.2 / V4.9 geometry, captured BEFORE any patch
BOX0 = {s: np.array(L.bbox(s)) for s in "ABCD"}
SEAMS0 = L.seams()                                                       # A|BC, BC|D, D|E, B/C
(XA, YA), (XB, YB) = L._cross(0), L._cross(1)
K_MID = (YB - YA) / (XB - XA)                                            # V4.9 middle-seam slope (dy/dx)

import f1_compose_v21 as C  # noqa: E402
import f1_compose_v49 as V  # noqa: E402
import f1_compose_v5 as V5  # noqa: E402  (patches L.region / L.bbox on import; overridden below)
import f1_palette as FP  # noqa: E402
from matplotlib.patches import Ellipse, Polygon  # noqa: E402
from matplotlib.path import Path  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from PIL import Image  # noqa: E402

plt = C.plt
BLUE = np.asarray(FP.pal4_rgb()[0], np.float32)
DPI = 600
PT = 1 / 72


def vx0(i, y):
    return L.TOPS[i] - L.SLANT * np.asarray(y) / H0


class Geo:
    def __init__(self, S):
        self.S, self.H = S, H0 * S

    def xr(self, y):                                                     # D's right seam (scaled)
        return self.S * vx0(2, np.asarray(y) / self.S)

    def set_seam(self, a):
        """right middle seam y = a + K_MID * x; yL = its crossing with D's right seam, yR = at the page edge."""
        self.a = a
        y = a + K_MID * float(self.xr(a))
        for _ in range(30):
            y = a + K_MID * float(self.xr(y))
        self.yL, self.yR = y, a + K_MID * W

    def region(self, s):
        if s in REG0:
            return REG0[s] * self.S
        if s == "T":
            return np.array([[float(self.xr(0)), 0], [W, 0], [W, self.yR], [float(self.xr(self.yL)), self.yL]])
        return np.array([[float(self.xr(self.yL)), self.yL], [W, self.yR], [W, self.H], [float(self.xr(self.H)), self.H]])

    def bbox(self, s, pad=0.06):
        if s in BOX0:
            return tuple(BOX0[s] * self.S)
        p = self.region(s)
        x0, y0 = p[:, 0].min(), p[:, 1].min()
        return x0, y0, p[:, 0].max() - x0, p[:, 1].max() - y0


def castle_rgba(z, which, ss, mode="blue"):
    """full-resolution (ss x display) straight RGB + alpha: ROI surface only; observed by step STEP -> V5-2 blue skin colour (mode blue)
    or the real texture (mode tex = V5-1 look, user 2026-11-17 for V6-1)."""
    f = z["rgb_0"].astype(np.float32) / 255
    roi, tf = z["roi_0"], z[f"tf{which}_0"]
    lum = (f @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    seen = roi & (tf >= 0) & (tf <= V5.STEP)
    col = f if mode == "tex" else np.clip(0.22 * f + 0.78 * BLUE * (0.50 + 0.70 * lum), 0, 1)  # = f1_compose_v51.scene_image(mode)
    ghost = 0.80 + 0.15 * lum * np.ones(3, np.float32)
    rgb = np.where(seen[..., None], col, ghost)
    return rgb, roi.astype(np.float32), seen


def resample(rgb, al, size):
    """premultiplied Lanczos to (w, h) px, then un-premultiply; transparent px white (no dark fringe)."""
    pm = np.concatenate([rgb * al[..., None], al[..., None]], -1)
    out = [np.asarray(Image.fromarray(np.ascontiguousarray(pm[..., k]), mode="F").resize(size, Image.LANCZOS), np.float32) for k in range(4)]
    pm = np.clip(np.stack(out, -1), 0, 1)
    pm[..., 3][pm[..., 3] < 0.02] = 0.0
    a = pm[..., 3:]
    return np.concatenate([np.where(a > 1e-3, np.clip(pm[..., :3] / np.maximum(a, 1e-3), 0, 1), 1.0), a], -1)


SIZE = {}


def text_boxes(texts):
    """(x0, y0, x1, y1) in page inches (y down) of each text; texts = [(x, y, s, kw)] drawn with va='bottom'; sizes measured once."""
    out = []
    for x, y, s, kw in texts:
        if s not in SIZE:
            fig = plt.figure(figsize=(2, 2), dpi=DPI)
            t = fig.text(0, 0, s, **{k: v for k, v in kw.items() if k in ("fontsize", "fontweight", "fontstyle")})
            bb = t.get_window_extent(fig.canvas.get_renderer())
            SIZE[s] = (bb.width / DPI, bb.height / DPI)
            plt.close(fig)
        w, h = SIZE[s]
        x0 = x - w if HA.get(s, "left") == "right" else x
        out.append((x0, y - h, x0 + w, y))
    return out


HA = {"Neuschwanstein Castle": "right"}


def poly_margin_ok(poly, pts, margin):
    """every point inside poly and >= margin from its edges."""
    if not Path(poly).contains_points(pts).all():
        return False
    d = np.full(len(pts), np.inf)
    for p0, p1 in zip(poly, np.roll(poly, -1, 0)):
        ab = p1 - p0
        t = np.clip(((pts - p0) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        d = np.minimum(d, np.linalg.norm(pts - (p0 + t[:, None] * ab), axis=1))
    return bool((d >= margin).all())


def ellipse_pts(e, x0, y0, sc):
    t = np.linspace(0, 2 * np.pi, 361)
    return np.stack([x0 + (e[0] + 0.5 * e[2] * np.cos(t)) * sc, y0 + (e[1] + 0.5 * e[3] * np.sin(t)) * sc], 1)


def labels(g, a):
    """(x, y, text, kw) of the right-column texts; y = bottom of the text box (va='bottom'), V5-2 offsets."""
    ink = dict(color=C.INK, zorder=20, **V.LT)
    xl = lambda y: float(g.xr(y)) + 0.09                                  # noqa: E731  left inset of the right tiles (V5-2)
    yb = g.yL + 0.17
    return [(xl(0.17), 0.17, f"Surface observed after the first {V5.STEP} steps",
             dict(fontsize=5.6, fontweight="bold", color=tuple(BLUE), zorder=20, path_effects=[pe.withStroke(linewidth=1.0, foreground=(1, 1, 1, 0.9))])),
            (xl(0.33), 0.33, "MAGICIAN", dict(fontsize=5.4, fontweight="bold", **ink)),
            (W - 0.07, 0.33, "Neuschwanstein Castle", dict(fontsize=5.0, fontstyle="italic", **ink)),
            (xl(yb), yb, "Seen2Map (Ours)", dict(fontsize=5.4, fontweight="bold", **ink))]


def place_castles(g, al_full, ss, ell, a):
    """rule search (docstring): largest c, then smallest top offset t1. Returns the placement dict."""
    hpx, wpx = al_full.shape[0] // ss, al_full.shape[1] // ss                # display px at c = 1 (600 dpi)
    m = a.margin + L.GAP / 2
    for c in np.round(np.arange(a.c_max, 0.50, -0.01), 2):
        tw, th = int(round(wpx * c)), int(round(hpx * c))
        al = resample(np.zeros(al_full.shape + (3,), np.float32), al_full, (tw, th))[..., 3]
        ys, xs = np.nonzero(al > 0.02)
        cw, ch, sc = tw / DPI, th / DPI, tw / wpx / DPI                   # sc: inches per c=1 display px
        yb0 = g.H - a.bottom - ch                                         # bottom castle: as low as allowed
        colx = np.unique(xs)
        bot = np.full(tw, -1); np.maximum.at(bot, xs, ys); bot = bot[colx]
        top = np.full(tw, th); np.minimum.at(top, xs, ys); top = top[colx]
        sub = np.arange(len(xs))[::7]
        for t1 in np.arange(0.20, 0.80, 0.005):
            if t1 + ch > yb0:
                break
            x0 = 0.5 * (float(g.xr(t1 + 0.5 * ch)) + W) - 0.5 * cw         # both castles at the same x, centred on the top castle's column
            pts = {"T": np.stack([x0 + (xs[sub] + 0.5) / DPI, t1 + (ys[sub] + 0.5) / DPI], 1),
                   "U": np.stack([x0 + (xs[sub] + 0.5) / DPI, yb0 + (ys[sub] + 0.5) / DPI], 1)}
            # (ii) seam: a + K x between the castles
            X = x0 + (colx + 0.5) / DPI
            lo = (t1 + (bot + 1) / DPI - K_MID * X).max() + m
            hi = (yb0 + top / DPI - K_MID * X).min() - m
            if lo > hi:
                continue
            mid = 0.5 * (lo + hi)                                         # V5-3: seam midway; --seam_search (V6): 11 heights in [lo, hi],
            seams = sorted(np.linspace(lo, hi, 11), key=lambda v: abs(v - mid)) if a.seam_search else [mid]   # nearest to midway first
            for sa in seams:
                g.set_seam(float(sa))
                # (i) inside the tiles with margin (page edges: margin a.margin)
                ok = all(poly_margin_ok(g.region(s), pts[s], m) for s in "TU")
                ok &= (pts["T"][:, 0].max() <= W - a.margin) and (pts["T"][:, 1].min() >= a.margin)
                if not ok:
                    continue
                # (iii) text clearance (castle pixels + ellipse), (iv) ellipse inside the tile
                tb = text_boxes([(x, y, s_, kw) for x, y, s_, kw in labels(g, a)])
                bad = False
                for (bx0, by0, bx1, by1) in tb:
                    bx0, by0, bx1, by1 = bx0 - PT, by0 - PT, bx1 + PT, by1 + PT
                    for s, yy in (("T", t1), ("U", yb0)):
                        c0, c1 = int(np.floor((bx0 - x0) * DPI)), int(np.ceil((bx1 - x0) * DPI))
                        r0, r1 = int(np.floor((by0 - yy) * DPI)), int(np.ceil((by1 - yy) * DPI))
                        c0, c1, r0, r1 = max(c0, 0), min(c1, tw), max(r0, 0), min(r1, th)
                        if c1 > c0 and r1 > r0 and al[r0:r1, c0:c1].max() > 0.02:
                            bad = True
                        if ell is not None:
                            ep = ellipse_pts(ell, x0, yy, sc)
                            if ((ep[:, 0] > bx0) & (ep[:, 0] < bx1) & (ep[:, 1] > by0) & (ep[:, 1] < by1)).any():
                                bad = True
                if ell is not None:
                    bad |= not all(poly_margin_ok(g.region(s), ellipse_pts(ell, x0, yy, sc), L.GAP / 2 + 0.01) for s, yy in (("T", t1), ("U", yb0)))
                if bad:
                    continue
                return {"c": float(c), "px": (tw, th), "x0": x0, "y_top": t1, "y_bot": yb0, "w_in": cw, "h_in": ch, "sc": sc,
                        "seam_a": g.a, "seam_yL": g.yL, "seam_yR": g.yR, "text_boxes": tb}
    raise SystemExit("no castle placement satisfies the rule")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=0.89, help="S: V4.9 left geometry scale (page height 2.62 S)")
    ap.add_argument("--castle", default="neuschwanstein_s3_v51wide_b")   # = V5-2 render (margin 0.72, target shift (0, -9, 0))
    ap.add_argument("--c_max", type=float, default=1.0, help="largest castle scale tried (1 = V5-2 size)")
    ap.add_argument("--margin", type=float, default=0.03, help="castle clearance from seams / page edge (in, beyond half the seam)")
    ap.add_argument("--bottom", type=float, default=0.05, help="bottom castle: clearance above the page bottom (in); >= margin + GAP / 2 (edge check)")
    ap.add_argument("--band_lw", type=float, default=None, help="default 1.25 x S (V4.9 band scaled with the tiles)")
    ap.add_argument("--tag", default="fig1_teaser_v5-3")
    ap.add_argument("--castle_mode", default="blue", choices=("blue", "tex"), help="observed castle surface: 0-20 blue skin (V5-3 / V6) or real texture (V6-1)")
    ap.add_argument("--seam_search", action="store_true", help="V6: also try other seam heights between the castles (default: midway only = V5-3)")
    ap.add_argument("--tile", nargs="*", default=None, help="slot=left:skin:gamma overrides (f1_compose_v49.set_tile), e.g. tile-B candidates")
    ap.add_argument("--tile_name", nargs="*", default=[], help="slot=Scene Name for overridden tiles")
    ap.add_argument("--cam_tag", nargs="*", default=[], help="slot=tag of the camera-model render (default v48 = V4.9)")
    ap.add_argument("--out_dir", default=None, help="default layout/")
    a = ap.parse_args()
    S = a.scale
    g = Geo(S)
    # V4.9 tile / legend settings (f1_compose_v49 defaults), legend box scaled with the tile it sits on
    a.occ_alpha, a.occ_min_px, a.bg = 0.32, 10.0, "transparent"
    a.band_lw = a.band_lw if a.band_lw is not None else round(1.25 * S, 4)
    a.legend_x, a.legend_y, a.legend_w = 0.10 * S, 0.03 * S, 1.04 * S
    L.region, L.bbox = g.region, g.bbox                                   # V.tile() places and clips the tiles with these
    L.FIG_H = C.FIG_H = g.H                                               # page height for V.tile / C.ax_in / C.txt
    assert L.FIG_W == C.FIG_W == W

    z = np.load(os.path.join(V5.CMP, a.castle + ".npz"))
    meta = json.loads(str(z["meta"]))
    ss = int(meta["ss"])
    rgb_m, al, seen_m = castle_rgba(z, "m", ss, a.castle_mode)
    rgb_o, _, seen_o = castle_rgba(z, "o", ss, a.castle_mode)
    roi = z["roi_0"]
    ell, ell_share = V5.ours_only_ellipse(seen_o, seen_m, roi, ss)      # display px (600 dpi, c = 1), full frame
    ys, xs = np.nonzero(roi)                                               # crop = ROI bbox (both panels share roi_0), 4 display px pad
    assert ys.min() > 0 and xs.min() > 0 and ys.max() < roi.shape[0] - 1 and xs.max() < roi.shape[1] - 1, "ROI touches the render frame"
    r0, r1 = max(ys.min() // ss - 4, 0) * ss, min(ys.max() // ss + 5, roi.shape[0] // ss) * ss
    c0, c1 = max(xs.min() // ss - 4, 0) * ss, min(xs.max() // ss + 5, roi.shape[1] // ss) * ss
    crop = (slice(r0, r1), slice(c0, c1))
    ell_c = (ell[0] - c0 // ss, ell[1] - r0 // ss, ell[2], ell[3]) if ell else None
    P = place_castles(g, al[crop], ss, ell_c, a)
    print("castle", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in P.items() if k != "text_boxes"})

    fig = plt.figure(figsize=(W, g.H), dpi=DPI)
    fig.patch.set_alpha(0.0)
    V.set_tile(a.tile)
    cam_tag = dict(x.split("=", 1) for x in a.cam_tag)
    info = {}
    for s in "ABCD":
        V.CAM_TAG = cam_tag.get(s, "v48")
        info[s] = V.tile(fig, s, a)
    V.CAM_TAG = "v48"
    tw, th = P["px"]
    for s, rgb, yy in (("T", rgb_m, P["y_top"]), ("U", rgb_o, P["y_bot"])):
        img = resample(rgb[crop], al[crop], (tw, th))
        ax = C.ax_in(fig, P["x0"], yy, P["w_in"], P["h_in"])
        ax.imshow(img, extent=(0, tw, th, 0), interpolation="lanczos")
        if ell_c is not None:
            f = tw / (al[crop].shape[1] // ss)
            ax.add_patch(Ellipse((ell_c[0] * f, ell_c[1] * f), ell_c[2] * f, ell_c[3] * f, fill=False, ec=V5.RED, lw=1.0, zorder=7, clip_on=False))
        ax.set_xlim(0, tw); ax.set_ylim(th, 0); ax.axis("off"); ax.patch.set_alpha(0)
    ov = fig.add_axes([0, 0, 1, 1], zorder=10)
    ov.set_xlim(0, W); ov.set_ylim(g.H, 0); ov.axis("off"); ov.patch.set_alpha(0)
    lw = L.GAP * 72
    for sm in SEAMS0:                                                    # A|BC, BC|D, D|right, B/C (scaled)
        ov.plot(sm[:, 0] * S, sm[:, 1] * S, color="white", lw=lw, solid_capstyle="projecting")
    ov.plot([float(g.xr(g.yL)), W + 0.05], [g.yL, g.yR + K_MID * 0.05], color="white", lw=lw, solid_capstyle="projecting")
    V.legend(fig, a)
    # scene names of the left tiles: V4.9 rule (0.07 in left of the tile's right seam, bottom 0.17 in below the tile top)
    lab = dict(fontsize=5.0, color=C.INK, fontstyle="italic", ha="right", va="bottom", zorder=20, **V.LT)
    tops = {s: float(g.region(s)[:, 1].min()) for s in "ABD"}
    tops["C"] = float(max(g.region("C")[:2, 1]))
    right = {"A": 0, "B": 1, "C": 1, "D": 2}
    names = {"A": "Alhambra", "B": "Dunnottar", "C": "Pantheon", "D": "Eiffel Tower"}
    names.update(dict(x.split("=", 1) for x in a.tile_name))
    for s in "ABCD":
        y_ = tops[s] + 0.17
        C.txt(fig, float(S * vx0(right[s], y_ / S)) - 0.07, y_, names[s], **lab)
    for x, y, s_, kw in labels(g, a):
        C.txt(fig, x, y, s_, ha=HA.get(s_, "left"), va="bottom", **kw)
    os.makedirs(a.out_dir or C.OUT, exist_ok=True)
    base = os.path.join(a.out_dir or C.OUT, a.tag)
    fig.savefig(base + ".pdf", dpi=DPI, transparent=True)
    fig.savefig(base + ".png", dpi=DPI, transparent=True)
    plt.close(fig)
    rec = {"castle": a.castle, "camera": {k: meta[k] for k in ("az", "el", "margin", "shift", "ss")}, "page_in": [W, round(g.H, 4)],
           "placement": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in P.items() if k != "text_boxes"},
           "ellipse_display_px_c1": ell_c, "ellipse_region_share_of_frame": round(ell_share, 4),
           "visible_roi_seen_by_20": {"mag": round(float(seen_m.sum() / roi.sum()), 3), "ours": round(float(seen_o.sum() / roi.sum()), 3)},
           "cov20_official_record_only": {"mag": float(z["cov_mag"][V5.STEP]), "ours": float(z["cov_ours"][V5.STEP])}}
    json.dump({"variant": a.tag, "inputs": vars(a), "tiles": info, "right": rec}, open(base + ".json", "w"), indent=1, default=str)
    print(base, json.dumps(rec, default=str))


if __name__ == "__main__":
    main()
