"""EXP9 Fig. 6 v5 -- composite + red highlight ellipses (seen2scene env, CPU only; no rendering, panels are read as PNG).
Columns (user 2026-11-16): Pisa s0 | Christ the Redeemer s0 | Eiffel Tower s2 | Manhattan Bridge s3 | Barts s0 | MP3D Scene 1 | MP3D Scene 2
  v3 panels (unchanged): pisa, redeemer, MP3D Scene 1 = oLBMNvg9in8 L2 S50 (fig6_v4/v3_kept/panels = fig6_v3_sources/panels)
  v3 indoor candidate panel (unchanged): MP3D Scene 2 = 8194nk5LbLH L0 S19 (fig6_v3_sources/indoor_candidates/panels; VALSEL)
  v5 panels (f6v5_render.py): eiffel s2, bridge s3, barts s0 (barts: back faces culled, as fig6_v4/interior_cull)
  optional variant (--with_castle): Neuschwanstein s3 as column 3 (fig6_v4 panel; it is also the Fig. 1 teaser scene)
Red ellipse (rows 2 and 3, same place in both rows; same camera within a column):
  ours_only = panel pixels where the Ours panel shows observed surface and the MAGICIAN panel shows none (white = no observed surface;
  a pixel is "surface" if any channel < 255; pure-white texture can only hide pixels, never create MAGICIAN-empty ones);
  close (3x3, CLOSE_IT iterations), keep the largest connected region, ellipse around its bounding box (x 1.10 / 1.06), clamped inside the panel.
  If that ellipse would cover > 50 % of the panel (only Barts: MAGICIAN missed most of the room), the region is eroded in 5 px steps
  until the ellipse of its largest core (dilated back, inside the region) covers <= 25 % of the panel.
  = the rule of the Fig. 1 teaser V5-1 (f1_compose_v5.ours_only_ellipse) on the panel pixels.  No hand placement.
Cov@20 under rows 2-3 as in v3/v4 (outdoor: official coverage; indoor: C_obs), from the validated mask manifests.
Outputs: fig/fig6/fig6_v5/fig6_v5{,_castle}.{pdf,png}, panels_circled/<case>__{mag,ours}.png (ellipse burnt in, for hand layout),
ellipses.json."""
import argparse
import csv
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.patches import Ellipse, FancyBboxPatch  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
FIG6 = REPO + "experiments/cvpr_results/fig/fig6/"
OUT = FIG6 + "fig6_v5/"
WD = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/"
SRC = {"v3": FIG6 + "fig6_v4/v3_kept/panels/", "v4": FIG6 + "fig6_v4/panels/", "v5": OUT + "panels/",
       "v3c": FIG6 + "fig6_v3_sources/indoor_candidates/panels/"}            # v3 indoor candidates (user's Fig. 6 v3 pick)
COLS = [("outdoor_pisa_s0", "v3", "Pisa Cathedral"), ("outdoor_redeemer_s0", "v3", "Christ the Redeemer"),
        ("outdoor_eiffel_s2", "v5", "Eiffel Tower"), ("outdoor_bridge_s3", "v5", "Manhattan Bridge"), ("outdoor_barts_s0", "v5", "Barts"),
        ("indoor_oLBMNvg9in8_L2_S50", "v3", "MP3D Scene 1"), ("indoor_8194nk5LbLH_L0_S19", "v3c", "MP3D Scene 2")]   # Scene 2 = the user's
#   Fig. 6 v3 choice 8194nk5LbLH L0 S19 (VALSEL, fig6_v3_sources/indoor_candidates), not TbHJrupSAjP L2 S2 (user 2026-11-16)
CASTLE = ("outdoor_neuschwanstein_s3", "v4", "Neuschwanstein Castle")
ROWS = (("gt", "GT"), ("mag", "MAGICIAN @ step 20"), ("ours", "Ours @ step 20"))
FIG_W = 6.875                                  # CVPR \textwidth
L_IN, R_IN, T_IN, B_IN = 0.15, 0.005, 0.15, 0.01
WGAP, HGAP, GROUP_GAP, TXT_H = 0.025, 0.025, 0.06, 0.105
FS, TXT_FS = 6.5, 6.0
RED = "#E41A1C"
CLOSE_IT = 5                                   # = close_px 9 of the teaser rule (iterations = 9 // 2 + 1)
EDGE = 8                                       # panel px kept between the ellipse and the panel border (ellipse clamped inside)
BIG, CORE = 0.50, 0.25                         # ellipse covering > 50 % of the panel says nothing (Barts: MAGICIAN missed most of the
#                                                room) -> erode the region in steps of 5 px until the largest core's ellipse <= 25 %
HOLE = {"outdoor_barts_s0"}                     # user 2026-11-16: circle the central hole of the MAGICIAN panel (lower hall inside the
#                                                staircase loop), not the window wall: region = Ours-observed pixels inside MAGICIAN's filled
#                                                silhouette (holes of its observed surface); same closing / largest region / ellipse as below
SECOND = {"indoor_8194nk5LbLH_L0_S19"}           # user 2026-11-16: also ring the long top wall (= 2nd-largest Ours-only region) with a
#                                                horizontal capsule that stays inside the panel (never near the Cov@20 label above)
META = {"pdf": {"CreationDate": None, "Creator": "EXP9 f6v5_compose.py"}, "png": {"Software": "EXP9 f6v5_compose.py"}}
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": FS, "pdf.fonttype": 42, "ps.fonttype": 42})


def covs():
    c = {}
    for man in (WD + "fig6_v3/f6v3_masks_manifest.csv", WD + "fig6_v4/f6v4_masks_manifest.csv"):
        for x in csv.DictReader(open(man)):
            k = {"MAGICIAN (MAG-B)": "mag", "Ours (V3-T0 + D1)": "ours"}[x["method"]]
            v = float(x["official_cov20"])
            assert c.get((x["case"], k), v) == v, (x["case"], k)            # v3 and v4 manifests agree where they overlap
            c[(x["case"], k)] = v
    for x in csv.DictReader(open(FIG6 + "fig6_v3_sources/indoor_candidates/indoor_candidates.csv")):   # C_obs Cov@20, mask-checked
        n = f"indoor_{x['level']}_S{x['start']}"
        c[(n, "mag")], c[(n, "ours")] = float(x["magb_cobs20"]), float(x["ours_cobs20"])
    return c


def load(case, src):
    return {r: np.asarray(Image.open(SRC[src] + f"{case}__{r}.png").convert("RGB")) for r, _ in ROWS}


def ellipse(im, hole=False, want_reg=False):
    surf = {r: (im[r] < 255).any(-1) for r in ("mag", "ours")}
    m = surf["ours"] & ~surf["mag"]
    if hole:                                     # holes of MAGICIAN's observed surface that Ours observed
        mc = ndimage.binary_closing(surf["mag"], structure=np.ones((3, 3)), iterations=CLOSE_IT)
        m = ndimage.binary_fill_holes(mc) & m
    m = ndimage.binary_closing(m, structure=np.ones((3, 3)), iterations=CLOSE_IT)
    H, W = m.shape
    erode = 0
    while True:                                  # oversized region (ellipse > BIG of the panel): erode to its core, dilate back
        e = ndimage.binary_erosion(m, structure=np.ones((3, 3)), iterations=erode) if erode else m
        lab, n = ndimage.label(e)
        sizes = ndimage.sum(e, lab, range(1, n + 1))
        k = int(np.argmax(sizes)) + 1
        reg = (ndimage.binary_dilation(lab == k, structure=np.ones((3, 3)), iterations=erode) & m) if erode else lab == k
        ys, xs = np.nonzero(reg)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        share = np.pi / 4 * 1.10 * (x1 - x0 + 1) * 1.06 * (y1 - y0 + 1) / (H * W)
        if share <= (BIG if erode == 0 else CORE):
            break
        erode += 5
    cx, cy, w, h = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 1.10 * (x1 - x0 + 1), 1.06 * (y1 - y0 + 1)
    lo, hi = max(cx - 0.5 * w, EDGE), min(cx + 0.5 * w, W - EDGE)          # keep the ellipse inside the panel (no clipped arcs)
    cx, w = 0.5 * (lo + hi), hi - lo
    lo, hi = max(cy - 0.5 * h, EDGE), min(cy + 0.5 * h, H - EDGE)
    cy, h = 0.5 * (lo + hi), hi - lo
    e = (cx, cy, w, h)
    gt = (im["gt"] < 255).any(-1)
    if want_reg:
        return e, reg
    return e, {"region_px": int(reg.sum()), "region_share_of_gt_px": round(float(reg.sum() / gt.sum()), 4), "core_erosion_px": erode,
               "ours_only_share_of_gt_px": round(float((surf["ours"] & ~surf["mag"]).sum() / gt.sum()), 4),
               "mag_only_share_of_gt_px": round(float((surf["mag"] & ~surf["ours"]).sum() / gt.sum()), 4)}


def add_ellipse(ax, e, lw):
    p = Ellipse((e[0], e[1]), e[2], e[3], fill=False, ec=RED, lw=lw, zorder=5)
    # pure red, no white halo (user 2026-11-16)
    ax.add_patch(p)


def _boundary(e, n=4000):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return e[0] + 0.5 * e[2] * np.cos(t), e[1] + 0.5 * e[3] * np.sin(t)


def _inside(e, x, y, grow=0.0):
    return ((x - e[0]) / (0.5 * e[2] + grow)) ** 2 + ((y - e[1]) / (0.5 * e[3] + grow)) ** 2 <= 1.0


def separate(fixed, mov, reg, gap, only=None):
    """keep `fixed`; if `mov` comes closer than `gap` px (stroke centre lines), pull ONE side of `mov` inward (1 px steps), choosing the
    side that keeps the largest share of `reg` (the region `mov` was drawn for) inside."""
    def ok(e):
        x, y = _boundary(e)
        u, v = _boundary(fixed)
        return not _inside(fixed, x, y, gap).any() and not _inside(e, u, v, gap).any()
    if ok(mov):
        return mov, "no change"
    ys, xs = np.nonzero(reg)
    ys, xs = ys + 0.5, xs + 0.5
    x0, x1, y0, y1 = mov[0] - 0.5 * mov[2], mov[0] + 0.5 * mov[2], mov[1] - 0.5 * mov[3], mov[1] + 0.5 * mov[3]
    best = None
    for side in ((only,) if only else ("left", "right", "top", "bottom")):
        for d in range(1, int(max(mov[2], mov[3]))):
            a0, a1, b0, b1 = x0 + d * (side == "left"), x1 - d * (side == "right"), y0 + d * (side == "top"), y1 - d * (side == "bottom")
            e = (0.5 * (a0 + a1), 0.5 * (b0 + b1), a1 - a0, b1 - b0)
            if ok(e):
                cov = float(_inside(e, xs, ys).mean())
                if best is None or cov > best[0]:
                    best = (cov, e, f"{side} edge pulled in by {d} px, keeps {cov:.3f} of the region")
                break
    return best[1], best[2]


def second_region(im):
    """pixels of the 2nd-largest connected Ours-only region (same closing / labelling as ellipse())."""
    surf = {r: (im[r] < 255).any(-1) for r in ("mag", "ours")}
    raw = surf["ours"] & ~surf["mag"]
    m = ndimage.binary_closing(raw, structure=np.ones((3, 3)), iterations=CLOSE_IT)
    lab, n = ndimage.label(m)
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    return (lab == int(np.argsort(-sizes)[1]) + 1) & raw


def capsule(reg, H, W, hw):
    """smallest horizontal capsule (stadium) whose stroke (half width hw px) lies inside the panel and whose inner edge encloses every
    pixel of reg; returns (x_left, y_top, x_right, y_bottom, radius) in panel px."""
    ys, xs = np.nonzero(reg)
    ys, xs = ys + 0.5, xs + 0.5                                              # pixel centres (imshow extent 0..W, 0..H)
    yc0 = 0.5 * (ys.min() + ys.max())
    for top in np.arange(hw, hw - 12.0, -1.0):                              # first: stroke inside the panel; only if impossible
        cap = _capsule(xs, ys, yc0, H, W, hw, top)                          # (castle variant, thinner panels) may the stroke cross the
        if cap is not None:                                                 # panel top by a few px; compose() then asserts >= 1 pt
            return cap                                                      # clearance from every text
    raise SystemExit("no capsule fits")


def _capsule(xs, ys, yc0, H, W, hw, top):
    for h in np.arange(ys.max() - ys.min() + 2 * hw + 2, H - 2 * hw, 0.5):
        r = 0.5 * h
        yt = min(max(top, yc0 - r), H - hw - h)
        dy = np.abs(ys - (yt + r))
        ri = r - hw - 0.5                                                  # pixel centre >= half a pixel inside the stroke
        if (dy > ri).any():
            continue
        reach = np.sqrt(ri ** 2 - dy ** 2)
        xc1, xc2 = (xs + reach).min(), (xs - reach).max()
        xl, xr = xc1 - r, xc2 + r
        if xl >= hw and xr <= W - hw and xc1 <= xc2:
            return float(xl), float(yt), float(xr), float(yt + h), float(r)
    return None


def add_capsule(ax, cap, lw):
    xl, yt, xr, yb, r = cap
    ax.add_patch(FancyBboxPatch((xl, yt), xr - xl, yb - yt, boxstyle=f"round,pad=0,rounding_size={r}", fill=False, ec=RED, lw=lw,
                                zorder=5))


def text_w(s, size):
    return TextPath((0, 0), s, size=size, prop=FontProperties(family="STIXGeneral")).get_extents().width / 72.0


def compose(cols, cv, path):
    ims = {c: load(c, s) for c, s, _ in cols}
    asp = {c: ims[c]["gt"].shape[0] / ims[c]["gt"].shape[1] for c, _, _ in cols}
    doms = [c.split("_")[0] for c, _, _ in cols]
    gaps = [WGAP + (GROUP_GAP if doms[i] == "indoor" and doms[i - 1] == "outdoor" else 0.0) for i in range(1, len(cols))]
    ph = (FIG_W - L_IN - R_IN - sum(gaps)) / sum(1.0 / asp[c] for c, _, _ in cols)
    fig_h = T_IN + 3 * ph + 2 * TXT_H + 2 * HGAP + B_IN
    fs_t = min([FS] + [FS * 0.97 * (ph / asp[c] + WGAP) / text_w(t, FS) for c, _, t in cols])   # one title size per figure, no touching
    fig = plt.figure(figsize=(FIG_W, fig_h))
    rec, x0 = {}, L_IN
    for i, (c, s, title) in enumerate(cols):
        if i:
            x0 += gaps[i - 1]
        pw = ph / asp[c]
        e, st = ellipse(ims[c], hole=c in HOLE)
        hw = 0.5 * 1.0 / 72 * ims[c]["gt"].shape[0] / ph                    # stroke half width (panel px) of a 1 pt line
        cap = capsule(second_region(ims[c]), *ims[c]["gt"].shape[:2], hw) if c in SECOND else None
        e2, sep = None, None
        if c in HOLE:                            # user 2026-11-16: ALSO circle the window wall = the region of the default rule
            e2, reg2 = ellipse(ims[c], want_reg=True)
            e2, sep = separate(e, e2, reg2, 2 * hw + 1.0 / 72 * ims[c]["gt"].shape[0] / ph, only="bottom")   # strokes >= 1 pt
            #   apart; side fixed to 'bottom' (my choice, README): pulling the right edge (best region share) cuts the 2nd window, the
            #   bottom edge only drops the lower stairs, so the whole window wall the user asked for stays inside
        rec[c] = {"source": s, "ellipse_panel_px": [round(float(v), 1) for v in e], **st, "title": title,
                  "cov20": {"mag": cv[(c, "mag")], "ours": cv[(c, "ours")]}, "title_w_in": round(text_w(title, FS), 3), "col_w_in": round(pw, 3),
                  "capsule_panel_px": None if cap is None else [round(v, 1) for v in cap],
                  "ellipse2_panel_px": None if e2 is None else [round(float(v), 1) for v in e2], "ellipse2_separation": sep}
        y_top = fig_h - T_IN
        for j, (row, rlab) in enumerate(ROWS):
            y0 = y_top - ph
            ax = fig.add_axes([x0 / FIG_W, y0 / fig_h, pw / FIG_W, ph / fig_h])
            h, w = ims[c][row].shape[:2]
            ax.imshow(ims[c][row], interpolation="lanczos", extent=(0, w, h, 0))
            ax.set_xlim(0, w)
            ax.set_ylim(h, 0)
            ax.set_axis_off()
            if row != "gt":
                add_ellipse(ax, e, 1.0)
                if cap is not None:
                    add_capsule(ax, cap, 1.0)
                if e2 is not None:
                    add_ellipse(ax, e2, 1.0)
            if j == 0:
                fig.text((x0 + 0.5 * pw) / FIG_W, (fig_h - T_IN + 0.035) / fig_h, title, ha="center", va="bottom", fontsize=fs_t)
            if i == 0:
                fig.text((L_IN - 0.05) / FIG_W, (y0 + 0.5 * ph) / fig_h, rlab, rotation=90, ha="center", va="center", fontsize=FS)
            y_top = y0
            if row != "gt":
                fig.text((x0 + 0.5 * pw) / FIG_W, (y0 - 0.5 * TXT_H) / fig_h, f"Cov@20 = {cv[(c, row)]:.2f}", ha="center", va="center",
                         fontsize=TXT_FS)
                y_top -= TXT_H
            y_top -= HGAP
        x0 += pw
    rd = fig.canvas.get_renderer()                                          # no highlight may touch any text (>= 1 pt clearance)
    pad = (0.5 * 1.0 + 1.0) * fig.dpi / 72
    texts = [t.get_window_extent(rd) for t in fig.texts]
    for a_ in fig.axes:
        for p_ in a_.patches:
            b = p_.get_window_extent(rd).expanded(1.0, 1.0)
            b = type(b).from_extents(b.x0 - pad, b.y0 - pad, b.x1 + pad, b.y1 + pad)
            assert not any(b.overlaps(t) for t in texts), ("highlight touches text", path)
    for ext in ("pdf", "png"):
        fig.savefig(path + "." + ext, dpi=600, metadata=META[ext])
    plt.close(fig)
    return rec, [FIG_W, round(fig_h, 3)], ph, round(fs_t, 2)


def burn(case, src, e, out_dir, e2=None):
    """panel PNG with the ellipse drawn in (for hand layout): the ellipse alone is rasterised on a transparent canvas of exactly the
    panel's pixel size and alpha-composited onto the original PNG -> pixels off the stroke stay bitwise identical, no resampling;
    lw scaled for a ~1.1 in panel height in the final figure."""
    os.makedirs(out_dir, exist_ok=True)
    for row in ("mag", "ours"):
        src_img = Image.open(SRC[src] + f"{case}__{row}.png").convert("RGB")
        w, h = src_img.size
        fig = plt.figure(figsize=((w + 0.01) / 400, (h + 0.01) / 400), dpi=400)
        fig.patch.set_alpha(0.0)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.patch.set_alpha(0.0)
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_axis_off()
        add_ellipse(ax, e, 1.3)
        if e2 is not None:
            add_ellipse(ax, e2, 1.3)
        if case in SECOND:
            add_capsule(ax, capsule(second_region(load(case, src)), h, w, 0.5 * 1.3 / 72 * 400), 1.3)
        fig.canvas.draw()
        ov = np.asarray(fig.canvas.buffer_rgba()).copy()
        plt.close(fig)
        assert ov.shape[:2] == (h, w), (case, row, ov.shape, w, h)
        out = Image.alpha_composite(src_img.convert("RGBA"), Image.fromarray(ov)).convert("RGB")
        out.save(out_dir + f"{case}__{row}.png", dpi=(400, 400))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_burn", action="store_true")
    a = ap.parse_args()
    cv = covs()
    out = {}
    for tag, cols in (("fig6_v5", COLS), ("fig6_v5_castle", COLS[:2] + [CASTLE] + COLS[2:])):
        rec, size, ph, tpt = compose(cols, cv, OUT + tag)
        out[tag] = {"size_in": size, "panel_h_in": round(ph, 4), "title_pt": tpt, "columns": rec}
        print(tag, size, f"panel h {ph:.3f} in, titles {tpt} pt", flush=True)
        for c, r in rec.items():
            print(f"  {c:30s} {r['source']} cov {r['cov20']['mag']:.3f}/{r['cov20']['ours']:.3f} ellipse {r['ellipse_panel_px']} "
                  f"region {r['region_share_of_gt_px']:.3f} ours-only {r['ours_only_share_of_gt_px']:.3f} mag-only "
                  f"{r['mag_only_share_of_gt_px']:.3f} | title {r['title_w_in']:.2f} in / col {r['col_w_in']:.2f} in", flush=True)
    if not a.no_burn:
        for c, s, _ in COLS + [CASTLE]:
            col = out["fig6_v5_castle"]["columns"][c]
            burn(c, s, col["ellipse_panel_px"], OUT + "panels_circled/", col["ellipse2_panel_px"])
    out["rule"] = __doc__
    json.dump(out, open(OUT + "ellipses.json", "w"), indent=1)


if __name__ == "__main__":
    main()
