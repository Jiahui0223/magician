"""EXP9 Fig. 6 (Step-20 observed surface coverage) -- DRAFT renderer (CPU only, seen2scene env, matplotlib).
Usage:  $PY -I fig6_render.py            (inputs: work_dirs/.../exp9_ablation_qualitative/fig6/<case>.npz from fig6_masks.py)

Layout (CVPR figure*, 7.0 in wide): 5 columns (3 outdoor + 2 indoor, frozen order of manifests/fig6_case_selection.csv) x 3 rows
  row 1  GT reference      all drawn GT target points, light grey
  row 2  MAGICIAN @ step 20 GT points light grey + points observed by MAG-B after t = 0..20 in ONE colour (#0072B2)
  row 3  Ours @ step 20     same rule for Ours (V3-T0 + D1)
Point renderer (deterministic, numpy): orthographic projection -> per-pixel z-buffer of round point splats on a 3x supersampled
grid -> colour of the nearest point -> normal-free eye-dome-lighting (EDL) shading from the z-buffer + mild depth fog -> 3x3 box
downsample to 300 dpi.  The z-buffer, crop, splat radius, shading and fog of a column are computed ONCE from the GT points only
and reused for its three rows, so the three panels of a column are pixel-identical except for the observed-point colour (and
the thin trajectory overlay).
View per column (chosen automatically, never per method):
  outdoor  oblique, elevation 35 deg; azimuth = the one of 8 (0, 45, ..., 315 deg about the runtime y axis) whose z-buffer shows
           the most GT points observed by EITHER method (union -> symmetric in the two methods); ties -> smallest azimuth
  indoor   top-down orthographic of the level in z-up metres; GT points >= min(2.0 m, 0.8 x level height) above the floor are
           not drawn (the C_obs GT includes the ceiling, which would hide everything in a top view; rule of t11_viz.py)
Corner labels = the real Cov@20 of the record (outdoor: official Table 1 coverage_official[20]; indoor: C_obs Cov@20).
Outputs (DRAFT, not fig/fig6): raw/fig6_draft/fig6_step20_surface_coverage.{pdf,png}, panels/<case>__<row>.{pdf,png},
case_manifest.csv, render_params.json
"""
import csv
import json
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
EXP9 = REPO + "experiments/cvpr_results/fig/experiments/ablation_qualitative/"
SEL = EXP9 + "manifests/fig6_case_selection.csv"
IN = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig6/"
OUT = EXP9 + "raw/fig6_draft/"
rel = lambda p: p.replace(REPO, "")  # noqa: E731

# ------------------------------------------------------------------------------------------------ fixed style
DPI, SS = 300, 3                         # output dpi of the point images, supersampling factor
FIG_W = 7.0                              # CVPR figure* width (in)
L_IN, R_IN, T_IN, B_IN = 0.17, 0.01, 0.30, 0.20
WGAP, HGAP = 0.035, 0.035
GROUP_GAP = 0.07                         # extra gap between the outdoor and the indoor columns
ASPECT = 0.80                            # panel height / width (same for every panel)
MARGIN = 0.03                            # crop margin (fraction of the larger extent)
OBS = "#0072B2"                          # observed GT surface point (both methods)
GREY = "#C4C4C4"                         # GT surface point (reference / not observed)
TRAJ = {"mag": "#555555", "ours": "#D55E00"}
ELEV_OUT = 35.0
AZ_CANDS = tuple(range(0, 360, 45))
CUT_M = 2.0
EDL_K, EDL_THR_PX, EDL_MIN = 0.10, 1.5, 0.5   # EDL strength, depth-difference threshold (supersampled px), darkest factor
FOG = {"outdoor": 0.30, "indoor": 0.15}  # max blend towards white for the farthest visible point
SPLAT_FACTOR, SPLAT_MIN, SPLAT_MAX = 1.4, 1.0, 3.0    # splat radius (output px) = clip(factor x median 3D NN spacing / px size)
LABEL_FS, LABEL_W_IN, LABEL_H_IN = 6.5, 0.62, 0.13    # corner label font size and the box used to choose its corner
LABEL_MAX_OCC = 0.02                     # if even the emptiest corner is busier than this, an empty label band is reserved
ROWS = (("gt", "GT reference"), ("mag", "MAGICIAN @ step 20"), ("ours", "Ours @ step 20"))
META = {"pdf": {"CreationDate": None, "Creator": "EXP9 fig6_render.py"}, "png": {"Software": "EXP9 fig6_render.py"}}   # byte-reproducible files
NAMES = {"pantheon": "Pantheon", "colosseum": "Colosseum", "redeemer": "Redeemer"}

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5, "pdf.fonttype": 42,
                     "ps.fonttype": 42, "axes.linewidth": 0.0, "savefig.dpi": DPI})


def rgb(h):
    return np.asarray(matplotlib.colors.to_rgb(h), np.float64)


def case_name(r):
    return f"outdoor_{r['scene']}_s{r['start']}" if r["domain"] == "outdoor" else f"indoor_{r['scene']}_S{r['start']}"


def rt_to_zup_m(p, s_rt):
    """mp3d_sim.rt_to_zup_m (runtime y-up -> MP3D z-up metres)."""
    p = np.asarray(p, np.float64) / s_rt
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)


# ------------------------------------------------------------------------------------------------ projection
def oblique_basis(az_deg, el_deg):
    """Orthographic camera on the runtime y-up frame: eye direction e (scene -> viewer), screen right / up."""
    a, b = np.radians(az_deg), np.radians(el_deg)
    e = np.array([np.cos(b) * np.sin(a), np.sin(b), np.cos(b) * np.cos(a)])
    right = np.cross([0.0, 1.0, 0.0], e)
    right /= np.linalg.norm(right)
    up = np.cross(e, right)
    return right, up, e


def project(P, view):
    """(u, v) screen coordinates and depth (larger = farther) in world units."""
    if view["type"] == "oblique":
        right, up, e = oblique_basis(view["azimuth_deg"], view["elevation_deg"])
        return P @ right, P @ up, -(P @ e)
    Q = rt_to_zup_m(P, view["s_rt"])                                 # top-down: x right, y up, nearer = higher
    return Q[:, 0], Q[:, 1], -Q[:, 2]


def crop_for(u, v, extra_uv, w_px, h_px, reserve=None, band_px=0):
    """Fit the GT points + both camera paths (plus a margin) into the panel, keeping the aspect.  reserve = 'T' / 'B' keeps
    an empty band of band_px output pixels at the top / bottom for the corner label."""
    uu, vv = np.r_[u, extra_uv[:, 0]], np.r_[v, extra_uv[:, 1]]
    u0, u1, v0, v1 = uu.min(), uu.max(), vv.min(), vv.max()
    m = MARGIN * max(u1 - u0, v1 - v0)
    u0, u1, v0, v1 = u0 - m, u1 + m, v0 - m, v1 + m
    cu, cv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    hb = band_px if reserve else 0
    wpp = max((u1 - u0) / w_px, (v1 - v0) / (h_px - hb))             # world units per output pixel (fit, keep aspect)
    vlo = cv - 0.5 * wpp * (h_px - hb) - (wpp * hb if reserve == "B" else 0.0)
    return {"u0": cu - 0.5 * wpp * w_px, "v0": vlo, "wpp": wpp, "w_px": w_px, "h_px": h_px, "label_band": reserve or "none"}


def nn3d_median(P):
    """Median 3D nearest-neighbour spacing of the GT points (every 7th point queried; deterministic)."""
    return float(np.median(cKDTree(P).query(P[::7], k=2)[0][:, 1]))


def splat_radius_px(nn3d, crop):
    """Splat radius in output pixels: the GT sampling spacing seen at this crop's pixel size (closes the gaps of a surface)."""
    return float(np.clip(SPLAT_FACTOR * nn3d / crop["wpp"], SPLAT_MIN, SPLAT_MAX))


def zbuffer(u, v, dep, crop, r_px, ss):
    """Nearest point per pixel of round flat splats (radius r_px output pixels) on an ss-times supersampled grid.
    Returns winner index per pixel (-1 = background, row 0 = bottom) and the depth image (inf = background)."""
    W, H = crop["w_px"] * ss, crop["h_px"] * ss
    px, py = (u - crop["u0"]) / crop["wpp"] * ss, (v - crop["v0"]) / crop["wpp"] * ss
    ix, iy = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
    R = r_px * ss
    k = int(np.ceil(R))
    pix, dd, ii = [], [], []
    for dx in range(-k, k + 1):
        for dy in range(-k, k + 1):
            if dx * dx + dy * dy > R * R:
                continue
            x, y = ix + dx, iy + dy
            ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            pix.append(y[ok] * W + x[ok])
            dd.append(dep[ok])
            ii.append(np.flatnonzero(ok))
    pix, dd, ii = np.concatenate(pix), np.concatenate(dd), np.concatenate(ii)
    o = np.lexsort((ii, dd, pix))                                    # nearest first, ties -> lower point index
    pix, dd, ii = pix[o], dd[o], ii[o]
    first = np.r_[True, pix[1:] != pix[:-1]]
    win = np.full(W * H, -1, np.int64)
    D = np.full(W * H, np.inf)
    win[pix[first]], D[pix[first]] = ii[first], dd[first]
    return win.reshape(H, W), D.reshape(H, W)


def shading(D, wpp_ss, fog_max):
    """Normal-free shading: eye-dome lighting on the z-buffer (8 neighbours at 1 and 2 output px) + linear depth fog."""
    valid = np.isfinite(D)
    Dz = np.where(valid, D / wpp_ss, np.nan)                         # depth in supersampled-pixel units
    H, W = D.shape
    obs = np.zeros_like(D)
    cnt = 0
    for s in (SS, 2 * SS):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            n = np.full_like(Dz, np.nan)
            ys, yd = slice(max(0, dy * s), H + min(0, dy * s)), slice(max(0, -dy * s), H + min(0, -dy * s))
            xs, xd = slice(max(0, dx * s), W + min(0, dx * s)), slice(max(0, -dx * s), W + min(0, -dx * s))
            n[yd, xd] = Dz[ys, xs]
            diff = Dz - n                                            # > 0: neighbour is nearer -> this pixel darkens
            obs += np.where(np.isfinite(diff), np.maximum(0.0, diff - EDL_THR_PX), 0.0)
            cnt += 1
    edl = np.maximum(EDL_MIN, np.exp(-EDL_K * obs / cnt))
    dv = D[valid]
    lo, hi = np.percentile(dv, 1), np.percentile(dv, 99)
    fog = fog_max * np.clip((np.where(valid, D, hi) - lo) / max(1e-9, hi - lo), 0, 1)
    return edl, fog, valid


def compose(win, edl, fog, valid, colours, ss):
    img = np.ones(win.shape + (3,))
    c = colours[np.maximum(win, 0)] * edl[..., None]
    c = c * (1 - fog[..., None]) + fog[..., None]
    img[valid] = c[valid]
    H, W = win.shape[0] // ss, win.shape[1] // ss
    return img.reshape(H, ss, W, ss, 3).mean((1, 3))


# ------------------------------------------------------------------------------------------------ per case
def load_case(r):
    z = np.load(IN + case_name(r) + ".npz")
    d = {k: z[k] for k in z.files}
    d["P"] = d["gt_points"].astype(np.float64)
    return d


def setup_column(r, d, w_px, h_px):
    P = d["P"]
    union = d["mask_mag"] | d["mask_ours"]
    nn3d = nn3d_median(P)
    trajs = np.concatenate([d["traj_mag"], d["traj_ours"]])
    if r["domain"] == "outdoor":
        keep = np.ones(len(P), bool)
        best = None
        for az in AZ_CANDS:                                          # automatic azimuth (method-symmetric union criterion)
            view = {"type": "oblique", "azimuth_deg": float(az), "elevation_deg": ELEV_OUT}
            u, v, dep = project(P, view)
            tu, tv, _ = project(trajs, view)
            crop = crop_for(u, v, np.stack([tu, tv], 1), w_px, h_px)
            rr = splat_radius_px(nn3d, crop)
            win, _ = zbuffer(u, v, dep, crop, rr, 1)
            ids = np.unique(win[win >= 0])
            score = int(union[ids].sum())
            if best is None or score > best[0]:
                best = (score, view)
        view = best[1]
        view["selection_score_union_visible_pts"] = best[0]
        view["rule"] = "oblique, elevation 35 deg, azimuth argmax over {0,45,...,315} of union-observed GT points visible in the z-buffer"
    else:
        Q = rt_to_zup_m(P, float(d["s_rt"]))
        nn3d = nn3d / float(d["s_rt"])                               # top view works in metres, the GT spacing in runtime units
        cut = min(CUT_M, 0.8 * float(d["height_m"]))
        keep = (Q[:, 2] - float(d["floor_m"])) < cut
        view = {"type": "top", "s_rt": float(d["s_rt"]), "cut_above_floor_m": cut, "floor_m": float(d["floor_m"]),
                "rule": "top-down orthographic in z-up metres; GT points >= min(2.0 m, 0.8 x level height) above the floor not drawn"}
    u, v, dep = project(P[keep], view)
    tu, tv, _ = project(trajs, view)
    traj_uv = {m: np.stack(project(d[f"traj_{m}"], view)[:2], 1) for m in ("mag", "ours")}
    crop = crop_for(u, v, np.stack([tu, tv], 1), w_px, h_px)
    win1, _ = zbuffer(u, v, dep, crop, splat_radius_px(nn3d, crop), 1)
    corner, occ = label_corner(win1 >= 0, traj_uv, crop)
    if occ > LABEL_MAX_OCC:                                          # every corner is busy -> reserve an empty label band
        crop = crop_for(u, v, np.stack([tu, tv], 1), w_px, h_px, reserve=corner[0], band_px=int(round(LABEL_H_IN * DPI)))
    rr = splat_radius_px(nn3d, crop)
    win, D = zbuffer(u, v, dep, crop, rr, SS)
    edl, fog, valid = shading(D, crop["wpp"] / SS, FOG[r["domain"]])
    idx = np.flatnonzero(keep)
    ids = idx[np.unique(win[win >= 0])]                              # GT points that own >= 1 supersampled pixel
    vis_pt = np.zeros(len(P), bool)
    vis_pt[ids] = True
    stats = {}
    wv = win[win >= 0]
    for m in ("mag", "ours"):
        mk = d[f"mask_{m}"]
        stats[m] = {"n_observed": int(mk.sum()), "n_observed_drawn": int((mk & keep).sum()), "n_observed_visible_in_view": int((mk & vis_pt).sum()),
                    "share_observed_visible_in_view": float((mk & vis_pt).sum() / max(1, mk.sum())),
                    "blue_pixel_share": float(mk[idx[wv]].mean())}        # share of the drawn surface pixels coloured as observed
    col = {"view": view, "crop": crop, "splat_px": rr, "nn3d": nn3d, "keep": keep, "idx": idx, "win": win, "edl": edl, "fog": fog,
           "valid": valid, "traj_uv": traj_uv, "stats": stats, "n_drawn": int(keep.sum()), "n_gt_visible_in_view": int(vis_pt.sum()),
           "label_corner": corner, "label_corner_occupancy_before_band": occ}
    return col


def label_corner(valid, traj_uv, cr):
    """Corner (TL, TR, BL, BR; first wins on ties) whose label box covers the fewest drawn surface pixels and trajectory
    samples of BOTH methods -> one corner per column, identical for its rows (decided from GT + both paths only).
    Returns the corner and its occupancy (fraction of the box)."""
    H, W = cr["h_px"], cr["w_px"]
    bw, bh = int(LABEL_W_IN * DPI), int(LABEL_H_IN * DPI)
    tp = []
    for t in traj_uv.values():
        for a, b in zip(t[:-1], t[1:]):
            for s in np.linspace(0, 1, 25):
                tp.append(((a + s * (b - a))[0] - cr["u0"]) / cr["wpp"])
                tp.append(((a + s * (b - a))[1] - cr["v0"]) / cr["wpp"])
    tp = np.asarray(tp).reshape(-1, 2)
    best = None
    for name, (x0, y0) in (("TL", (0, H - bh)), ("TR", (W - bw, H - bh)), ("BL", (0, 0)), ("BR", (W - bw, 0))):
        n_pix = int(valid[y0:y0 + bh, x0:x0 + bw].sum())
        n_tr = int(((tp[:, 0] >= x0) & (tp[:, 0] < x0 + bw) & (tp[:, 1] >= y0) & (tp[:, 1] < y0 + bh)).sum())
        cost = n_pix + 50 * n_tr
        if best is None or cost < best[0]:
            best = (cost, name)
    return best[1], float(best[0] / (bw * bh))


def panel_image(col, d, row):
    n = len(col["idx"])
    colours = np.tile(rgb(GREY), (n, 1))
    if row != "gt":
        colours[d[f"mask_{row}"][col["idx"]]] = rgb(OBS)
    return compose(col["win"], col["edl"], col["fog"], col["valid"], colours, SS)


def draw_panel(ax, img, col, row, d, label_fs=LABEL_FS):
    cr = col["crop"]
    ext = (cr["u0"], cr["u0"] + cr["wpp"] * cr["w_px"], cr["v0"], cr["v0"] + cr["wpp"] * cr["h_px"])
    ax.imshow(img, origin="lower", extent=ext, interpolation="nearest", resample=False)
    if row != "gt":
        t = col["traj_uv"][row]
        ax.plot(t[:, 0], t[:, 1], color=TRAJ[row], lw=0.55, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        ax.plot(t[-1, 0], t[-1, 1], "o", ms=2.0, mfc=TRAJ[row], mec="none", zorder=4)
        ax.plot(t[0, 0], t[0, 1], "o", ms=2.6, mfc="white", mec=TRAJ[row], mew=0.6, zorder=5)
        v = float(d[f"cov20_official_{row}"])
        c = col["label_corner"]
        x, ha = (0.03, "left") if c[1] == "L" else (0.97, "right")
        y, va = (0.965, "top") if c[0] == "T" else (0.035, "bottom")
        ax.text(x, y, f"Cov@20 = {v:.2f}", transform=ax.transAxes, ha=ha, va=va, fontsize=label_fs, zorder=6,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def title_of(r):
    nm = NAMES.get(r["scene"], r["scene"])
    return f"{nm}\n({r['domain']})"


def main():
    os.makedirs(OUT + "panels", exist_ok=True)
    sel = list(csv.DictReader(open(SEL)))
    assert len(sel) == 5 and [x["domain"] for x in sel] == ["outdoor"] * 3 + ["indoor"] * 2
    pw = (FIG_W - L_IN - R_IN - 4 * WGAP - GROUP_GAP) / 5
    ph = pw * ASPECT
    fig_h = T_IN + 3 * ph + 2 * HGAP + B_IN
    w_px, h_px = int(round(pw * DPI)), int(round(ph * DPI))
    fig = plt.figure(figsize=(FIG_W, fig_h))
    man, params = [], {"dpi": DPI, "supersampling": SS, "panel_in": [pw, ph], "panel_px": [w_px, h_px], "obs_colour": OBS, "grey": GREY,
                       "traj_colours": TRAJ, "edl": {"k": EDL_K, "thr_px": EDL_THR_PX}, "fog": FOG,
                       "splat": {"factor": SPLAT_FACTOR, "min_px": SPLAT_MIN, "max_px": SPLAT_MAX}, "columns": {}}
    for c, r in enumerate(sel):
        name = case_name(r)
        d = load_case(r)
        col = setup_column(r, d, w_px, h_px)
        x0 = L_IN + c * (pw + WGAP) + (GROUP_GAP if r["domain"] == "indoor" else 0.0)
        for j, (row, rlab) in enumerate(ROWS):
            y0 = fig_h - T_IN - (j + 1) * ph - j * HGAP
            ax = fig.add_axes([x0 / FIG_W, y0 / fig_h, pw / FIG_W, ph / fig_h])
            img = panel_image(col, d, row)
            draw_panel(ax, img, col, row, d)
            if j == 0:
                ax.set_title(title_of(r), fontsize=7.5, pad=2.0, linespacing=1.0)
            if c == 0:
                fig.text((L_IN - 0.05) / FIG_W, (y0 + 0.5 * ph) / fig_h, rlab, rotation=90, ha="center", va="center", fontsize=7.5)
            # single panel (same pixels, corner label only)
            fs = plt.figure(figsize=(pw, ph))
            a1 = fs.add_axes([0, 0, 1, 1])
            draw_panel(a1, img, col, row, d)
            for ext in ("pdf", "png"):
                fs.savefig(OUT + f"panels/{name}__{row}.{ext}", dpi=DPI, metadata=META[ext])
            plt.close(fs)
        cr = col["crop"]
        cam = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in col["view"].items()}
        cam.update({"crop_u0": cr["u0"], "crop_v0": cr["v0"], "world_units_per_px": cr["wpp"], "panel_px": [w_px, h_px], "splat_radius_px": col["splat_px"],
                    "gt_nn3d_median": col["nn3d"], "label_corner": col["label_corner"], "label_band": cr["label_band"],
                    "label_corner_occupancy_before_band": round(col["label_corner_occupancy_before_band"], 4)})
        params["columns"][name] = {**cam, "n_gt": int(len(d["P"])), "n_gt_drawn": col["n_drawn"], "n_gt_visible_in_view": col["n_gt_visible_in_view"],
                                   "stats": col["stats"]}
        mrows = list(csv.DictReader(open(IN + "fig6_masks_manifest.csv")))
        for m, mlab in (("mag", "MAGICIAN (MAG-B)"), ("ours", "Ours (V3-T0 + D1)")):
            mr = next(x for x in mrows if x["case"] == name and x["method"] == mlab)
            st = col["stats"][m]
            man.append({"case": name, "scene": r["scene"], "start": r["start"], "split": r["split"], "domain": r["domain"], "selection_rule": r["rule"],
                        "method": mlab, "step": 20, "official_cov20": mr["official_cov20"], "official_metric": mr["official_metric"],
                        "mask_cov20_recomputed": mr["recomputed_cov20"], "mask_cov20_stored": mr["stored_check_cov20"], "mask_metric": mr["check_metric"],
                        "recompute_check": f"curve C[0..20] max|d| {mr['curve_0_20_max_abs_diff']} bitwise={mr['curve_0_20_bitwise_equal']} pass(1e-9)={mr['check_pass_1e-9']}",
                        "corner_label": f"Cov@20 = {float(mr['official_cov20']):.2f}", "n_gt": len(d["P"]), "n_gt_drawn": col["n_drawn"],
                        "n_observed": st["n_observed"], "n_observed_drawn": st["n_observed_drawn"], "share_observed_visible_in_view": f"{st['share_observed_visible_in_view']:.4f}",
                        "blue_pixel_share_of_drawn_surface": f"{st['blue_pixel_share']:.4f}",
                        "view": json.dumps(cam, sort_keys=True), "gt_source": mr["gt_source"], "record": mr["record"], "episode_file": mr["episode_file"],
                        "svc_dir": mr["svc_dir"], "ckpt_sha256": mr["ckpt_sha256"], "mask_npz": mr["npz"]})
        print(f"{name:30s} view {col['view']['type']:7s} az {col['view'].get('azimuth_deg', '-')} splat {col['splat_px']:.2f}px drawn {col['n_drawn']} "
              f"| visible share MAG {col['stats']['mag']['share_observed_visible_in_view']:.3f} Ours {col['stats']['ours']['share_observed_visible_in_view']:.3f} "
              f"| blue px MAG {col['stats']['mag']['blue_pixel_share']:.3f} Ours {col['stats']['ours']['blue_pixel_share']:.3f} | label {col['label_corner']}", flush=True)
    hs = [Patch(fc=OBS, ec="none"), Patch(fc=GREY, ec="none"), Line2D([], [], color=TRAJ["mag"], lw=0.8),
          Line2D([], [], color=TRAJ["ours"], lw=0.8),
          (Line2D([], [], ls="none", marker="o", ms=3.0, mfc="white", mec="#333333", mew=0.6),
           Line2D([], [], ls="none", marker="o", ms=2.6, mfc="#333333", mec="none"))]
    labs = ["GT surface point observed at steps 0–20", "GT surface point not observed", "MAGICIAN camera path",
            "Ours camera path", "camera at step 0 / step 20"]
    fig.legend(hs, labs, loc="lower center", ncol=5, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5 + 0.5 * (L_IN - R_IN) / FIG_W, 0.0),
               handlelength=1.4, handleheight=0.8, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.15,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)})
    for ext in ("pdf", "png"):
        fig.savefig(OUT + f"fig6_step20_surface_coverage.{ext}", dpi=DPI, metadata=META[ext])
    plt.close(fig)
    with open(OUT + "case_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0].keys()))
        w.writeheader()
        w.writerows(man)
    params["figure_in"] = [FIG_W, fig_h]
    json.dump(params, open(OUT + "render_params.json", "w"), indent=1, default=float)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
