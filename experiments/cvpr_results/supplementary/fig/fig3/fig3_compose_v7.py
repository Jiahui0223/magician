"""Supplementary Fig. 3 compositing (seen2scene env, CPU, matplotlib; style of fig/scripts/render.py: STIXGeneral, pdf + png at 300 dpi).
Inputs: the fig3_render.py renders work_dirs/cvpr_results/supplementary/renders/fig3/f3_<scene>_s<k>.npz (one figure camera per scene,
ROI-only object, first-seen step per pixel and method, smoothed camera paths). Nothing is recomputed here except colours and crops.

Panel: ROI-only object, transparent outside the evaluation box; ROI surface coloured by first-seen step with the Fig. 1 skin4 (PAL4 bins
0-20 | 21-50 | 51-70 | 71-100), never-observed ROI surface light grey (skin4 ghost). Camera path = the teaser band
(f1_compose_v48.draw_band_occ: dark shadow + white halo + colour by step with f1_palette.traj_cmap; parts behind the ROI surface faded,
no halo); white circle = start, filled circle = step 100 (both lie exactly on the smoothed curve).
Crop: one box per scene (both methods): bounding box of the visible ROI + both smoothed paths, 2.5 % padding, grown to the panel aspect.
Numbers: Cov@20 = C[20], Final = C[100] of the official coverage of the canonical records (asserted equal to selection.csv to 5e-5);
the higher value of the pair in bold.
Layout v2 (user 2026-11-21): figure* width 6.875 in, 2 rows x 3 examples = 6 panel columns [A Ours | A MAG | B Ours | B MAG | C Ours |
C MAG]; only the six scenes of selection.csv that appear in NO main-paper figure (Fig. 1 teaser: Alhambra / Colosseum / Pantheon / Eiffel /
Neuschwanstein; Fig. 3: Pisa / Redeemer / Eiffel / Bridge / Barts; Fig. 5: Colosseum), in selection.csv order; starts unchanged.
v3 (user 2026-11-21): titles = scene names only (no start index, no asterisk), no footnote under the legend; Statue of Liberty re-rendered
30 deg further round (az 120 / el 45 instead of the rule view 150 / 55; render f3_liberty_s0_v3, user request).
v4 (user 2026-11-21): 3 rows x 2 examples = 4 panel columns [A Ours | A MAG | B Ours | B MAG], taller panels (aspect 1.0) so the
figure fills most of a CVPR page (figure* 6.875 in wide); same six scenes / starts / renders as v3.
v5 (user 2026-11-21): only the six scenes NO method was trained on (Unseen-6), starts from selection_v5.csv (select_fig3_v5.py: v1 rule +
starts already shown in a main-paper figure excluded); layout = v4 (3 rows x 2 examples). Views: bridge / eiffel = paper Fig. 3 views,
barts / sestino = the v1 renders, alhambra / neuschwanstein = 3/4 rule.
v6 (user 2026-11-23): OUTCOME-SELECTED examples (select_fig3_v6.py) rendered with the contrast view search (fig3_render_v6.py ->
renders f3v6_<scene>_s<k>): --kind success = 6 examples, 3 rows x 2 (fig3_v6); --kind failure = 2 examples in one row (fig3_v6_failure).
v7 (user 2026-11-23): success examples from selection_v7_success.csv (Pantheon s2 replaced by Neuschwanstein s1 via the added
"Seen2Map Final >= 0.85" rule). The v7 failure figure is fig3_compose_v7_failure.py.
Usage: fig3_compose_v7.py"""
import argparse, csv, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
sys.path.insert(0, os.path.join(REPO, "experiments", "cvpr_results", "supplementary", "fig_s4_trajectories"))
sys.path.insert(0, os.path.join(REPO, "experiments", "cvpr_results", "fig", "fig1", "scripts"))
import make_figs as MF  # noqa: E402  (imports f1_compose_v34 skin4, f1_compose_v21, f1_palette, render.py STIX style)
import f1_compose_v48 as V48  # noqa: E402  (teaser band with occlusion; sets C.TRAJ = traj_cmap)
np, plt, Image = MF.np, MF.plt, MF.Image

REN = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "renders", "fig3")
INK, MUTED = MF.INK, MF.MUTED
EDGES = MF.EDGES
PAL4 = MF.PAL4
PDPI = 400
NAMES = {"bridge": "Manhattan Bridge", "barts": "Barts", "sestino_museum": "Sestino Museum", "sofia_church": "St. Sofia",
         "dunnottar": "Dunnottar Castle", "bannerman": "Bannerman Castle", "redeemer": "Christ the Redeemer", "liberty": "Statue of Liberty",
         "pisa": "Pisa Cathedral", "fushimi": "Fushimi Inari", "alhambra": "Alhambra", "neuschwanstein": "Neuschwanstein Castle",
         "eiffel": "Eiffel Tower", "pantheon": "Pantheon", "colosseum": "Colosseum"}
LBL = ("Seen2Map (Ours)", "MAGICIAN")
# page geometry (inches)
FW, L, R, G1, G2 = 6.875, 0.01, 0.01, 0.04, 0.14
PW = (FW - L - R - 2 * G1 - G2) / 4
ASP = 1.0
PH = PW * ASP
TOP, HDR, TH, AH, RG, LG, FN = 0.01, 0.16, 0.16, 0.15, 0.05, 0.25, 0.0
RENDER_OVERRIDE = {}
PAPER_SCENES = {"alhambra", "colosseum", "pantheon", "eiffel", "neuschwanstein", "pisa", "redeemer", "bridge", "barts"}
BAND_LW, OCC_ALPHA, OCC_MIN_PX = 0.8, 0.32, 20.0


def load(name):
    z = np.load(os.path.join(REN, name + ".npz"))
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(z["meta"]))
    return d


def roi_disp(z):
    ss = int(z["ss"])
    r = z["roi_ss"]
    return r.reshape(r.shape[0] // ss, ss, r.shape[1] // ss, ss).any((1, 3))


def crop_box(z, aspect, pad=0.025):
    yy, xx = np.nonzero(roi_disp(z))
    pts = [np.stack([xx, yy], 1).astype(np.float64), np.stack([xx + 1.0, yy + 1.0], 1)]
    for i in range(int(z["n_methods"])):
        pts.append(z[f"smooth_xy_{i}"])
    p = np.concatenate(pts)
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    d = pad * max(x1 - x0, y1 - y0)
    x0, y0, x1, y1 = x0 - d, y0 - d, x1 + d, y1 + d
    w, h = x1 - x0, y1 - y0
    if h / w < aspect:
        c = 0.5 * (y0 + y1); h = w * aspect; y0, y1 = c - h / 2, c + h / 2
    else:
        c = 0.5 * (x0 + x1); w = h / aspect; x0, x1 = c - w / 2, c + w / 2
    return np.array([x0, y0, x1, y1])


def resample(rgb, al, size):
    """premultiplied Lanczos to (w, h) px, then un-premultiply (= f1_compose_v53.resample); transparent px white."""
    pm = np.concatenate([rgb * al[..., None], al[..., None]], -1).astype(np.float32)
    out = [np.asarray(Image.fromarray(np.ascontiguousarray(pm[..., k]), mode="F").resize(size, Image.LANCZOS), np.float32) for k in range(4)]
    pm = np.clip(np.stack(out, -1), 0, 1)
    pm[..., 3][pm[..., 3] < 0.02] = 0.0
    a = pm[..., 3:]
    return np.concatenate([np.where(a > 1e-3, np.clip(pm[..., :3] / np.maximum(a, 1e-3), 0, 1), 1.0), a], -1)


def panel_rgba(z, i, box, out_w):
    """ROI-only skin (RGBA) cut to box (display px) and resampled to out_w px wide."""
    ss = int(z["ss"])
    rgb = MF.V34.skin4(z["rgb_ss"], z["hit_ss"], z[f"tf_{i}"], z["roi_ss"], EDGES).astype(np.float32)
    al = z["roi_ss"].astype(np.float32)
    Hs, Ws = al.shape
    x0, y0, x1, y1 = [int(round(v * ss)) for v in box]
    cr = np.ones((y1 - y0, x1 - x0, 3), np.float32)
    ca = np.zeros((y1 - y0, x1 - x0), np.float32)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, Ws), min(y1, Hs)
    cr[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    ca[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = al[sy0:sy1, sx0:sx1]
    out_h = max(1, int(round(out_w * cr.shape[0] / cr.shape[1])))
    return resample(cr, ca, (out_w, out_h)), (x0 / ss, y0 / ss, (x1 - x0) / ss, (y1 - y0) / ss)


def draw_path(ax, z, i, frame):
    off = np.array(frame[:2])
    xy = z[f"smooth_xy_{i}"] - off[None]
    hidden = V48.draw_band_occ(ax, xy, z[f"smooth_t_{i}"], z[f"smooth_vis_{i}"], BAND_LW, OCC_ALPHA, OCC_MIN_PX)
    p = z[f"traj_xy_{i}"] - off[None]
    ax.plot(p[100, 0], p[100, 1], "o", ms=3.2, mfc=PAL4[3], mec=INK, mew=0.5, zorder=7, clip_on=False)
    ax.plot(p[0, 0], p[0, 1], "o", ms=3.8, mfc="white", mec=INK, mew=0.7, zorder=8, clip_on=False)
    return hidden


def ann(pg, x, y, w, c20, fin, i, fs=6.5):
    s = f"Cov@20 {MF.fmt_pair(c20, i)}  ·  Final {MF.fmt_pair(fin, i)}"
    pg.text(x + w / 2, y, s, fontsize=fs, ha="center", va="top", color=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="success", choices=("success",))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--prefix", default="f3", help="render name prefix in renders/fig3/")
    ap.add_argument("--only", nargs="*", default=None, help="test: per-scene panels of these scenes only (no page)")
    a = ap.parse_args()
    a.tag = a.tag or "fig3_v7"
    a.prefix = "f3v6"
    sel = list(csv.DictReader(open(os.path.join(HERE, "selection_v7_success.csv"))))
    assert len(sel) == (6 if a.kind == "success" else 2), len(sel)
    n_rows = 3 if a.kind == "success" else 1
    FH = TOP + HDR + n_rows * (TH + PH + AH + RG) + LG + FN
    pg = MF.Page(FW, FH)
    xs = []
    for c in range(2):
        x0 = L + c * (2 * PW + G1 + G2)
        xs += [x0, x0 + PW + G1]
    for c, x in enumerate(xs):
        pg.text(x + PW / 2, TOP + 0.12, LBL[c % 2], fontsize=8, ha="center", va="baseline", color=INK, fontweight="bold")
    stats = {"page_in": [FW, round(FH, 4)], "panel_in": [round(PW, 4), round(PH, 4)], "scenes": {}}
    os.makedirs(os.path.join(HERE, "panels"), exist_ok=True)
    for n, r in enumerate(sel):
        scene, k = r["scene"], int(r["start"])
        if a.only is not None and scene not in a.only:
            continue
        z = load(RENDER_OVERRIDE.get(scene, f"{a.prefix}_{scene}_s{k}"))
        m = z["meta"]
        cov = [np.asarray(z[f"cov_{i}"], np.float64) for i in range(2)]
        c20, fin = [float(c[20]) for c in cov], [float(c[100]) for c in cov]
        assert abs(c20[0] - float(r["ours_cov20"])) < 5e-5 and abs(c20[1] - float(r["mag_cov20"])) < 5e-5, (scene, c20)
        assert abs(fin[0] - float(r["ours_final"])) < 5e-5 and abs(fin[1] - float(r["mag_final"])) < 5e-5, (scene, fin)
        row, col = divmod(n, 2)
        x0 = xs[2 * col]
        y0 = TOP + HDR + row * (TH + PH + AH + RG)
        title = NAMES[scene]
        pg.text(x0 + PW + G1 / 2, y0 + 0.12, title, fontsize=8, ha="center", va="baseline", color=INK, style="italic")
        box = crop_box(z, ASP)
        st = {}
        for i in range(2):
            x = xs[2 * col + i]
            img, fr = panel_rgba(z, i, box, int(round(PW * PDPI)))
            ax = pg.ax(x, y0 + TH, PW, PH)
            ax.imshow(img, extent=(0, fr[2], fr[3], 0), interpolation="lanczos")
            ax.set_xlim(0, fr[2]); ax.set_ylim(fr[3], 0)
            hid = draw_path(ax, z, i, fr)
            ann(pg, x, y0 + TH + PH + 0.03, PW, c20, fin, i, fs=7.0)
            sm = m["summary"][i]
            st[LBL[i]] = {"cov20": round(c20[i], 4), "final": round(fin[i], 4), "path_hidden_share_drawn": hid,
                          "curve_dev_grid_steps": sm["curve_dev_grid_steps"], "grid_step": sm["grid_step"], "n_spurs_hidden": sm["n_spurs_hidden"],
                          "view_seen_share_by": sm["view_seen_share_by"], "guard": sm["guard"], "record": sm["record"]}
        stats["scenes"][f"{scene}_s{k}"] = {"az": m["az"], "el": m["el"], "margin": m["margin"], "focus": m["focus"], "shift": m["shift"],
                                            "cull": m["cull"], "view": m["view"], "eye": m["eye"], "tgt": m["tgt"], "fov_render": m["fov_render_used"],
                                            "crop_box_display_px": [round(float(v), 1) for v in box], "roi_mesh_face_share": m["roi_mesh_face_share"], **st}
        # per-scene panel (two columns, full width)
        pw2 = (FW - L - R - 0.06) / 2
        ph2 = pw2 * ASP
        FH2 = 0.22 + 0.15 + ph2 + 0.17 + 0.26
        p2 = MF.Page(FW, FH2)
        p2.text(FW / 2, 0.15, title, fontsize=8.5, ha="center", va="baseline", color=INK, style="italic")
        for i in range(2):
            x = L + i * (pw2 + 0.06)
            img, fr = panel_rgba(z, i, box, int(round(pw2 * PDPI)))
            p2.text(x + pw2 / 2, 0.22 + 0.11, LBL[i], fontsize=8, ha="center", va="baseline", color=INK, fontweight="bold")
            ax = p2.ax(x, 0.22 + 0.15, pw2, ph2)
            ax.imshow(img, extent=(0, fr[2], fr[3], 0), interpolation="lanczos")
            ax.set_xlim(0, fr[2]); ax.set_ylim(fr[3], 0)
            draw_path(ax, z, i, fr)
            ann(p2, x, 0.22 + 0.15 + ph2 + 0.03, pw2, c20, fin, i, fs=7.5)
        MF.legend_paths(p2, FH2 - 0.19)
        MF.save(p2.fig, os.path.join(HERE, "panels", f"fig3_{scene}_s{k}"))
    if a.only is not None:
        return
    MF.legend_paths(pg, FH - LG - FN + 0.09)
    MF.save(pg.fig, os.path.join(HERE, a.tag))
    json.dump(stats, open(os.path.join(HERE, f"{a.tag}_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
