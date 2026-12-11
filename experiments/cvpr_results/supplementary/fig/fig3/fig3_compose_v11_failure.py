"""Supplementary failure-case figure v10 (user 2026-11-23): ONE small row, two failure cases side by side, each Seen2Map | MAGICIAN:
  left  = outdoor Colosseum start 4 (selection_v7_failure.csv: largest final-coverage deficit; render f3v6_colosseum_s4, methods 0 / 1),
  right = indoor MP3D QUCTc6BB5sX level 0 start 31 (HO-12 episode with the largest early deficit to MAGICIAN: Cov@20 -0.083 and
          Cov@50 -0.301, both rank 1 of 24; indoor_failure_analysis.py + indoor_failure_render.py -> f3v10_indoor_QUCTc6BB5sX_L0_S31).
Same skin / path drawing as Fig. 3 (skin4 PAL4, teaser band with occlusion fading); first-seen bins: outdoor 0-20 | 21-50 | 51-70 |
71-100 (100 steps), indoor 0-20 | 21-50 | 51-100 | 101-150 (150 steps); path colour = step / episode length. Equal panel heights.
Numbers under the panels: Cov@50 and Final of the records (outdoor official coverage, indoor C_obs), the higher of the pair in bold.
v11 (user 2026-11-23): the indoor title uses the floor label of the per-scene Table 1 / Fig. 2 (supp_data.mp3d_label -> "QUCTc L0"),
so figure and table always agree; outdoor half unchanged. Usage: python fig3_compose_v11_failure.py"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig3_compose_v6 as C  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "scripts"))
import supp_data as D  # noqa: E402  (mp3d_label: the Table 1 / Fig. 2 floor names)

np, MF, V48 = C.np, C.MF, C.V48
from matplotlib.patches import Rectangle  # noqa: E402

EDG_OUT = np.asarray(MF.EDGES)
EDG_IN = np.array([0, 21, 51, 101, 151])
LBL = ("Seen2Map (Ours)", "MAGICIAN")


def panel(z, i, box, out_w, edges):
    ss = int(z["ss"])
    rgb = MF.V34.skin4(z["rgb_ss"], z["hit_ss"], z[f"tf_{i}"], z["roi_ss"], edges).astype(np.float32)
    al = z["roi_ss"].astype(np.float32)
    Hs, Ws = al.shape
    x0, y0, x1, y1 = [int(round(v * ss)) for v in box]
    cr = np.ones((y1 - y0, x1 - x0, 3), np.float32)
    ca = np.zeros((y1 - y0, x1 - x0), np.float32)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, Ws), min(y1, Hs)
    cr[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    ca[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = al[sy0:sy1, sx0:sx1]
    out_h = max(1, int(round(out_w * cr.shape[0] / cr.shape[1])))
    return C.resample(cr, ca, (out_w, out_h)), (x0 / ss, y0 / ss, (x1 - x0) / ss, (y1 - y0) / ss)


def path(ax, z, i, fr):
    off = np.array(fr[:2])
    V48.draw_band_occ(ax, z[f"smooth_xy_{i}"] - off[None], z[f"smooth_t_{i}"], z[f"smooth_vis_{i}"], C.BAND_LW, C.OCC_ALPHA, C.OCC_MIN_PX)
    p = z[f"traj_xy_{i}"] - off[None]
    ax.plot(p[-1, 0], p[-1, 1], "o", ms=3.0, mfc=C.PAL4[3], mec=C.INK, mew=0.5, zorder=7, clip_on=False)
    ax.plot(p[0, 0], p[0, 1], "o", ms=3.6, mfc="white", mec=C.INK, mew=0.7, zorder=8, clip_on=False)


def legend(pg, y, fs=6.0):
    items = [("t", "Camera path:"), ("t", "start"), ("bar", None), ("t", "end"), ("gap", None), ("start", None), ("t", "start"),
             ("end", None), ("t", "end"), ("gap", None), ("t", "Surface first observed at step (outdoor / indoor):")]
    labs = ["0–20", "21–50", "51–70 / 51–100", "71–100 / 101–150"]
    for k in range(4):
        items += [("sw", C.PAL4[k]), ("t", labs[k]), ("gap2", None)]
    items += [("sw", (0.86, 0.86, 0.86)), ("t", "never")]
    W = {"bar": 0.42, "gap": 0.10, "gap2": 0.03, "start": 0.10, "end": 0.10, "sw": 0.10}
    ws = [MF.text_w(pg, v, fs) + 0.035 if k == "t" else W[k] for k, v in items]
    x = pg.W / 2 - sum(ws) / 2
    for (k, v), w in zip(items, ws):
        if k == "t":
            pg.text(x + 0.012, y + 0.035, v, fontsize=fs, ha="left", va="center", color=C.INK)
        elif k == "bar":
            cb = pg.ax(x, y, w, 0.065)
            cb.imshow(MF.TRAJ(np.linspace(0, 1, 256))[None], aspect="auto", extent=(0, 1, 0, 1))
        elif k in ("start", "end"):
            a = pg.ax(x, y - 0.02, w, 0.11); a.set_xlim(0, 1); a.set_ylim(0, 1)
            if k == "start":
                a.plot(0.5, 0.5, "o", ms=3.6, mfc="white", mec=C.INK, mew=0.7, clip_on=False)
            else:
                a.plot(0.5, 0.5, "o", ms=3.0, mfc=C.PAL4[3], mec=C.INK, mew=0.5, clip_on=False)
        elif k == "sw":
            r = pg.ax(x + 0.008, y, 0.08, 0.065); r.set_xlim(0, 1); r.set_ylim(0, 1)
            r.add_patch(Rectangle((0, 0), 1, 1, fc=v, ec="#B8B8B8" if v == (0.86, 0.86, 0.86) else "none", lw=0.3))
        x += w
    assert x <= pg.W + 1e-6, ("legend too wide", x)


def main():
    r = list(csv.DictReader(open(os.path.join(HERE, "selection_v7_failure.csv"))))[0]
    zo = C.load(f"f3v6_{r['scene']}_s{r['start']}")
    zi = C.load("f3v10_indoor_QUCTc6BB5sX_L0_S31")
    ex = [(zo, EDG_OUT, 0.62, "Colosseum (outdoor, 100 steps)"), (zi, EDG_IN, 1.0, f"MP3D {D.mp3d_label('QUCTc6BB5sX_L0')} (indoor, 150 steps)")]
    cov = [[np.asarray(z[f"cov_{i}"], np.float64) for i in range(2)] for z, *_ in ex]
    assert abs(cov[0][0][100] - float(r["ours_final"])) < 5e-5 and abs(cov[0][1][100] - float(r["mag_final"])) < 5e-5
    ia = json.load(open(os.path.join(HERE, "indoor_failure_QUCTc6BB5sX_L0_S31.json")))
    assert abs(cov[1][0][50] - ia["methods"]["OURS"]["C"]["50"]) < 5e-4 and abs(cov[1][1][50] - ia["methods"]["MAG-B"]["C"]["50"]) < 5e-4
    FW, L, R, G1, G2 = 6.875, 0.01, 0.01, 0.04, 0.16
    PH = (FW - L - R - 2 * G1 - G2) / sum(2.0 / a for _, _, a, _ in ex)
    TOP, HDR, TH, AH, LG = 0.01, 0.15, 0.15, 0.14, 0.20
    FH = TOP + HDR + TH + PH + AH + LG
    pg = MF.Page(FW, FH)
    x = L
    for e, (z, edges, asp, title) in enumerate(ex):
        PW = PH / asp
        box = C.crop_box(z, asp)
        pg.text(x + PW + G1 / 2, TOP + 0.11, title, fontsize=7.2, ha="center", va="baseline", color=C.INK, style="italic")
        for i in range(2):
            img, fr = panel(z, i, box, int(round(PW * C.PDPI)), edges)
            pg.text(x + PW / 2, TOP + HDR + 0.11, LBL[i], fontsize=6.6, ha="center", va="baseline", color=C.INK,
                    fontweight="bold" if i == 0 else "normal")
            ax = pg.ax(x, TOP + HDR + TH, PW, PH)
            ax.imshow(img, extent=(0, fr[2], fr[3], 0), interpolation="lanczos")
            ax.set_xlim(0, fr[2]); ax.set_ylim(fr[3], 0)
            path(ax, z, i, fr)
            c50, fin = [c[50] for c in cov[e]], [c[-1] for c in cov[e]]
            pg.text(x + PW / 2, TOP + HDR + TH + PH + 0.025, f"Cov@50 {MF.fmt_pair(c50, i)}  ·  Final {MF.fmt_pair(fin, i)}",
                    fontsize=6.0, ha="center", va="top", color=C.INK)
            x += PW + (G1 if i == 0 else G2)
    legend(pg, FH - LG + 0.06)
    MF.save(pg.fig, os.path.join(HERE, "fig3_v11_failure"))
    json.dump({"outdoor": {"scene": r["scene"], "start": int(r["start"]), "cov50": [round(float(c[50]), 4) for c in cov[0]],
                           "final": [round(float(c[-1]), 4) for c in cov[0]]},
               "indoor": {"level": "QUCTc6BB5sX_L0", "start": 31, "cov50": [round(float(c[50]), 4) for c in cov[1]],
                          "final": [round(float(c[-1]), 4) for c in cov[1]], "view": zi["meta"]["view"]},
               "page_in": [FW, round(FH, 3)], "panel_h_in": round(PH, 3)}, open(os.path.join(HERE, "fig3_v11_failure_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
