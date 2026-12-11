"""Supplementary failure-case figure v7 (user 2026-11-23): ONE episode (selection_v7_failure.csv = the largest final-coverage deficit to
MAGICIAN: Colosseum start 4), one row, 6.875 in wide:
  three trajectory panels at the contrast view (fig3_render_v6.py --mode failure --horizon 100 --with_dv2 -> f3v6_colosseum_s4.npz):
  Seen2Map | Seen2Map + visibility constraint (supplementary A3, V3-T0-DV2) | MAGICIAN, first-seen colouring and smoothed paths as Fig. 3;
  a fourth panel with the official coverage curves of the three, the Seen2Map plateau shaded (onset = first step after which no
  15-step window adds >= 0.002 coverage).
v8 (user 2026-11-23): the "Seen2Map + visibility constraint" panel and curve are removed -- the paper's system does not use the
constraint (it is only the supplementary ablation A3); panels = Seen2Map | MAGICIAN + coverage curves of the two.
v9 (user 2026-11-23): coverage-curve panel removed -- two trajectory panels only (Seen2Map | MAGICIAN), wide crop (ASP 0.62).
Usage: python fig3_compose_v9_failure.py"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig3_compose_v6 as C  # noqa: E402  (load, crop_box, panel_rgba, draw_path, MF, styles)

np, plt, MF = C.np, C.plt, C.MF
LBL = ("Seen2Map (Ours)", "MAGICIAN", "Seen2Map + visibility constraint")
ORDER = (0, 1)                                                        # panel order: Ours | MAGICIAN (v8: no D-v2)
COL = {0: "#D55E00", 1: "#555555", 2: "#E69F00"}


def main():
    r = list(csv.DictReader(open(os.path.join(HERE, "selection_v7_failure.csv"))))[0]
    scene, k = r["scene"], int(r["start"])
    z = C.load(f"f3v6_{scene}_s{k}")
    assert int(z["n_methods"]) == 3, z["n_methods"]
    cov = [np.asarray(z[f"cov_{i}"], np.float64) for i in range(3)]
    assert abs(cov[0][100] - float(r["ours_final"])) < 5e-5 and abs(cov[1][100] - float(r["mag_final"])) < 5e-5
    g = np.diff(cov[0])
    onset = next(t for t in range(100) if g[t:t + 15].max() < 0.002)
    FW, L, G, ASP = 6.875, 0.01, 0.12, 0.62
    PW = (FW - 2 * L - G) / 2
    PH = PW * ASP
    TOP, TH, AH, LG = 0.01, 0.30, 0.15, 0.24
    FH = TOP + TH + PH + AH + LG
    pg = MF.Page(FW, FH)
    box = C.crop_box(z, ASP)
    xs = [L + j * (PW + G) for j in range(2)]
    pg.text(L + (2 * PW + G) / 2, TOP + 0.10, f"{C.NAMES.get(scene, scene)} (failure case)", fontsize=8, ha="center", va="baseline",
            color=C.INK, style="italic")
    for x, i in zip(xs, ORDER):
        img, fr = C.panel_rgba(z, i, box, int(round(PW * C.PDPI)))
        pg.text(x + PW / 2, TOP + 0.25, LBL[i], fontsize=7, ha="center", va="baseline", color=C.INK, fontweight="bold" if i == 0 else "normal")
        ax = pg.ax(x, TOP + TH, PW, PH)
        ax.imshow(img, extent=(0, fr[2], fr[3], 0), interpolation="lanczos")
        ax.set_xlim(0, fr[2]); ax.set_ylim(fr[3], 0)
        C.draw_path(ax, z, i, fr)
        pg.text(x + PW / 2, TOP + TH + PH + 0.03, f"Cov@20 {cov[i][20]:.3f}  ·  Final {cov[i][100]:.3f}", fontsize=6.5, ha="center", va="top", color=C.INK)
    MF.legend_paths(pg, FH - LG + 0.09)
    MF.save(pg.fig, os.path.join(HERE, "fig3_v9_failure"))
    json.dump({"scene": scene, "start": k, "plateau_onset": onset, "cov20": [round(float(c[20]), 4) for c in cov],
               "final": [round(float(c[100]), 4) for c in cov], "labels": LBL, "page_in": [FW, round(FH, 3)]},
              open(os.path.join(HERE, "fig3_v9_failure_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
