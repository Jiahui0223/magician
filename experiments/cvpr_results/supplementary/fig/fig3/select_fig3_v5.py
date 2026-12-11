"""Supplementary Fig. 3 v5 example selection (CPU), written before rendering (user 2026-11-21: only scenes that NO method was trained on).
Scenes: Unseen-6 (alhambra, neuschwanstein, eiffel, bridge, barts, sestino_museum; St. Sofia is unseen too but is a supplementary-protocol
scene outside Table 1, so not used). Same start rule as v1 (below), with one extra pre-declared exclusion: starts already shown in a
main-paper figure (teaser Fig. 1 v6-1: alhambra s1, eiffel s2, neuschwanstein s3; Fig. 3 / fig6_v5: eiffel s2, bridge s3, barts s0).
The scene median is taken over the eligible starts (as in v1). Output selection_v5.csv.
--- v1 docstring ---
Supplementary Fig. 3 example selection (CPU), written before any rendering (user 2026-11-20).
Scenes: the Macarons++ scenes NOT shown in the main-paper teaser (Fig. 1 v6-1 uses alhambra s1, colosseum s0, pantheon s1, eiffel s2,
neuschwanstein s3) = 9 of the 14 Table 1 scenes, plus St. Sofia (protocol v1.1, supplementary only) = 10 scenes = 5 rows x 2 scenes.
Start per scene (purpose: show faster early coverage): among the starts whose camera does not start inside the mesh (alhambra s2,
bannerman s1, neuschwanstein s2 / s4, sofia_church s0), the start whose Ours - MAGICIAN Cov@20 is closest to that scene's median
(tie: lower start id) -- a typical start, not the best one. Output selection.csv. Usage: python select_fig3.py"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "scripts"))
import supp_data as D  # noqa: E402

SCENES = ["alhambra", "neuschwanstein", "eiffel", "bridge", "barts", "sestino_museum"]
INSIDE = {("alhambra", 2), ("bannerman", 1), ("neuschwanstein", 2), ("neuschwanstein", 4), ("sofia_church", 0)}
PAPER_SHOWN = {("alhambra", 1), ("eiffel", 2), ("neuschwanstein", 3), ("bridge", 3), ("barts", 0)}


def main():
    co = D.outdoor()
    rows = []
    for s in SCENES:
        ks = [k for k in range(5) if (s, k) not in INSIDE and (s, k) not in PAPER_SHOWN]
        d = {k: D.metric(co["V3-T0-D1"][(s, k)], "Cov", 20) - D.metric(co["MAG-B"][(s, k)], "Cov", 20) for k in ks}
        med = float(np.median(list(d.values())))
        k = min(ks, key=lambda x: (abs(d[x] - med), x))
        c20o, c20m = D.metric(co["V3-T0-D1"][(s, k)], "Cov", 20), D.metric(co["MAG-B"][(s, k)], "Cov", 20)
        fo, fm = D.metric(co["V3-T0-D1"][(s, k)], "Cov", 100), D.metric(co["MAG-B"][(s, k)], "Cov", 100)
        rows.append([s, k, f"{c20o:.4f}", f"{c20m:.4f}", f"{d[k]:+.4f}", f"{med:+.4f}", f"{fo:.4f}", f"{fm:.4f}"])
    with open(os.path.join(HERE, "selection_v5.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene", "start", "ours_cov20", "mag_cov20", "diff_cov20", "scene_median_diff", "ours_final", "mag_final"])
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
