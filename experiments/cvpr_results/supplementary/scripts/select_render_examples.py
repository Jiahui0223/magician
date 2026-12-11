"""Pre-declared example selection for the rendered supplementary figures (CPU), written BEFORE any rendering (RUN_PLAN v1 §3.1):
S4 trajectories: per Unseen-6 scene, among the official starts whose camera does not start inside the mesh (audit: alhambra s2,
neuschwanstein s2 / s4 excluded), the start whose Ours - MAGICIAN AUC@100 is closest to the median of that scene's differences (tie: lower
start id). MP3D: the 2 HO-12 floors (start pooled: the episode) whose Ours - MAGICIAN AUC@150 is closest to the HO-12 median.
S5 time snapshots: the two unseen Fig. 6 v5 examples, Eiffel s2 and Bridge s3 (= "Fig. 6 extended in time"; chosen for Fig. 6 before).
Output: fig_s4_trajectories/selection.csv. Usage: python select_render_examples.py"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import supp_data as D  # noqa: E402

INSIDE = {("alhambra", 2), ("neuschwanstein", 2), ("neuschwanstein", 4)}


def main():
    co = D.outdoor()
    ci, split = D.indoor()
    rows = []
    for s in D.UNSEEN6:
        ks = [k for k in range(5) if (s, k) not in INSIDE]
        d = {k: D.metric(co["V3-T0-D1"][(s, k)], "AUC", 100) - D.metric(co["MAG-B"][(s, k)], "AUC", 100) for k in ks}
        med = float(np.median(list(d.values())))
        k = min(ks, key=lambda x: (abs(d[x] - med), x))
        rows.append(["S4", "macaronspp", s, k, f"{d[k]:+.4f}", f"{med:+.4f}", "median Ours-MAG AUC@100 among non-inside starts"])
    ho = [(lv, st) for (lv, st) in ci["V3-T0-D1"] if split[lv] == "HO"]
    d = {e: D.metric(ci["V3-T0-D1"][e], "AUC", 150) - D.metric(ci["MAG-B"][e], "AUC", 150) for e in ho}
    med = float(np.median(list(d.values())))
    for e in sorted(ho, key=lambda e: (abs(d[e] - med), e))[:2]:
        rows.append(["S4", "mp3d", e[0], e[1], f"{d[e]:+.4f}", f"{med:+.4f}", "HO-12 episodes closest to the median Ours-MAG AUC@150"])
    rows += [["S5", "macaronspp", "eiffel", 2, "", "", "Fig. 6 v5 unseen example (time extension)"],
             ["S5", "macaronspp", "bridge", 3, "", "", "Fig. 6 v5 unseen example (time extension)"]]
    out = os.path.join(os.path.dirname(HERE), "fig_s4_trajectories", "selection.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "dataset", "unit", "start", "ours_minus_mag", "median", "rule"])
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
