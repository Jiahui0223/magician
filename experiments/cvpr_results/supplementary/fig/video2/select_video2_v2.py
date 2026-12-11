"""Video 2 v2 (user 2026-12-05): three SEPARATE single-episode videos per column (the website gets a scene selector), outdoor views chosen
with care. Writes selection_v2.csv (the choice below + the record numbers). seen2scene env, CPU, read-only.

Outdoor (Macarons++, Unseen-6 exteriors, no inside-mesh starts): the starts already in the website teaser (video1 v6: bridge s3,
eiffel s4) are excluded for variety; per scene the best Seen2Map AUC@100 start; the 3 scenes with the highest such AUC ->
bridge s1 (0.834), eiffel s3 (0.818), neuschwanstein s1 (0.796); alhambra s4 (0.725, Final 0.864) dropped.
Views picked BY EYE from the candidate grid (video2_render_outdoor_v2.py views: az 0..330 / 30 x el 15/25/35/50, final map) and
the larger previews: recognisable silhouette at a low elevation, object large in the panel, path visible (vis >= 0.9), and a side
that shows later-discovered surfaces (so the colours change during the video):
  neuschwanstein s1  az 270 el 25  facade with the towers; blue first, the main wing green (steps 21-50)
  eiffel s3          az 240 el 15  low 3/4 view, full height; green upper tower, yellow arches at the base
  bridge s1          az  60 el 25  tower in front, deck and cables receding; green / red near the far tower
Indoor (MP3D HO-12, views = v1 rule, the user found them fine): candidates = Seen2Map Final >= 0.75 (6 episodes), compared at steps
30 / 75 / 150 (views/indoor_candidates.jpg); picked: oLBMN L1 S36 (best Final 0.964, clean), TbHJr L1 S114 (0.802, clear blue ->
green -> red progression), oLBMN L2 S50 (0.911; the paper's Fig. 3 'MP3D Scene 1', largest gap over MAGICIAN among the candidates:
0.911 vs 0.408). Not picked: QUCTc L0 S31 (large garage entered late, speckled), oLBMN L1 S78 (same floor as S36), TbHJr L1 S112
(cluttered). v1's one-floor-per-house rule is relaxed for oLBMN (two different floors)."""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
OUT_EP = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "episodes")
IN_EP = os.path.join(REPO, "work_dirs", "cvpr_results", "exp7", "episodes", "mp3d150")
PICK = [("outdoor", 1, "neuschwanstein", 1, 270, 25), ("outdoor", 2, "eiffel", 3, 240, 15), ("outdoor", 3, "bridge", 1, 60, 25),
        ("indoor", 1, "oLBMNvg9in8_L1", 36, None, None), ("indoor", 2, "oLBMNvg9in8_L2", 50, None, None),
        ("indoor", 3, "TbHJrupSAjP_L1", 114, None, None)]


def auc(c, T):
    return float(np.trapz(np.asarray(c, np.float64)[:T + 1], dx=1.0) / T)


def main():
    rows = []
    for dom, idx, sc, k, az, el in PICK:
        if dom == "outdoor":
            c = json.load(open(os.path.join(OUT_EP, "V3-T0-D1", f"{sc}_s{k}.json")))["coverage_official"]
            m = json.load(open(os.path.join(OUT_EP, "MAG-B", f"{sc}_s{k}.json")))["coverage_official"]
            T, case, render = 100, f"{sc}:{k}", f"v2out2_{sc}_s{k}"
        else:
            case = f"{sc}_S{k}"
            c = json.load(open(os.path.join(IN_EP, "OURS", f"{case}.json")))["coverage"]
            m = json.load(open(os.path.join(IN_EP, "MAG-B", f"{case}.json")))["coverage"]
            T, render = 150, f"v2in_{case}"
        rows.append({"domain": dom, "index": idx, "case": case, "render": render, "az": az, "el": el, "T": T, "auc": round(auc(c, T), 4),
                     "cov20": round(c[20], 4), "final": round(c[T], 4), "mag_auc": round(auc(m, T), 4), "mag_final": round(m[T], 4)})
    with open(os.path.join(HERE, "selection_v2.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
