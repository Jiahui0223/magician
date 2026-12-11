"""Video 2 (website 'Exploration' section, user 2026-12-05): which episodes to show. Rule fixed BEFORE looking at any render.
Seen2Map only (V3-T0-D1 = EXP7 OURS indoor), no comparison. seen2scene env, CPU, read-only.

Outdoor (Macarons++, 100 steps, official coverage): the Unseen-6 scenes that are exteriors (barts and sestino_museum are interiors,
rendered with back-face culling, so they do not belong in an 'outdoor' column) -> alhambra, neuschwanstein, eiffel, bridge; starts
inside the mesh are excluded (alhambra s2, neuschwanstein s2 / s4); per scene the start with the highest Seen2Map AUC@100.
Indoor (MP3D, 150 steps, C_obs): HO-12 (12 floors of 5 val houses never used for training or selection) x 2 starts; per house the
episode with the highest Seen2Map Final; the 3 houses with the highest such Final (one floor per house -> three different buildings).
AUC = trapezoid / T (render_compare.auc). Output: selection.csv next to this script."""
import csv
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
OUT_EP = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "episodes")
IN_EP = os.path.join(REPO, "work_dirs", "cvpr_results", "exp7", "episodes", "mp3d150")
MESH = os.path.join(REPO, "work_dirs", "cvpr_results", "exp9_ablation_qualitative", "fig6_v4", "mesh")
OUTDOOR = ("neuschwanstein", "eiffel", "alhambra", "bridge")           # play order: tall / wide alternating
INSIDE_MESH = {("alhambra", 2), ("neuschwanstein", 2), ("neuschwanstein", 4)}


def auc(c, T):
    c = np.asarray(c, np.float64)
    return float(np.trapz(c[:T + 1], dx=1.0) / T)


def main():
    rows = []
    for sc in OUTDOOR:
        cand = []
        for k in range(5):
            if (sc, k) in INSIDE_MESH:
                continue
            c = json.load(open(os.path.join(OUT_EP, "V3-T0-D1", f"{sc}_s{k}.json")))["coverage_official"]
            cand.append((auc(c, 100), k, c))
        a, k, c = max(cand)
        rows.append({"domain": "outdoor", "case": f"{sc}:{k}", "T": 100, "auc": round(a, 4), "cov20": round(c[20], 4), "final": round(c[100], 4),
                     "n_candidates": len(cand)})
    best = {}
    for p in sorted(glob.glob(os.path.join(MESH, "indoor_*.npz"))):
        case = os.path.basename(p)[7:-4]                                 # <scan>_L<j>_S<start>
        c = json.load(open(os.path.join(IN_EP, "OURS", f"{case}.json")))["coverage"]
        scan = case.split("_L")[0]
        r = {"domain": "indoor", "case": case, "T": 150, "auc": round(auc(c, 150), 4), "cov20": round(c[20], 4), "final": round(c[150], 4)}
        if scan not in best or r["final"] > best[scan]["final"]:
            best[scan] = r
    rows += sorted(best.values(), key=lambda r: -r["final"])[:3]
    with open(os.path.join(HERE, "selection.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["domain", "case", "T", "auc", "cov20", "final", "n_candidates"])
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
