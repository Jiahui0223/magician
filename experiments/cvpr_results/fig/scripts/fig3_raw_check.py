"""Fig. 3 V1 sanity check (CPU): draws the RAW per-episode curves behind fig3_v1 straight from the canonical episode records
(work_dirs/cvpr_results/table1/episodes/<method>/<scene>_s<k>.json, coverage_official = C[0..100]; imported only after the official
coverage replay reproduced the stored curve, manifest/episodes.csv official_replay_equal = True) and checks that their scene-equal
means equal fig/fig3/fig3_v1_excel_data.csv. Output: fig/fig3/fig3_v1_raw_check.{pdf,png}. Not a paper figure."""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cvpr_lib as L  # noqa: E402
import render as RD  # noqa: E402

plt = RD.plt
E = os.path.join(L.REPO, "work_dirs", "cvpr_results", "table1", "episodes")
LAB = {"V3-T0-D1": "Ours", "MAG-B": "MAGICIAN"}
COL = {"V3-T0-D1": "#D55E00", "MAG-B": "#555555"}


def load(m):
    out = {}
    for f in sorted(glob.glob(os.path.join(E, m, "*_s[0-4].json"))):
        r = json.load(open(f))
        out.setdefault(r["scene"], []).append(np.asarray(r["coverage_official"], float))
    return out


def auc_curve(c):
    return np.r_[c[0], [L.auc(c, T) for T in range(1, 101)]]


def main():
    D = {m: load(m) for m in LAB}
    ref = list(csv.DictReader(open(os.path.join(L.FIG, "fig3", "fig3_v1_excel_data.csv"))))
    for m in LAB:
        mc = np.mean([np.mean(v, 0) for v in D[m].values()], 0)
        ma = np.mean([np.mean([auc_curve(c) for c in v], 0) for v in D[m].values()], 0)
        assert np.abs(mc - np.array([float(r[f"Coverage {LAB[m]}"]) for r in ref])).max() < 1e-6
        assert np.abs(ma - np.array([float(r[f"AUC {LAB[m]}"]) for r in ref])).max() < 1e-6
    x = np.arange(101)
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.4), gridspec_kw={"wspace": 0.28, "hspace": 0.42})
    for ax, kind in ((axs[0, 0], "cov"), (axs[0, 1], "auc")):
        for m in ("MAG-B", "V3-T0-D1"):
            eps = [c for v in D[m].values() for c in v]
            for c in eps:
                ax.plot(x, c if kind == "cov" else auc_curve(c), color=COL[m], lw=0.4, alpha=0.25)
            mean = np.mean([np.mean([c if kind == "cov" else auc_curve(c) for c in v], 0) for v in D[m].values()], 0)
            ax.plot(x, mean, color=COL[m], lw=2.0, label=f"{LAB[m]}: mean of 14 scenes (70 episodes)")
        ax.set_xlim(0, 100); ax.set_ylim(0, 1.0)
        ax.set_title("(a) Coverage, every episode (thin) and mean" if kind == "cov" else "(b) AUC@T, every episode (thin) and mean", fontsize=8.5)
        ax.set_xlabel("Step" if kind == "cov" else "Horizon T"); ax.grid(color="#E3E3E3", lw=0.5)
    axs[0, 0].legend(fontsize=6.5, loc="lower right")
    ax = axs[1, 0]
    for m in ("MAG-B", "V3-T0-D1"):
        for k, c in enumerate(D[m]["colosseum"]):
            ax.step(x, c, where="post", color=COL[m], lw=0.9, alpha=0.9, label=LAB[m] if k == 0 else None)
    ax.set_xlim(0, 100); ax.set_ylim(0, 1.0); ax.set_title("(c) Colosseum, 5 starts each, raw coverage (step plot)", fontsize=8.5)
    ax.set_xlabel("Step"); ax.grid(color="#E3E3E3", lw=0.5); ax.legend(fontsize=7, loc="lower right")
    ax = axs[1, 1]
    for m in ("MAG-B", "V3-T0-D1"):
        for s, v in D[m].items():
            ax.plot(x, np.mean([auc_curve(c) for c in v], 0), color=COL[m], lw=0.8, alpha=0.6)
    ax.set_xlim(0, 100); ax.set_ylim(0, 1.0); ax.set_title("(d) AUC@T per scene (mean of its 5 starts), 14 scenes", fontsize=8.5)
    ax.set_xlabel("Horizon T"); ax.grid(color="#E3E3E3", lw=0.5)
    RD.save(fig, os.path.join(L.FIG, "fig3", "fig3_v1_raw_check"))
    print("raw check OK: scene-equal means of the raw records equal fig3_v1 data (|diff| < 1e-6)")


if __name__ == "__main__":
    main()
