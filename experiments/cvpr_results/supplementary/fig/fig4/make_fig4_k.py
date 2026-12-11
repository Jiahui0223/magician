"""Supplementary Fig. 4 (user 2026-11-21): number of hypotheses K and the planner (CDGR vs One-Step), per episode, in the Fig. S3 format.
Data = the main-paper Table 3 v4 / Fig. 5 closed-loop records (work_dirs/cvpr_results/table1/episodes/V3-T0-K{1,2,4,8}D{1,2}; CDGR K=4 =
V3-T0-D1 = Seen2Map), official coverage, Unseen-6 scenes x 5 official starts (the Table 3 v4 scope: the extra noise-map runs of K = 1 / 2
exist completely only for these scenes). One-Step = D1 in the ids, CDGR = D2 (K = 4 CDGR is V3-T0-D1). K = 1 / 2 were run on every noise
map (K=1: maps 0..3 -> 4 runs; K=2: maps {0,1} and {2,3} -> 2 runs); an episode's value is the mean over its runs (Table 3 convention).
Nothing is re-run.
Row 1: CDGR (y) vs One-Step (x) at K = 1, 2, 4, 8.  Row 2: K = 1, 2, 8 (y) vs K = 4 (x), both CDGR; last panel: mean over the 30
episodes vs K for both planners (thin lines = the six scenes under CDGR). Points coloured by scene; hollow = start inside the mesh
(alhambra s2, neuschwanstein s2 / s4). Check: the means reproduce main Table 3 v4 (AUC@20, AUC@100, Final; 4 decimals; asserted).
Outputs: fig4_v1.{png,pdf} (AUC@100), fig4_v1_auc20.{png,pdf}, fig4_values.csv. Usage: python make_fig4_k.py"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SUPP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(SUPP, "scripts"))
import supp_data as D  # noqa: E402
import render as RD  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

EPI = os.path.join(D.R, "work_dirs", "cvpr_results", "table1", "episodes")
T3 = os.path.join(D.R, "experiments", "cvpr_results", "fig", "table3", "table3_hypothesis_planning_v4.csv")
RUNS = {("One-Step", 1): ["V3-T0-K1D1", "V3-T0-K1D1-N1", "V3-T0-K1D1-N2", "V3-T0-K1D1-N3"],
        ("One-Step", 2): ["V3-T0-K2D1", "V3-T0-K2D1-N2"], ("One-Step", 4): ["V3-T0-K4D1"], ("One-Step", 8): ["V3-T0-K8D1"],
        ("CDGR", 1): ["V3-T0-K1D2", "V3-T0-K1D2-N1", "V3-T0-K1D2-N2", "V3-T0-K1D2-N3"],
        ("CDGR", 2): ["V3-T0-K2D2", "V3-T0-K2D2-N2"], ("CDGR", 4): ["V3-T0-D1"], ("CDGR", 8): ["V3-T0-K8D2"]}
KS = (1, 2, 4, 8)
INSIDE = {("alhambra", 2), ("neuschwanstein", 2), ("neuschwanstein", 4)}
SC = {"alhambra": "#0072B2", "neuschwanstein": "#009E73", "eiffel": "#CC79A7", "bridge": "#E69F00", "barts": "#56B4E9",
      "sestino_museum": "#1A1A1A"}
OURS = "#D55E00"


def load():
    """{(planner, K): {(scene, start): [coverage curves of its noise-map runs]}}"""
    out = {}
    for key, ids in RUNS.items():
        per = {}
        for mid in ids:
            for s in D.UNSEEN6:
                for k in range(5):
                    r = json.load(open(os.path.join(EPI, mid, f"{s}_s{k}.json")))
                    assert r["scene"] == s and int(r["start"]) == k and len(r["coverage_official"]) == 101
                    per.setdefault((s, k), []).append(np.asarray(r["coverage_official"], float))
        assert all(len(v) == len(ids) for v in per.values()) and len(per) == 30, key
        out[key] = per
    return out


def value(curves, a, T):
    return float(np.mean([D.metric(c, a, T) for c in curves]))


def scatter(ax, cv, kx, ky, a, T, rows, tag):
    xs, ys = [], []
    for key in sorted(cv[kx]):
        x, y = value(cv[kx][key], a, T), value(cv[ky][key], a, T)
        c = SC[key[0]]
        ax.scatter([x], [y], s=15, marker="o", facecolors="none" if key in INSIDE else c, edgecolors=c, lw=0.7, alpha=0.9, zorder=3)
        xs.append(x)
        ys.append(y)
        rows.append([tag, key[0], key[1], f"{x:.5f}", f"{y:.5f}"])
    return np.array(xs), np.array(ys)


def finish(ax, xs, ys, lo, hi, lab_y, lab_x, fs):
    ax.plot([lo, hi], [lo, hi], color="#333333", lw=0.6, zorder=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    w, l_ = int((ys > xs).sum()), int((ys < xs).sum())
    ax.text(0.97, 0.04, f"{lab_y} higher: {w}\n{lab_x} higher: {l_}", transform=ax.transAxes, fontsize=fs - 0.6, va="bottom", ha="right",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0))
    ax.tick_params(labelsize=fs - 1.2)
    ax.grid(color="#EEEEEE", lw=0.4)


def make(cv, a, T, name, rows):
    fs = 8.0
    fig, axs = plt.subplots(2, 4, figsize=(11.0, 6.05))
    lab = f"{'AUC' if a == 'AUC' else 'Cov'}@{T}"
    allv = [value(c, a, T) for d in cv.values() for c in d.values()]
    lo, hi = np.floor((min(allv) - 0.02) * 20) / 20, min(1.0, np.ceil((max(allv) + 0.01) * 20) / 20)
    for j, K in enumerate(KS):
        ax = axs[0, j]
        xs, ys = scatter(ax, cv, ("One-Step", K), ("CDGR", K), a, T, rows, f"{lab} CDGR vs One-Step K={K}")
        finish(ax, xs, ys, lo, hi, "CDGR", "One-Step", fs)
        ax.set_title(f"K = {K}" + ("  (full model)" if K == 4 else ""), fontsize=fs + 0.6)
        ax.set_xlabel(f"One-Step {lab}", fontsize=fs)
        ax.text(0.03, 0.97, f"mean gain {np.mean(ys - xs):+.3f}", transform=ax.transAxes, fontsize=fs - 0.8, va="top", ha="left", color=OURS)
    axs[0, 0].set_ylabel(f"CDGR {lab}", fontsize=fs)
    for j, K in enumerate((1, 2, 8)):
        ax = axs[1, j]
        xs, ys = scatter(ax, cv, ("CDGR", 4), ("CDGR", K), a, T, rows, f"{lab} CDGR K={K} vs K=4")
        finish(ax, xs, ys, lo, hi, f"K = {K}", "K = 4", fs)
        ax.set_title(f"CDGR: K = {K} vs. K = 4", fontsize=fs + 0.6)
        ax.set_xlabel(f"K = 4 {lab}", fontsize=fs)
        ax.set_ylabel(f"K = {K} {lab}", fontsize=fs)
        ax.text(0.03, 0.97, f"mean diff {np.mean(ys - xs):+.3f}", transform=ax.transAxes, fontsize=fs - 0.8, va="top", ha="left", color="#333333")
    ax = axs[1, 3]
    xk = np.log2(KS)
    for s in D.UNSEEN6:
        v = [np.mean([value(cv[("CDGR", K)][(s, k)], a, T) for k in range(5)]) for K in KS]
        ax.plot(xk, v, color=SC[s], lw=0.7, alpha=0.55, zorder=1)
    for pl, ls, mk in (("CDGR", "-", "o"), ("One-Step", "--", "D")):
        m = [np.mean([value(cv[(pl, K)][(s, k)], a, T) for s in D.UNSEEN6 for k in range(5)]) for K in KS]
        ax.plot(xk, m, color=OURS, lw=1.4, ls=ls, marker=mk, ms=4, mfc=OURS if pl == "CDGR" else "white", mec=OURS, zorder=3, label=f"{pl} (mean)")
    ax.set_xticks(xk)
    ax.set_xticklabels([str(K) for K in KS])
    ax.set_xlim(-0.2, xk[-1] + 0.2)
    ax.set_xlabel("number of hypotheses K", fontsize=fs)
    ax.set_ylabel(lab, fontsize=fs)
    ax.set_title("Mean vs. K (thin: scenes, CDGR)", fontsize=fs + 0.6)
    ax.tick_params(labelsize=fs - 1.2)
    ax.grid(color="#EEEEEE", lw=0.4)
    ax.legend(fontsize=fs - 1.6, loc="center right", bbox_to_anchor=(1.0, 0.40), frameon=False)
    hs = [Line2D([0], [0], marker="o", ls="", color=c, markersize=4) for c in SC.values()] + \
         [Line2D([0], [0], marker="o", ls="", markerfacecolor="none", markeredgecolor="#333333", markersize=4)]
    fig.legend(hs, [D.SHORT[s] for s in SC] + ["start inside the mesh"], loc="lower center", ncol=7, fontsize=fs - 0.5,
               bbox_to_anchor=(0.5, -0.005), frameon=False)
    fig.subplots_adjust(wspace=0.34, hspace=0.36, bottom=0.11, top=0.95, left=0.06, right=0.985)
    RD.save(fig, os.path.join(HERE, name))
    plt.close(fig)


def main():
    cv = load()
    t3 = {(r["planner"], int(r["K"])): r for r in csv.DictReader(open(T3))}
    for key in RUNS:                                                    # means over the 30 episodes = main Table 3 v4
        for col, a, T in (("AUC@20", "AUC", 20), ("AUC@100", "AUC", 100), ("Final", "Cov", 100)):
            m = np.mean([np.mean([value(cv[key][(s, k)], a, T) for k in range(5)]) for s in D.UNSEEN6])
            assert f"{m:.4f}" == t3[key][col], (key, col, m, t3[key][col])
    rows = []
    make(cv, "AUC", 100, "fig4_v1", rows)
    make(cv, "AUC", 20, "fig4_v1_auc20", rows)
    with open(os.path.join(HERE, "fig4_values.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["panel", "scene", "start", "x", "y"]] + rows)
    print("fig4 written; means match Table 3 v4")


if __name__ == "__main__":
    main()
