"""Supplementary Fig. 4 v2 (user 2026-11-21): the main-results Fig. 5 design (accuracy vs decision latency of the hypothesis count K x
planner, + MAGICIAN) -- that figure is NOT in the final paper -- redone on the paper's ablation scope: the six unseen Macarons++ scenes
(paper Table 4 = fig/table3/table3_hypothesis_planning_v4.csv), three panels AUC@20 | AUC@100 | Final (the three columns of Table 4).
Accuracy (y): Table 4 values (30 closed-loop episodes per cell = Unseen-6 x 5 official starts; K = 1 / 2 averaged over the noise-map runs),
95 % scene-bootstrap CIs from the same csv; MAGICIAN = MAG-B Unseen-6 (Table 1 row), scene-bootstrap CI (cvpr_lib.boot_ci).
Latency (x): the EXP9 exclusive-L40S replays behind main Fig. 5, restricted to the six unseen scenes (start 0, t = 10..99 -> 90 decisions
per trajectory, 540 per configuration; loader / definitions imported from make_fig5.py, frozen EXP8 eff_analyze: decision = decision_s -
p1_s; MAGICIAN = EXP8-R2 set Q, occ + novelty + beam). Point = pooled median, horizontal bar = pooled IQR.
v3 (user 2026-11-21): legend closer to the panels; "MAGICIAN" without "(beam)"; the full model (K = 4, Joint-Coverage Replanning) is a
large plain orange star (no edge) instead of a black ring, legend "Seen2Map (full model, K = 4)". Data and numbers identical to v2.
v4 (user 2026-11-23, consistency audit "以正文为主"): the full model (K = 4, Joint-Coverage Replanning) latency now comes from the
SAME timing run as main-paper Table 2 (EXP8-R2 set P: 3.371 s median on Unseen-6; MAGICIAN = EXP8-R2 set Q 5.642 s, unchanged). v2 / v3 used
the EXP9 re-measurement of that configuration (3.343 s, same 6 trajectories / window / definition, different session and node, -0.8 %).
EXP8-R2 timed only these two configurations, so the other seven K x planner points stay EXP9 (the only timing of them). Asserted: the
full-model and MAGICIAN latencies equal fig/table2/table2_v3.csv (Plan column of paper Table 2) and the accuracy values equal Table 4.
Outputs: fig4_v4.{png,pdf}, fig4_v4.csv, fig4_v4_caption.txt. Usage: python make_fig4_v4.py   (seen2scene env, CPU)"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
F5DIR = os.path.join(REPO, "experiments", "cvpr_results", "fig", "experiments", "ablation_qualitative", "scripts", "table3_fig5")
sys.path.insert(0, F5DIR)
import make_fig5 as F5  # noqa: E402  (timing loader, stats, styles; read-only)

L, RD, plt = F5.L, F5.RD, F5.plt
UNSEEN6 = ["alhambra", "neuschwanstein", "eiffel", "bridge", "barts", "sestino_museum"]
T4 = os.path.join(REPO, "experiments", "cvpr_results", "fig", "table3", "table3_hypothesis_planning_v4.csv")
T2 = os.path.join(REPO, "experiments", "cvpr_results", "fig", "table2", "table2_v3.csv")      # paper Table 2 (Plan column)
KS, ORANGE, GREY = F5.KS, F5.ORANGE, F5.GREY
METRICS = (("AUC@20", "(a)"), ("AUC@100", "(b)"), ("Final", "(c)"))


def timing():
    T = {}
    cfgs = [(f"OURS-K{K}D{d}", F5.R2 if (K, d) == (4, 2) else F5.os.path.join(F5.W9, "runs")) for d in (1, 2) for K in KS] + [("MAG-B", F5.R2)]
    for meth, root in cfgs:
        runs = F5.load_runs(root, meth)
        assert all(s in runs for s in UNSEEN6), (meth, sorted(runs))
        dec = [r["decision"] for s in UNSEEN6 for r in runs[s]["rows"] if F5.WIN[0] <= r["t"] <= F5.WIN[1]]
        assert len(dec) == 6 * 90, (meth, len(dec))
        T[meth] = F5.stats(dec)
    return T


def accuracy():
    t4 = {(r["planner"], int(r["K"])): r for r in csv.DictReader(open(T4))}
    acc = {}
    for (pl, K), r in t4.items():
        assert int(r["n_episodes"]) in (30, 60, 120)
        acc[(K, 1 if pl == "One-Step" else 2)] = {n: (float(r[n]), float(r[f"{n}_ci95_lo"]), float(r[f"{n}_ci95_hi"])) for n, _ in METRICS}
    tab = L.scene_table(L.load_manifest("MAG-B"), [n for n, _ in METRICS])
    acc["MAG"] = {n: L.boot_ci([tab[s][n] for s in UNSEEN6]) for n, _ in METRICS}
    return acc


def draw(acc, T):
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw={"wspace": 0.38})
    off = {(1, 1): (-5, -6), (2, 1): (0, 7), (4, 1): (0, -9), (8, 1): (5, -7), (1, 2): (-5, 5), (2, 2): (0, 8), (4, 2): (0, 9), (8, 2): (5, 6)}
    for ax, (n, tag) in zip(axs, METRICS):
        for d, ls, mk, face in ((1, (0, (3, 2)), "D", "white"), (2, "-", "o", ORANGE)):
            xs, ys = [], []
            for K in KS:
                st = T[f"OURS-K{K}D{d}"]
                y, lo, hi = acc[(K, d)][n]
                x = st["median"]
                xs.append(x); ys.append(y)
                ax.errorbar(x, y, xerr=[[x - st["p25"]], [st["p75"] - x]], yerr=[[y - lo], [hi - y]], fmt="none", ecolor=ORANGE, elinewidth=0.6,
                            alpha=0.4, capsize=0, zorder=2)
                full = (K, d) == (4, 2)
                if full:                                                      # full model: large star (v3)
                    ax.plot(x, y, marker="*", ms=11.5, mfc=ORANGE, mec=ORANGE, mew=0.0, ls="none", zorder=6)
                else:
                    ax.plot(x, y, marker=mk, ms=4.6, mfc=face, mec=ORANGE, mew=1.0, ls="none", zorder=4)
                dx, dy = off[(K, d)]
                ax.annotate(f"K={K}", (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.0,
                            ha="right" if dx < 0 else ("left" if dx > 0 else "center"), va="bottom" if dy > 0 else "top", color="#222222", zorder=5)
            ax.plot(xs, ys, color=ORANGE, lw=0.9, ls=ls, alpha=0.8, zorder=3)
        st = T["MAG-B"]
        y, lo, hi = acc["MAG"][n]
        ax.errorbar(st["median"], y, xerr=[[st["median"] - st["p25"]], [st["p75"] - st["median"]]], yerr=[[y - lo], [hi - y]], fmt="none",
                    ecolor=GREY, elinewidth=0.6, alpha=0.6, capsize=0)
        ax.plot(st["median"], y, marker="s", ms=5.0, mfc=GREY, mec=GREY, ls="none", zorder=4)
        if n == "Final":                                                   # (c): label below the marker (left side holds K=8 labels)
            ax.annotate("MAGICIAN", (st["median"], y), xytext=(0, -9), textcoords="offset points", fontsize=6.2, ha="center", va="top", color="#333333")
        else:
            ax.annotate("MAGICIAN", (st["median"], y), xytext=(-9, 0), textcoords="offset points", fontsize=6.2, ha="right", va="center", color="#333333")
        ax.set_xscale("log")
        ax.set_xticks([0.3, 0.5, 1, 2, 5, 10]); ax.set_xticklabels(["0.3", "0.5", "1", "2", "5", "10"]); ax.minorticks_off()
        ax.set_xlim(0.2, 10)
        ax.set_xlabel("Median decision latency (s, log)", fontsize=7.2)
        ax.set_ylabel(n, fontsize=7.5)
        ax.set_title(f"{tag} {n} vs. latency", fontsize=8.2)
        ax.tick_params(labelsize=6.6)
        ax.grid(color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=ORANGE, ls="-", marker="o", mfc=ORANGE, mec=ORANGE, ms=4.6, lw=0.9, label="Ours, Joint-Coverage Replanning"),
         Line2D([], [], color=ORANGE, ls=(0, (3, 2)), marker="D", mfc="white", mec=ORANGE, ms=4.2, lw=0.9, label="Ours, One-Step"),
         Line2D([], [], color=GREY, ls="none", marker="s", mfc=GREY, mec=GREY, ms=4.6, label="MAGICIAN"),
         Line2D([], [], color="none", ls="none", marker="*", mfc=ORANGE, mec=ORANGE, mew=0.0, ms=9.5, label="Seen2Map (full model, K = 4)")]
    fig.legend(handles=h, fontsize=6.6, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=2.2)
    fig.subplots_adjust(bottom=0.255, top=0.90, left=0.075, right=0.99)
    return fig


def main():
    acc, T = accuracy(), timing()
    for n, v in (("AUC@20", 0.300), ("AUC@100", 0.686), ("Final", 0.901)):         # MAGICIAN Unseen-6 = Table 1 row
        assert f"{acc['MAG'][n][0]:.3f}" == f"{v:.3f}", (n, acc["MAG"][n])
    assert f"{acc[(4, 2)]['AUC@100'][0]:.3f}" == "0.783" and f"{acc[(4, 2)]['Final'][0]:.3f}" == "0.930"   # Seen2Map row of Table 1 / Table 4
    t2 = {r["method"]: float(r["planning_per_step_s"]) for r in csv.DictReader(open(T2))}
    assert abs(T["OURS-K4D2"]["median"] - t2["Seen2Map"]) < 1e-9 and abs(T["MAG-B"]["median"] - t2["MAGICIAN"]) < 1e-9, (T["OURS-K4D2"], t2)
    fig = draw(acc, T)
    RD.save(fig, os.path.join(HERE, "fig4_v4"))
    with open(os.path.join(HERE, "fig4_v4.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "K", "planner", "latency_median_s", "latency_p25_s", "latency_p75_s", "n_decisions"]
                   + [f"{n}{s}" for n, _ in METRICS for s in ("", "_ci95_lo", "_ci95_hi")])
        for d in (1, 2):
            for K in KS:
                st = T[f"OURS-K{K}D{d}"]
                w.writerow([f"OURS-K{K}D{d}", K, "One-Step" if d == 1 else "Joint-Coverage Replanning (CDGR)", f"{st['median']:.4f}", f"{st['p25']:.4f}",
                            f"{st['p75']:.4f}", st["n"]] + [f"{x:.4f}" for n, _ in METRICS for x in acc[(K, d)][n]])
        st = T["MAG-B"]
        w.writerow(["MAG-B", "", "beam 10x10", f"{st['median']:.4f}", f"{st['p25']:.4f}", f"{st['p75']:.4f}", st["n"]]
                   + [f"{x:.4f}" for n, _ in METRICS for x in acc["MAG"][n]])
    open(os.path.join(HERE, "fig4_v4_caption.txt"), "w").write(
        "Accuracy-latency trade-off of the sample count K and the planning strategy on the six unseen Macarons++ scenes (the setting of "
        "Table 4). y: AUC@20 (a), AUC@100 (b) and final coverage (c) of each configuration over 30 closed-loop episodes (6 scenes x 5 starts; "
        "K = 1, 2 averaged over noise maps), with 95% scene-bootstrap CIs. x: median per-step decision latency on one NVIDIA L40S (exclusive "
        "replays of the same six trajectories, steps 10-99, 540 decisions per configuration), with the interquartile range; Seen2Map (K = 4) and "
        "MAGICIAN use the timing of Table 2. Joint-Coverage "
        "Replanning (solid) dominates One-Step planning (dashed) at every K, already with K = 1, while larger K mainly adds latency.\n")
    for d in (1, 2):
        print(d, [(K, round(T[f'OURS-K{K}D{d}']['median'], 3)) for K in KS])
    print("MAG", round(T["MAG-B"]["median"], 3), "| fig4_v4 written")


if __name__ == "__main__":
    main()
