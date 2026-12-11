"""Supplementary figures that need no rendering (CPU; RUN_PLAN v1 §3.1): S2 per-scene / per-floor coverage curves, S3 episode-level
Ours-vs-MAGICIAN scatter, S7(b) Colosseum plateau removed by D-v2, S8 seed robustness, S9 coverage vs online compute (A2).
Data: supp_data.py (validated records) and the A2 timing runs (frozen EXP8 loader). Paper colours (render.STYLE) + line style / marker.
Inside-mesh starts (protocol audit + B3 check: alhambra s2, bannerman s1, neuschwanstein s2 / s4, sofia_church s0) are drawn hollow in S3
and kept in all means (numbers are never filtered). Outputs supplementary/fig_s{2,3,7,8,9}_*/ (pdf + png + csv of plotted values).
Usage: python make_supp_figs_cpu.py"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import supp_data as D  # noqa: E402
import render as RD  # noqa: E402  (fig/scripts, via supp_data's sys.path)
import matplotlib.pyplot as plt  # noqa: E402

SUPP = os.path.dirname(HERE)
STY = {"V3-T0-D1": dict(color="#D55E00", ls="-", lw=1.8, marker="o"), "MAG-B": dict(color="#555555", ls="--", lw=1.3, marker="s"),
       "MACARONS": dict(color="#0072B2", ls="-.", lw=1.1, marker="^"), "SCONE": dict(color="#009E73", ls=(0, (1.2, 1.2)), lw=1.1, marker="v"),
       "FISHERRF": dict(color="#CC79A7", ls=(0, (4, 1.5, 1, 1.5)), lw=1.0, marker="P"), "RANDOM": dict(color="#999999", ls=":", lw=1.0, marker="x")}
INSIDE = {("alhambra", 2), ("bannerman", 1), ("neuschwanstein", 2), ("neuschwanstein", 4), ("sofia_church", 0)}


def scene_mean_curve(cv, units):
    per = {u: np.mean([cv[k] for k in cv if k[0] == u], 0) for u in units}
    return np.mean(list(per.values()), 0), per


def legend_handles(methods):
    from matplotlib.lines import Line2D
    return [Line2D([0], [0], color=STY[m]["color"], ls=STY[m]["ls"], lw=STY[m]["lw"] + 0.4) for m in methods], [D.NAME[m] for m in methods]


def fig_s2(co, ci, split):
    out = os.path.join(SUPP, "fig_s2_curves")
    os.makedirs(out, exist_ok=True)
    order = [s for _, ss in (("U", D.OUT_GROUPS["Unseen-7"]), ("M", D.MAG_SEEN), ("T", D.TRAIN6)) for s in ss]
    tag = {s: ("unseen" if s in D.OUT_GROUPS["Unseen-7"] else ("MAGICIAN-seen" if s in D.MAG_SEEN else "Train-6")) for s in order}
    fig, axs = plt.subplots(3, 5, figsize=(10.2, 6.3), sharex=True, sharey=True)
    rows = []
    for ax, s in zip(axs.flat, order):
        for m in D.OUT_METHODS:
            c = np.mean([co[m][(s, k)] for k in range(5)], 0)
            ax.plot(np.arange(101), c, color=STY[m]["color"], ls=STY[m]["ls"], lw=STY[m]["lw"])
            rows.append([s, m] + [f"{x:.5f}" for x in c])
        ax.set_title(f"{D.SHORT[s]}" + (" *" if s == "sofia_church" else ""), fontsize=8, fontweight="bold" if tag[s] == "unseen" else "normal",
                     color="#111111" if tag[s] == "unseen" else "#666666", pad=3)
        ax.grid(color="#E6E6E6", lw=0.4)
        ax.set_ylim(0, 1.02)
        ax.set_xlim(0, 100)
        ax.tick_params(labelsize=6.5)
    for ax in axs[-1]:
        ax.set_xlabel("step", fontsize=7.5)
    for ax in axs[:, 0]:
        ax.set_ylabel("coverage", fontsize=7.5)
    h, lab = legend_handles(D.OUT_METHODS)
    fig.legend(h, lab, loc="lower center", ncol=6, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.text(0.5, 0.035, "Bold titles: scenes no method was trained on (row 1 + Colosseum / Pantheon are in MAGICIAN's training set; last 6 in both). "
             "* St. Sofia: protocol v1.1. Mean of 5 starts.", ha="center", fontsize=6.3, color="#555555")
    fig.subplots_adjust(hspace=0.32, wspace=0.12, bottom=0.12)
    RD.save(fig, os.path.join(out, "fig_s2a_macaronspp_curves"))
    with open(os.path.join(out, "fig_s2a_values.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["scene", "method"] + [f"c{t}" for t in range(101)]] + rows)
    HO = sorted(u for u, v in split.items() if v == "HO")
    VS = sorted(u for u, v in split.items() if v == "VALSEL")
    fig, axs = plt.subplots(4, 6, figsize=(11.0, 7.4), sharex=True, sharey=True)
    rows = []
    for ax, lv in zip(axs.flat, HO + VS):
        for m in D.IN_METHODS:
            c = np.mean([ci[m][k] for k in ci[m] if k[0] == lv], 0)
            ax.plot(np.arange(151), c, color=STY[m]["color"], ls=STY[m]["ls"], lw=STY[m]["lw"])
            rows.append([lv, m] + [f"{x:.5f}" for x in c])
        ax.set_title(("" if lv in HO else "[val] ") + lv, fontsize=6.6, pad=2, color="#111111" if lv in HO else "#666666")
        ax.grid(color="#E6E6E6", lw=0.4)
        ax.set_ylim(0, 1.0)
        ax.set_xlim(0, 150)
        ax.tick_params(labelsize=6)
    for ax in list(axs.flat)[len(HO + VS):]:
        ax.axis("off")
    h, lab = legend_handles(D.IN_METHODS)
    fig.legend(h, lab, loc="lower center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, -0.005))
    fig.text(0.5, 0.03, "MP3D-150, mean of 2 starts per floor ($C_{obs}$). First 12: HO-12 (never used for training or selection); "
             "[val]: VALSEL-10.", ha="center", fontsize=6.3, color="#555555")
    fig.subplots_adjust(hspace=0.35, wspace=0.1, bottom=0.09)
    RD.save(fig, os.path.join(out, "fig_s2b_mp3d_curves"))
    with open(os.path.join(out, "fig_s2b_values.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["level", "method"] + [f"c{t}" for t in range(151)]] + rows)


def fig_s3(co, ci, split):
    out = os.path.join(SUPP, "fig_s3_scatter")
    os.makedirs(out, exist_ok=True)
    grp_col = {"unseen": "#1A1A1A", "MAG-seen": "#56B4E9", "Train-6": "#B0B0B0", "HO": "#1A1A1A", "VALSEL": "#B0B0B0"}
    panels = [("Macarons++ AUC@100", co, "AUC", 100, D.SCENES15), ("Macarons++ Final", co, "Cov", 100, D.SCENES15),
              ("MP3D AUC@150", ci, "AUC", 150, None), ("MP3D Final (step 150)", ci, "Cov", 150, None)]
    fig, axs = plt.subplots(1, 4, figsize=(11.0, 3.0))
    rows = []
    for ax, (title, cv, a, T, scenes) in zip(axs, panels):
        xs, ys = [], []
        for key in sorted(cv["V3-T0-D1"]):
            u, k = key
            x, y = D.metric(cv["MAG-B"][key], a, T), D.metric(cv["V3-T0-D1"][key], a, T)
            if scenes is not None:
                g = "unseen" if u in D.OUT_GROUPS["Unseen-7"] else ("MAG-seen" if u in D.MAG_SEEN else "Train-6")
            else:
                g = split[u]
            hollow = key in INSIDE
            ax.scatter([x], [y], s=13, marker="o", facecolors="none" if hollow else grp_col[g], edgecolors=grp_col[g], lw=0.7, alpha=0.9, zorder=3)
            xs.append(x)
            ys.append(y)
            rows.append([title, u, k, g, f"{x:.5f}", f"{y:.5f}", int(hollow)])
        lo = min(xs + ys) - 0.03
        ax.plot([lo, 1], [lo, 1], color="#333333", lw=0.6, zorder=1)
        ax.set_xlim(lo, 1.012)
        ax.set_ylim(lo, 1.012)
        ax.set_aspect("equal")
        w, l_ = sum(y > x for x, y in zip(xs, ys)), sum(y < x for x, y in zip(xs, ys))
        ax.text(0.97, 0.04, f"Ours higher: {w}\nMAGICIAN higher: {l_}", transform=ax.transAxes, fontsize=6.6, va="bottom", ha="right",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0))
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("MAGICIAN", fontsize=7.5)
        ax.tick_params(labelsize=6.5)
        ax.grid(color="#EEEEEE", lw=0.4)
    axs[0].set_ylabel("Seen2Map (Ours)", fontsize=7.5)
    from matplotlib.lines import Line2D
    hs = [Line2D([0], [0], marker="o", ls="", color=c, markersize=4) for c in ("#1A1A1A", "#56B4E9", "#B0B0B0")] + \
         [Line2D([0], [0], marker="o", ls="", markerfacecolor="none", markeredgecolor="#333333", markersize=4)]
    fig.legend(hs, ["unseen scenes / HO-12 floors", "MAGICIAN-seen scenes", "Train-6 scenes / VALSEL-10 floors", "start inside the mesh"],
               loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.06))
    fig.subplots_adjust(wspace=0.3, bottom=0.2)
    RD.save(fig, os.path.join(out, "fig_s3_episode_scatter"))
    with open(os.path.join(out, "fig_s3_values.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["panel", "unit", "start", "group", "magician", "ours", "inside_mesh_start"]] + rows)


def fig_s7b(co):
    out = os.path.join(SUPP, "fig_s7_failures")
    os.makedirs(out, exist_ok=True)
    fig, axs = plt.subplots(1, 5, figsize=(10.5, 2.3), sharey=True)
    rows = []
    for k, ax in enumerate(axs):
        for m, lab, st in (("MAG-B", "MAGICIAN", STY["MAG-B"]), ("V3-T0-D1", "Seen2Map (D1, main)", STY["V3-T0-D1"]),
                           ("V3-T0-DV2", "Seen2Map + D-v2", dict(color="#E69F00", ls="-", lw=1.5))):
            c = co[m][("colosseum", k)]
            ax.plot(np.arange(101), c, color=st["color"], ls=st["ls"], lw=st["lw"], label=lab)
            rows.append([k, m] + [f"{x:.5f}" for x in c])
        ax.set_title(f"Colosseum, start {k}", fontsize=8)
        ax.grid(color="#E6E6E6", lw=0.4)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 1)
        ax.set_xlabel("step", fontsize=7)
        ax.tick_params(labelsize=6.5)
    axs[0].set_ylabel("coverage", fontsize=7.5)
    axs[0].legend(fontsize=6.5, loc="lower right")
    fig.subplots_adjust(wspace=0.08)
    RD.save(fig, os.path.join(out, "fig_s7b_colosseum_dv2"))
    with open(os.path.join(out, "fig_s7b_values.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["start", "method"] + [f"c{t}" for t in range(101)]] + rows)


def fig_s8(co):
    out = os.path.join(SUPP, "fig_s8_seeds")
    os.makedirs(out, exist_ok=True)
    reps = [("V3-T0-D1-REP0", "rep 0 (main)", "-"), ("V3-T0-D1-REP1", "rep 1", "--"), ("V3-T0-D1-REP2", "rep 2", ":")]
    fig, axs = plt.subplots(1, 3, figsize=(10.6, 2.9), gridspec_kw=dict(width_ratios=[1, 1, 1.9]))
    for ax, (g, us) in zip(axs[:2], (("Unseen-6", D.UNSEEN6), ("All-15", D.SCENES15))):
        for m, lab, ls in reps:
            c, _ = scene_mean_curve(co[m], us)
            ax.plot(np.arange(101), c, color="#D55E00", ls=ls, lw=1.4, label=f"Seen2Map {lab}")
        c, _ = scene_mean_curve(co["MAG-B"], us)
        ax.plot(np.arange(101), c, color="#555555", ls="--", lw=1.2, label="MAGICIAN")
        ax.set_title(f"{g}: mean coverage", fontsize=8)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 1)
        ax.grid(color="#E6E6E6", lw=0.4)
        ax.set_xlabel("step", fontsize=7.5)
        ax.tick_params(labelsize=6.5)
    axs[0].set_ylabel("coverage", fontsize=7.5)
    axs[0].legend(fontsize=6.3, loc="lower right")
    ax = axs[2]
    order = D.OUT_GROUPS["Unseen-7"] + D.MAG_SEEN + D.TRAIN6
    rows = []
    for i, s in enumerate(order):
        v = [np.mean([D.metric(co[m][(s, k)], "AUC", 100) for k in range(5)]) for m, _, _ in reps]
        mg = np.mean([D.metric(co["MAG-B"][(s, k)], "AUC", 100) for k in range(5)])
        ax.plot([i, i], [min(v), max(v)], color="#D55E00", lw=2.2, alpha=0.45, solid_capstyle="round")
        ax.scatter([i] * 3, v, color="#D55E00", s=9, zorder=3)
        ax.scatter([i], [mg], marker="s", color="#555555", s=11, zorder=3)
        rows.append([s] + [f"{x:.5f}" for x in v] + [f"{mg:.5f}"])
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([D.SHORT[s].replace("Christ the ", "").replace("Statue of ", "").replace("Manhattan ", "") for s in order], rotation=60, ha="right", fontsize=6.3)
    ax.set_title("AUC@100 per scene: 3 seeds of Seen2Map (dots, range) vs MAGICIAN (square)", fontsize=8)
    ax.grid(axis="y", color="#E6E6E6", lw=0.4)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.axvline(len(D.OUT_GROUPS["Unseen-7"]) - 0.5, color="#BBBBBB", lw=0.6)
    ax.axvline(len(D.OUT_GROUPS["Unseen-7"]) + 1.5, color="#BBBBBB", lw=0.6)
    fig.subplots_adjust(wspace=0.22, bottom=0.27)
    RD.save(fig, os.path.join(out, "fig_s8_seed_robustness"))
    with open(os.path.join(out, "fig_s8_values.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["scene", "auc100_rep0", "auc100_rep1", "auc100_rep2", "auc100_magician"]] + rows)


def fig_s9():
    sys.path.insert(0, os.path.join(D.R, "experiments", "cvpr_results", "fig", "experiments", "efficiency", "scripts"))
    import eff_analyze as EA
    import json
    out = os.path.join(SUPP, "fig_s9_compute")
    os.makedirs(out, exist_ok=True)
    W = os.path.join(D.R, "work_dirs", "cvpr_results", "supplementary", "a2_time", "runs")
    who = {"V3-T0-D1": ("OURS-K4D2", "V3-T0-D1"), "MAG-B": ("MAG-B", "MAG-B")}
    ep = {}
    for m, (meth, src) in who.items():
        for s in D.SCENES14:
            for k in range(5):
                d = os.path.join(W, meth, f"{src}_{s}_s{k}")
                _, _, rows, _ = EA.load_run(d)
                cyc = np.asarray([r["cycle"] for r in sorted(rows, key=lambda r: r["t"])], float)
                c = np.asarray(json.load(open(os.path.join(D.R, "work_dirs", "cvpr_results", "table1", "episodes", src, f"{s}_s{k}.json")))["coverage_official"])
                ep[(m, s, k)] = (np.concatenate([[0.0], np.cumsum(cyc)]), c)
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 2.9))
    rows_out = []
    for ax, (g, us) in zip(axs[:2], (("Unseen-6", D.UNSEEN6), ("All-14", D.SCENES14))):
        tmin = min(ep[(m, s, k)][0][-1] for m in who for s in us for k in range(5))
        grid = np.linspace(0, tmin, 400)
        for m in who:
            per_scene = []
            for s in us:
                curves = []
                for k in range(5):
                    t, c = ep[(m, s, k)]
                    idx = np.searchsorted(t, grid, side="right") - 1          # step function: coverage updates when a step completes
                    curves.append(c[np.clip(idx, 0, 100)])
                per_scene.append(np.mean(curves, 0))
            mc = np.mean(per_scene, 0)
            ax.plot(grid / 60.0, mc, color=STY[m]["color"], ls=STY[m]["ls"], lw=1.6, label=D.NAME[m])
            rows_out += [[g, m, f"{x:.2f}", f"{y:.5f}"] for x, y in zip(grid[::10], mc[::10])]
        ax.axhline(0.8, color="#BBBBBB", lw=0.6, ls=":")
        ax.set_title(f"{g}: coverage vs online compute", fontsize=8)
        ax.set_xlabel("accumulated online compute (min)", fontsize=7.5)
        ax.set_xlim(0, tmin / 60.0)
        ax.set_ylim(0, 1)
        ax.grid(color="#E6E6E6", lw=0.4)
        ax.tick_params(labelsize=6.5)
    axs[0].set_ylabel("coverage", fontsize=7.5)
    axs[0].legend(fontsize=6.8, loc="lower right")
    ax = axs[2]
    a2 = {(r["method"], r["scene"], int(r["start"])): r for r in csv.DictReader(open(os.path.join(SUPP, "exp_a2_time_to_target", "results", "a2_per_episode.csv")))}
    for m, key, off in (("MAG-B", "MAG", -0.18), ("V3-T0-D1", "OURS", 0.18)):
        for i, s in enumerate(D.UNSEEN6):
            v = [float(a2[(key, s, k)]["compute_s_to_0.8_censored"]) for k in range(5)]
            r = [a2[(key, s, k)]["reached_0.8"] == "1" for k in range(5)]
            ax.scatter([i + off] * 5, v, s=12, marker=STY[m]["marker"], facecolors=[STY[m]["color"] if x else "none" for x in r],
                       edgecolors=STY[m]["color"], lw=0.7, zorder=3, label=D.NAME[m] if i == 0 else None)
    ax.set_xticks(range(6))
    ax.set_xticklabels([D.SHORT[s].replace("Manhattan ", "") for s in D.UNSEEN6], rotation=30, ha="right", fontsize=6.5)
    ax.set_ylabel("compute to 80% coverage (s)", fontsize=7.5)
    ax.set_title("Unseen-6, 5 starts per scene (hollow: 80% not reached)", fontsize=8)
    ax.grid(axis="y", color="#E6E6E6", lw=0.4)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.legend(fontsize=6.5, loc="upper right")
    fig.subplots_adjust(wspace=0.3, bottom=0.24)
    RD.save(fig, os.path.join(out, "fig_s9_coverage_vs_compute"))
    with open(os.path.join(out, "fig_s9_values.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["group", "method", "compute_s", "coverage"]] + rows_out)


def main():
    co = D.outdoor()
    ci, split = D.indoor()
    fig_s2(co, ci, split)
    fig_s3(co, ci, split)
    fig_s7b(co)
    fig_s8(co)
    fig_s9()
    print("done")


if __name__ == "__main__":
    main()
