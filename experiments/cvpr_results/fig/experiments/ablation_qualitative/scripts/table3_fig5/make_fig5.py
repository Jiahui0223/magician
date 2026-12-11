"""EXP9 Figure 5 -- accuracy vs decision latency for the 8 Table 3 cells (K x planner) + MAGICIAN beam (CPU only).

Accuracy (y): All-14 AUC@20 / AUC@100 of the Table 3 cells, read from fig/table3/table3_hypothesis_planning.csv (70 closed-loop episodes
per cell, 95 % scene-bootstrap CI); MAGICIAN = MAG-B All-14 from the same manifest (Table 1 row, same CI method).
Latency (x): exclusive-L40S replays of the SAME 14 V3-T0-D1 trajectories (start 0 of every scene, t = 10..99 -> 90 decisions per
trajectory, 1,260 per configuration), EXP8-R2 driver; decision latency = planner decision_s - p1_s (EXP8 / R2 definition, read with the
frozen EXP8 loader eff_analyze.load_run). MAGICIAN = EXP8-R2 set Q (MAG-B replayed on the same 14 V3-T0-D1 trajectories, same window,
decision = occ_s + novelty_s + beam_s). Point = pooled median over the 1,260 decisions; horizontal bar = pooled IQR (25th-75th pct).
The timing cohort (14 trajectories) differs from the accuracy cohort (70 closed-loop episodes): stated in the caption.
Replays of K/planner variants other than K4D2 follow the recorded K4D2 actions, so their own picks differ at some steps (expected:
only compute is measured); K4D2 must reproduce 100/100 picks.
Outputs fig/fig5/: fig5_accuracy_latency_tradeoff.{pdf,png,csv}, fig5_timing_per_run.csv, fig5_checks.csv, fig5_caption.txt."""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "scripts"))   # fig/scripts
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "efficiency", "scripts"))
import cvpr_lib as L  # noqa: E402
import render as RD  # noqa: E402
import eff_analyze as EA  # noqa: E402  (frozen EXP8 loader: decision = decision_s - p1_s for RAYSCOUT, occ + novelty + beam for MAGICIAN)

plt = RD.plt
OUT = os.path.join(L.FIG, "fig5")
W9 = os.path.join(L.REPO, "work_dirs", "cvpr_results", "exp9_ablation_qualitative", "timing")
R2 = os.path.join(L.REPO, "work_dirs", "cvpr_results", "efficiency", "exp8_r2", "runs")
WIN = (10, 99)
KS = (1, 2, 4, 8)
PLAN = {1: "One-Step", 2: "CDGR"}
ORANGE, GREY = RD.STYLE["V3-T0-D1"]["color"], RD.STYLE["MAG-B"]["color"]
CAPTION = ("Accuracy-latency trade-off of the hypothesis count K and the planner (Macarons++). y: All-14 AUC@20 (a) and AUC@100 (b) of the "
           "Table 3 cells, each from 70 closed-loop episodes (14 scenes x 5 official starts), with 95% scene-bootstrap CIs. x: median decision "
           "latency (map state available -> selected action) measured by exclusive-GPU replays (one NVIDIA L40S, one planner process) of the "
           "same 14 trajectories (Ours K=4 + CDGR, start 0 of every scene, steps 10-99, 1,260 decisions per configuration), with the "
           "interquartile range as horizontal bars; the timing states are identical for every configuration but are not the 70 episodes "
           "behind the accuracy values. MAGICIAN (beam 10x10, grey) is timed on the same 14 trajectories and states (EXP8-R2); its accuracy is "
           "its Table 1 All-14 value. Vertical bars are CIs of each mean; paired differences between configurations (same scenes and starts) "
           "are much tighter and are reported with Table 3.")


def stats(x):
    x = np.asarray(x, float)
    return {"n": len(x), "median": float(np.median(x)), "p25": float(np.percentile(x, 25)), "p75": float(np.percentile(x, 75)), "p95": float(np.percentile(x, 95)),
            "mean": float(x.mean())}


def logs_meta():
    """per (method, scene): GPU processes running before the replay started and the node load (r9_timing.sh log lines)."""
    meta = {}
    for f in glob.glob(os.path.join(W9, "logs", "timing_*.log")):
        for line in open(f):
            m = re.match(r"=== (\S+ \S+) (\S+) (\S+) load (\S+) \S+ \S+ gpu-procs-before (\d+)", line)
            if m:
                meta[(m.group(2), m.group(3))] = {"when": m.group(1), "load1": float(m.group(4)), "gpu_procs_before": int(m.group(5))}
    return meta


def load_runs(root, method):
    out = {}
    for s in L.SCENE_ORDER:
        d = os.path.join(root, method, f"V3-T0-D1_{s}_s0")
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        m, summ, rows, peak = EA.load_run(d)
        out[s] = {"summ": summ, "rows": sorted(rows, key=lambda r: r["t"]), "peak": peak, "dir": d}
    return out


def timing():
    meta = logs_meta()
    T, per_run = {}, []
    cfgs = [(f"OURS-K{K}D{d}", os.path.join(W9, "runs"), "EXP9 re-measured") for d in (1, 2) for K in KS] + [("OURS-K4D2", R2, "EXP8-R2 set P"), ("MAG-B", R2, "EXP8-R2 set Q")]
    for meth, root, src in cfgs:
        runs = load_runs(root, meth)
        win = {s: [r for r in x["rows"] if WIN[0] <= r["t"] <= WIN[1]] for s, x in runs.items()}
        dec = [r["decision"] for s in win for r in win[s]]
        cyc = [r["cycle"] for s in win for r in win[s]]
        pk = [x["summ"]["picks_equal_recorded"] for x in runs.values()]
        T[(meth, src)] = {"n_runs": len(runs), "n_dec": len(dec), "dec": stats(dec) if dec else None, "cyc": stats(cyc) if cyc else None,
                          "run_medians": {s: float(np.median([r["decision"] for r in w])) for s, w in win.items()},
                          "picks": (sum(int(p.split("/")[0]) for p in pk), sum(int(p.split("/")[1]) for p in pk)),
                          "hosts": sorted({x["summ"].get("host") for x in runs.values()}), "gpus": sorted({x["summ"].get("gpu") for x in runs.values()}),
                          "steps_ok": all(len(x["rows"]) == 100 and [r["t"] for r in x["rows"]] == list(range(100)) for x in runs.values()),
                          "gen": stats([r.get("l1_generation_total") or 0.0 for s in win for r in win[s]]) if meth.startswith("OURS") else None,
                          "pol": stats([r.get("policy") or 0.0 for s in win for r in win[s]]) if meth.startswith("OURS") else None}
        for s, x in runs.items():
            w = win[s]
            mt = meta.get((meth, s), {}) if src == "EXP9 re-measured" else {}
            per_run.append([meth, src, s, 0, x["summ"].get("host"), x["summ"].get("gpu"), x["summ"].get("cuda_visible_devices"), len(x["rows"]), len(w),
                            x["summ"]["picks_equal_recorded"], repr(float(np.median([r["decision"] for r in w]))), repr(float(np.percentile([r["decision"] for r in w], 25))),
                            repr(float(np.percentile([r["decision"] for r in w], 75))), repr(float(np.median([r["cycle"] for r in w]))), repr(float(x["peak"] or 0.0)),
                            mt.get("gpu_procs_before", ""), mt.get("load1", ""), os.path.relpath(x["dir"], L.REPO)])
    return T, per_run


def accuracy():
    t3 = {(int(r["K"]), int(r["planning_depth"])): r for r in csv.DictReader(open(os.path.join(L.FIG, "table3", "table3_hypothesis_planning.csv")))}
    acc = {}
    for c, r in t3.items():
        acc[c] = {n: (float(r[n]), float(r[f"{n}_ci95_lo"]), float(r[f"{n}_ci95_hi"])) for n in ("AUC@20", "AUC@100", "Final")}
        acc[c]["method_id"], acc[c]["n_episodes"] = r["method_id"], int(r["n_episodes"])
    tab = L.scene_table(L.load_manifest("MAG-B"), ["AUC@20", "AUC@100", "Final"])
    assert len(tab) == 14
    acc["MAG"] = {n: L.boot_ci([tab[s][n] for s in L.SCENE_ORDER]) for n in ("AUC@20", "AUC@100", "Final")}
    acc["MAG"]["method_id"], acc["MAG"]["n_episodes"] = "MAG-B", len(L.load_manifest("MAG-B"))
    return acc


def pareto(points):
    """points {key: (latency, auc)} -> set of keys not dominated (another point with <= latency and >= auc, one strictly)."""
    return {k for k, (x, y) in points.items() if not any((x2 <= x and y2 >= y) and (x2 < x or y2 > y) for k2, (x2, y2) in points.items() if k2 != k)}


def draw(acc, T):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"wspace": 0.30})
    off = {(1, 1): (-5, -6), (2, 1): (0, 7), (4, 1): (0, -9), (8, 1): (5, -7), (1, 2): (-5, 5), (2, 2): (0, 8), (4, 2): (0, 9), (8, 2): (5, 6)}
    for ax, n, tag in ((axs[0], "AUC@20", "(a)"), (axs[1], "AUC@100", "(b)")):
        for d, ls, mk, face in ((1, (0, (3, 2)), "D", "white"), (2, "-", "o", ORANGE)):
            xs, ys = [], []
            for K in KS:
                st = T[(f"OURS-K{K}D{d}", "EXP9 re-measured")]["dec"]
                y, lo, hi = acc[(K, d)][n]
                x = st["median"]
                xs.append(x); ys.append(y)
                ax.errorbar(x, y, xerr=[[x - st["p25"]], [st["p75"] - x]], yerr=[[y - lo], [hi - y]], fmt="none", ecolor=ORANGE, elinewidth=0.6, alpha=0.4, capsize=0, zorder=2)
                full = (K, d) == (4, 2)
                ax.plot(x, y, marker=mk, ms=6.2 if full else 5.2, mfc=face, mec="k" if full else ORANGE, mew=1.3 if full else 1.1, ls="none", zorder=4)
                dx, dy = off[(K, d)]
                ax.annotate(f"K={K}", (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.6, ha="right" if dx < 0 else ("left" if dx > 0 else "center"),
                            va="bottom" if dy > 0 else "top", color="#222222", zorder=5)
            ax.plot(xs, ys, color=ORANGE, lw=0.9, ls=ls, alpha=0.8, zorder=3)
        st = T[("MAG-B", "EXP8-R2 set Q")]["dec"]
        y, lo, hi = acc["MAG"][n]
        ax.errorbar(st["median"], y, xerr=[[st["median"] - st["p25"]], [st["p75"] - st["median"]]], yerr=[[y - lo], [hi - y]], fmt="none", ecolor=GREY, elinewidth=0.6, alpha=0.6, capsize=0)
        ax.plot(st["median"], y, marker="s", ms=5.6, mfc=GREY, mec=GREY, ls="none", zorder=4)
        ax.annotate("MAGICIAN", (st["median"], y), xytext=(-11, 0), textcoords="offset points", fontsize=6.8, ha="right", va="center", color="#333333")
        ax.set_xscale("log")
        ax.set_xticks([0.3, 0.5, 1, 2, 5, 10]); ax.set_xticklabels(["0.3", "0.5", "1", "2", "5", "10"]); ax.minorticks_off()
        ax.set_xlim(0.2, 10)
        ax.set_xlabel("Median decision latency (s, log scale)")
        ax.set_ylabel(f"{n} (All-14)")
        ax.set_title(f"{tag} {n} vs. decision latency", fontsize=9)
        ax.grid(color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=ORANGE, ls="-", marker="o", mfc=ORANGE, mec=ORANGE, ms=5, lw=0.9, label="Ours, CDGR"),
         Line2D([], [], color=ORANGE, ls=(0, (3, 2)), marker="D", mfc="white", mec=ORANGE, ms=4.6, lw=0.9, label="Ours, One-Step"),
         Line2D([], [], color=GREY, ls="none", marker="s", mfc=GREY, mec=GREY, ms=5, label="MAGICIAN (beam)"),
         Line2D([], [], color="none", marker="o", mfc=ORANGE, mec="k", mew=1.3, ms=5.6, label="full model (K=4, CDGR)")]
    axs[0].legend(handles=h, fontsize=6.6, loc="lower left", handlelength=2.2, borderaxespad=0.3)
    return fig


def main():
    T, per_run = timing()
    acc = accuracy()
    checks = []
    meta = logs_meta()
    for d in (1, 2):
        for K in KS:
            m = f"OURS-K{K}D{d}"
            t = T[(m, "EXP9 re-measured")]
            pb = [meta.get((m, s), {}).get("gpu_procs_before") for s in L.SCENE_ORDER]
            ok = t["n_runs"] == 14 and t["n_dec"] == 1260 and t["steps_ok"] and t["gpus"] == ["NVIDIA L40S"] and all(p == 0 for p in pb)
            checks.append(["timing", m, "14 replays x 100 steps, window t=10..99 = 1,260 decisions, NVIDIA L40S, 0 GPU processes before each run", "PASS" if ok else "FAIL",
                           f"runs {t['n_runs']}, decisions {t['n_dec']}, hosts {t['hosts']}, gpus {t['gpus']}, gpu-procs-before {sorted(set(pb), key=str)}, picks {t['picks'][0]}/{t['picks'][1]}"])
    k4 = T[("OURS-K4D2", "EXP9 re-measured")]
    checks.append(["determinism", "OURS-K4D2", "re-measured K4D2 (= recorded planner) reproduces every recorded pick", "PASS" if k4["picks"] == (1400, 1400) else "FAIL", f"{k4['picks'][0]}/{k4['picks'][1]}"])
    q = T[("MAG-B", "EXP8-R2 set Q")]
    checks.append(["magician", "MAG-B set Q", "EXP8-R2 set Q = MAGICIAN on the same 14 V3-T0-D1 trajectories, 1,260 decisions, L40S", "PASS" if q["n_runs"] == 14 and q["n_dec"] == 1260 and q["gpus"] == ["NVIDIA L40S"] else "FAIL",
                   f"runs {q['n_runs']}, decisions {q['n_dec']}, hosts {q['hosts']}, picks {q['picks'][0]}/{q['picks'][1]} (differ by design: MAGICIAN's own choice on Ours' states)"])
    r2p = T[("OURS-K4D2", "EXP8-R2 set P")]
    dm = k4["dec"]["median"] - r2p["dec"]["median"]
    per = [k4["run_medians"][s] - r2p["run_medians"][s] for s in L.SCENE_ORDER]
    checks.append(["consistency", "OURS-K4D2", "re-measured K4D2 pooled median vs EXP8-R2 set P (same 14 trajectories, different node: gpu114 vs gpu116)", "INFO",
                   f"EXP9 {k4['dec']['median']:.3f} s vs R2 {r2p['dec']['median']:.3f} s, diff {dm:+.3f} s ({100 * dm / r2p['dec']['median']:+.1f} %); per-trajectory median diff "
                   f"mean {np.mean(per):+.3f} s, range [{min(per):+.3f}, {max(per):+.3f}]; R2 picks {r2p['picks'][0]}/{r2p['picks'][1]}"])
    t3 = {(int(r["K"]), int(r["planning_depth"])): r for r in csv.DictReader(open(os.path.join(L.FIG, "table3", "table3_hypothesis_planning.csv")))}
    worst = 0.0
    for (K, d), r in t3.items():
        tab = L.scene_table(L.load_manifest(r["method_id"]), ["AUC@20", "AUC@100"])
        for n in ("AUC@20", "AUC@100"):
            worst = max(worst, abs(float(np.mean([tab[s][n] for s in L.SCENE_ORDER])) - acc[(K, d)][n][0]))
    checks.append(["accuracy", "8 cells", "plotted AUC@20 / AUC@100 == Table 3 CSV == recomputation from manifest/episodes.csv", "PASS" if worst < 1e-12 and len(t3) == 8 else "FAIL", f"max abs diff {worst:.1e}"])
    t1 = {r["method_id"]: r for r in csv.DictReader(open(os.path.join(L.FIG, "table1", "table1_all14_full.csv")))}
    dmag = max(abs(acc["MAG"][n][0] - float(t1["MAG-B"][n])) for n in ("AUC@20", "AUC@100"))
    checks.append(["accuracy", "MAG-B", "MAGICIAN AUC == Table 1 All-14 (70 episodes)", "PASS" if dmag < 1e-12 and acc["MAG"]["n_episodes"] == 70 else "FAIL", f"max abs diff {dmag:.1e}"])
    # plot data
    pts20 = {(K, d): (T[(f"OURS-K{K}D{d}", "EXP9 re-measured")]["dec"]["median"], acc[(K, d)]["AUC@20"][0]) for d in (1, 2) for K in KS}
    pts100 = {(K, d): (T[(f"OURS-K{K}D{d}", "EXP9 re-measured")]["dec"]["median"], acc[(K, d)]["AUC@100"][0]) for d in (1, 2) for K in KS}
    pts20["MAG"] = (q["dec"]["median"], acc["MAG"]["AUC@20"][0])
    pts100["MAG"] = (q["dec"]["median"], acc["MAG"]["AUC@100"][0])
    p20, p100 = pareto(pts20), pareto(pts100)
    rows = []
    for key in [(K, d) for d in (1, 2) for K in KS] + ["MAG"]:
        if key == "MAG":
            t, lab, K, pl, src = q, "MAGICIAN (beam 10x10)", "", "beam", "EXP8-R2 set Q (MAG-B on the 14 V3-T0-D1 trajectories)"
        else:
            K, d = key
            t, lab, pl, src = T[(f"OURS-K{K}D{d}", "EXP9 re-measured")], f"Ours K={K} {PLAN[d]}", PLAN[d], "EXP9 exclusive replay (14 V3-T0-D1 trajectories)"
        a = acc[key]
        rows.append([lab, a["method_id"], K, pl, int(key == (4, 2)), a["n_episodes"], repr(a["AUC@20"][0]), repr(a["AUC@20"][1]), repr(a["AUC@20"][2]), repr(a["AUC@100"][0]),
                     repr(a["AUC@100"][1]), repr(a["AUC@100"][2]), repr(a["Final"][0]), src, t["n_runs"], t["n_dec"], repr(t["dec"]["median"]), repr(t["dec"]["p25"]), repr(t["dec"]["p75"]),
                     repr(t["dec"]["p95"]), repr(t["dec"]["mean"]), repr(float(np.mean(list(t["run_medians"].values())))), repr(t["cyc"]["median"]),
                     repr(t["gen"]["median"]) if t["gen"] else "", repr(t["pol"]["median"]) if t["pol"] else "", f"{t['picks'][0]}/{t['picks'][1]}",
                     ";".join(t["hosts"]), ";".join(t["gpus"]), int(key in p20), int(key in p100)])
    rows.append(["Ours K=4 CDGR (EXP8-R2 set P, consistency reference only, not plotted)", "V3-T0-D1", 4, "CDGR", 0, "", "", "", "", "", "", "", "", "EXP8-R2 set P", r2p["n_runs"], r2p["n_dec"],
                 repr(r2p["dec"]["median"]), repr(r2p["dec"]["p25"]), repr(r2p["dec"]["p75"]), repr(r2p["dec"]["p95"]), repr(r2p["dec"]["mean"]),
                 repr(float(np.mean(list(r2p["run_medians"].values())))), repr(r2p["cyc"]["median"]), repr(r2p["gen"]["median"]), repr(r2p["pol"]["median"]),
                 f"{r2p['picks'][0]}/{r2p['picks'][1]}", ";".join(r2p["hosts"]), ";".join(r2p["gpus"]), "", ""])
    L.write_csv(os.path.join(OUT, "fig5_accuracy_latency_tradeoff.csv"),
                ["label", "accuracy_method_id", "K", "planner", "full_model", "n_closed_loop_episodes", "AUC@20", "AUC@20_ci95_lo", "AUC@20_ci95_hi", "AUC@100", "AUC@100_ci95_lo",
                 "AUC@100_ci95_hi", "Final", "timing_source", "n_timing_trajectories", "n_decisions", "decision_median_s", "decision_p25_s", "decision_p75_s", "decision_p95_s",
                 "decision_mean_s", "decision_mean_of_trajectory_medians_s", "cycle_median_s(decision+map update)", "l1_generation_median_s", "policy_scoring_median_s",
                 "picks_equal_recorded(sum over runs)", "hosts", "gpus", "pareto_AUC@20", "pareto_AUC@100"], rows)
    L.write_csv(os.path.join(OUT, "fig5_timing_per_run.csv"), ["method", "source", "scene", "start", "host", "gpu", "cuda_visible_devices", "n_steps", "n_window", "picks_equal_recorded",
                                                               "decision_median_s", "decision_p25_s", "decision_p75_s", "cycle_median_s", "peak_mem_gb", "gpu_procs_before", "load1_before", "run_dir"], per_run)
    L.write_csv(os.path.join(OUT, "fig5_checks.csv"), ["check", "item", "description", "result", "detail"], checks)
    # each Ours cell minus MAGICIAN (same 14 scenes x 5 starts; scene-paired bootstrap) -- accuracy only, latency ratio from the same-state replays
    tmag = L.scene_table(L.load_manifest("MAG-B"), ["AUC@20", "AUC@100", "Final"])
    pr = []
    for key in [(K, d) for d in (1, 2) for K in KS]:
        tc = L.scene_table(L.load_manifest(acc[key]["method_id"]), ["AUC@20", "AUC@100", "Final"])
        for n in ("AUC@20", "AUC@100", "Final"):
            m, lo, hi, ns, w, l_ = L.paired(tc, tmag, L.SCENE_ORDER, n)
            pr.append([acc[key]["method_id"], key[0], PLAN[key[1]], n, repr(m), repr(lo), repr(hi), "yes" if lo > 0 or hi < 0 else "no", ns, w, l_,
                       repr(q["dec"]["median"] / T[(f"OURS-K{key[0]}D{key[1]}", "EXP9 re-measured")]["dec"]["median"])])
    L.write_csv(os.path.join(OUT, "fig5_vs_magician_paired.csv"), ["method_id", "K", "planner", "metric", "ours_minus_magician", "ci95_lo", "ci95_hi", "ci_excludes_0", "n_scenes",
                                                                   "scene_wins", "scene_losses", "magician_over_ours_median_latency"], pr)
    open(os.path.join(OUT, "fig5_caption.txt"), "w").write(CAPTION + "\n")
    RD.save(draw(acc, T), os.path.join(OUT, "fig5_accuracy_latency_tradeoff"))
    return rows, checks


if __name__ == "__main__":
    rows, checks = main()
    for c in checks:
        print(f"[{c[3]}] {c[0]} {c[1]}: {c[4][:220]}")
    for r in rows:
        print(f"  {r[0][:40]:40s} AUC@20 {r[6][:6] if r[6] else '':6s} AUC@100 {r[9][:6] if r[9] else '':6s} | median {float(r[16]):.3f} s IQR [{float(r[17]):.3f}, {float(r[18]):.3f}] "
              f"p95 {float(r[19]):.3f} gen {r[23][:5]} pol {r[24][:5]} picks {r[25]} pareto20 {r[28]} pareto100 {r[29]}")
