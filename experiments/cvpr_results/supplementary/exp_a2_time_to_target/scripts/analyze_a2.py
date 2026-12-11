"""A2 -- time to 80 % coverage with 5 starts per scene (CPU, seen2scene env). Pre-declared readout (RUN_PLAN v1 §2, user 2026-11-19:
main Table 2 switches to this 5-start version whatever the result):
  per episode (each method replays its OWN Table 1 trajectory on one dedicated L40S, EXP8-R2 protocol): cycle_t = decision_s of step t
  (frozen EXP8 loader eff_analyze.load_run), C = canonical official coverage of that episode; first step s with C[s] >= 0.8 ->
  compute time = sum_{t<s} cycle_t; not reached -> censored at the budget (100 steps, total compute) and counted as not reached.
  Threshold 0.8 = R2's pre-registered main threshold, unchanged. Episodes whose replay picks differ from the record are invalid.
  Groups: Unseen-6 (main, 30 episodes / method) and All-14 (70). Reported: success rate, median steps, median compute time (censored at
  budget) over episodes, median over reached-only; paired difference Ours - MAGICIAN on episodes both reached (mean, bootstrap 95 % CI
  over episodes, 10,000, seed 0) and the ratio of the medians. Also per-step medians (t = 10..99) and the start-0 reproducibility of
  the R2 measurement (sum of cycle time, new node vs R2).
Outputs exp_a2_time_to_target/results/*.csv + printed summary. Usage: python analyze_a2.py"""
import csv
import json
import os
import sys

import numpy as np

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
sys.path.insert(0, os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "efficiency", "scripts"))
import eff_analyze as EA  # noqa: E402  (frozen EXP8 loaders)

W = os.path.join(R, "work_dirs", "cvpr_results", "supplementary", "a2_time")
OUT = os.path.join(R, "experiments", "cvpr_results", "supplementary", "exp_a2_time_to_target", "results")
R2T = os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "efficiency", "exp8_r2", "tables", "E_cov_per_episode.csv")
U6 = ["alhambra", "neuschwanstein", "eiffel", "bridge", "barts", "sestino_museum"]
A14 = ["dunnottar", "colosseum", "bannerman", "pantheon", "redeemer", "liberty", "pisa", "fushimi", "alhambra", "neuschwanstein", "eiffel",
       "bridge", "barts", "sestino_museum"]
WHO = {"OURS": ("OURS-K4D2", "V3-T0-D1"), "MAG": ("MAG-B", "MAG-B")}
THR = 0.8


def boot(v, n=10000, seed=0):
    v = np.asarray(v, float)
    if len(v) < 2:
        return None, None
    b = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def episode(who, s, k):
    m, src = WHO[who]
    d = os.path.join(W, "runs", m, f"{src}_{s}_s{k}")
    if not os.path.exists(os.path.join(d, "summary.json")):
        return None
    summ = json.load(open(os.path.join(d, "summary.json")))
    _, _, rows, _ = EA.load_run(d)
    rows = sorted(rows, key=lambda r: r["t"])
    pe = summ["picks_equal_recorded"]
    c = np.asarray(json.load(open(os.path.join(R, "work_dirs", "cvpr_results", "table1", "episodes", src, f"{s}_s{k}.json")))["coverage_official"], float)
    cyc = np.asarray([r["cycle"] for r in rows], float)
    valid = pe.split("/")[0] == pe.split("/")[1] and len(cyc) == 100 and len(c) == 101
    cum = np.concatenate([[0.0], np.cumsum(cyc)])
    hit = np.nonzero(c >= THR)[0]
    reached = bool(len(hit))
    step = int(hit[0]) if reached else 100
    return {"who": who, "scene": s, "start": k, "valid": valid, "picks": pe, "reached": reached, "steps": step,
            "time": float(cum[step]), "sum_cycle": float(cyc.sum()), "rows": rows}


def main():
    eps = {(w, s, k): e for w in WHO for s in A14 for k in range(5) if (e := episode(w, s, k)) is not None}
    print("replays found:", {w: sum(1 for x in eps if x[0] == w) for w in WHO}, "invalid:", [x for x, e in eps.items() if not e["valid"]])
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "a2_per_episode.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "scene", "start", "valid", "picks_equal", "reached_0.8", "steps_to_0.8", "compute_s_to_0.8_censored", "sum_cycle_s"])
        for (who, s, k), e in sorted(eps.items()):
            w.writerow([who, s, k, e["valid"], e["picks"], int(e["reached"]), e["steps"], f"{e['time']:.2f}", f"{e['sum_cycle']:.2f}"])
    summ = []
    for g, ss in (("Unseen-6", U6), ("All-14", A14)):
        keys = [(s, k) for s in ss for k in range(5) if all((w, s, k) in eps and eps[(w, s, k)]["valid"] for w in WHO)]
        if not keys:
            continue
        res = {}
        for who in WHO:
            E = [eps[(who, s, k)] for s, k in keys]
            res[who] = {"n": len(E), "succ": float(np.mean([e["reached"] for e in E])), "steps_med": float(np.median([e["steps"] for e in E])),
                        "time_med": float(np.median([e["time"] for e in E])),
                        "time_med_reached": float(np.median([e["time"] for e in E if e["reached"]])) if any(e["reached"] for e in E) else None}
        both = [(s, k) for s, k in keys if eps[("OURS", s, k)]["reached"] and eps[("MAG", s, k)]["reached"]]
        d = [eps[("OURS", s, k)]["time"] - eps[("MAG", s, k)]["time"] for s, k in both]
        lo, hi = boot(d)
        faster = sum(1 for x in d if x < 0)
        ratio = res["MAG"]["time_med"] / res["OURS"]["time_med"]
        summ.append([g, len(keys)] + [f"{res[w][x]:.3f}" if isinstance(res[w][x], float) else res[w][x] for w in WHO
                                      for x in ("succ", "steps_med", "time_med", "time_med_reached")]
                    + [len(both), f"{np.mean(d):.1f}" if d else "", f"{lo:.1f}" if lo is not None else "", f"{hi:.1f}" if hi is not None else "",
                       f"{faster}/{len(d)}", f"{ratio:.2f}"])
        print(f"\n== {g}: {len(keys)} paired episodes (5 starts x {len(keys) // 5} scenes)")
        for who in WHO:
            r = res[who]
            print(f"  {who:4s} success {r['succ']:.2f}  median steps {r['steps_med']:.0f}  median compute to 80 % {r['time_med']:.0f} s (censored at budget)"
                  f"  reached-only {r['time_med_reached']:.0f} s")
        print(f"  speed-up (median MAG / median Ours) {ratio:.2f}x ; paired diff Ours - MAG on {len(both)} episodes both reached: "
              f"{np.mean(d):+.1f} s [{lo:+.1f}, {hi:+.1f}], Ours faster {faster}/{len(d)}")
    with open(os.path.join(OUT, "a2_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "n_paired_episodes"] + [f"{who}_{x}" for who in WHO for x in ("success", "steps_median", "time_median_s_censored", "time_median_s_reached")]
                   + ["n_both_reached", "diff_mean_s", "ci_lo", "ci_hi", "ours_faster", "speedup_median_ratio"])
        w.writerows(summ)
    # per-step medians t = 10..99 (each method on its own trajectories)
    with open(os.path.join(OUT, "a2_per_step.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "method", "n_decisions", "plan_median_s", "cycle_median_s"])
        for g, ss in (("Unseen-6", U6), ("All-14", A14)):
            for who in WHO:
                rr = [r for (wh, s, k), e in eps.items() if wh == who and s in ss and e["valid"] for r in e["rows"] if 10 <= r["t"] <= 99]
                if rr:
                    w.writerow([g, who, len(rr), f"{np.median([r['decision'] for r in rr]):.4f}", f"{np.median([r['cycle'] for r in rr]):.4f}"])
    # reproducibility of the R2 start-0 measurement (same trajectories, new node)
    old = {(r["method"], r["unit"]): float(r["sum_cycle_s"]) for r in csv.DictReader(open(R2T)) if r["env"] == "out"}
    rep = []
    for who, lab in (("OURS", "RAYSCOUT"), ("MAG", "MAGICIAN")):
        for s in A14:
            e = eps.get((who, s, 0))
            if e and (lab, s) in old:
                rep.append([who, s, f"{old[(lab, s)]:.1f}", f"{e['sum_cycle']:.1f}", f"{e['sum_cycle'] / old[(lab, s)] - 1:+.3f}"])
    with open(os.path.join(OUT, "a2_repro_start0_vs_r2.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "scene", "r2_sum_cycle_s", "a2_sum_cycle_s", "rel_diff"])
        w.writerows(rep)
    if rep:
        for who in WHO:
            x = [float(r[4]) for r in rep if r[0] == who]
            if x:
                print(f"  start-0 repro {who}: median rel. diff of total compute vs R2 {np.median(x):+.3f} (range {min(x):+.3f} .. {max(x):+.3f}, n {len(x)})")


if __name__ == "__main__":
    main()
