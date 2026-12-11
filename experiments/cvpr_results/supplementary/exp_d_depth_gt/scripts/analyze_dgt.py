"""Planning-depth (PD-v1) and GT-depth (DGT-v1) ablation analysis (seen2scene env, CPU). Pre-declared in ../README.md:
metrics AUC@20 / AUC@100 / Final (official coverage) on Unseen-6 x 5 official starts; scene-equal means (mean over the 5 starts of a
scene, then over the 6 scenes); 95 % scene-bootstrap CI (10,000 resamples, seed 0); paired differences to depth 2 (= Seen2Map, Table 1
V3-T0-D1) on the same scenes / starts with the same bootstrap; scene and episode wins.
Configurations: depth 1 = Table 1/4 record V3-T0-K4D1 (KD-v1 one-step, K = 4), depth 2 = V3-T0-D1, depth 3 / 4 / 5 = V3-T0-DEPTH{3,4,5}-B3
(supplementary records), GT two-step = V3-T0-D1-GT, GT one-step = V3-T0-DEPTH1-GT (skipped while incomplete).
Decision latency: median planner decision_s over steps 10-99 of the closed-loop planner logs of the same episodes (shared GPUs: 2-4
planners per GPU for the supplementary runs; Table 1 runs had their own load) -- relative only; per-step search share = policy_s / decision_s.
Outputs ../results/: summary.csv, paired_vs_depth2.csv, per_episode.csv, latency.csv. Usage: python analyze_dgt.py"""
import csv
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
T1 = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "episodes")
SUP = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "episodes")
OUT = os.path.join(os.path.dirname(HERE), "results")
UNSEEN6 = ["alhambra", "neuschwanstein", "eiffel", "bridge", "barts", "sestino_museum"]
CONFIGS = [("depth 1 (one-step)", T1, "V3-T0-K4D1"), ("depth 2 (Seen2Map)", T1, "V3-T0-D1"), ("depth 3", SUP, "V3-T0-DEPTH3-B3"),
           ("depth 4", SUP, "V3-T0-DEPTH4-B3"), ("depth 5", SUP, "V3-T0-DEPTH5-B3"),
           ("GT depth, one-step", SUP, "V3-T0-DEPTH1-GT"), ("GT depth, two-step", SUP, "V3-T0-D1-GT")]
MET = (("AUC@20", "AUC", 20), ("AUC@100", "AUC", 100), ("Final", "Cov", 100))


def metric(c, kind, T):
    c = np.asarray(c, float)
    return float(np.trapz(c[:T + 1]) / T) if kind == "AUC" else float(c[T])


def load(root, mid):
    out = {}
    for s in UNSEEN6:
        for k in range(5):
            p = os.path.join(root, mid, f"{s}_s{k}.json")
            if not os.path.exists(p):
                return None
            out[(s, k)] = json.load(open(p))
    return out


def scene_means(vals):
    return np.array([np.mean([vals[(s, k)] for k in range(5)]) for s in UNSEEN6])


def boot(scene_vals, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(scene_vals), size=(n, len(scene_vals)))
    b = scene_vals[idx].mean(1)
    return float(scene_vals.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def latency(recs):
    dec, pol = [], []
    for r in recs.values():
        ep = os.path.join(REPO, r["episode_file"])
        tag = os.path.basename(ep)[3:-5]
        f = os.path.join(os.path.dirname(os.path.dirname(ep)), "planner_logs", f"pl_{tag}.steps.jsonl")
        for line in open(f):
            if not line.strip():
                continue
            x = json.loads(line)
            if 10 <= int(x["t"]) <= 99:
                dec.append(float(x["decision_s"]))
                pol.append(float((x.get("timing") or {}).get("policy_s", 0.0)))
    return float(np.median(dec)), float(np.percentile(dec, 25)), float(np.percentile(dec, 75)), float(np.median(pol)), len(dec)


def main():
    os.makedirs(OUT, exist_ok=True)
    data, rows, lat = {}, [], []
    for lab, root, mid in CONFIGS:
        recs = load(root, mid)
        if recs is None:
            print("skip (incomplete)", lab)
            continue
        data[lab] = {name: {key: metric(r["coverage_official"], kind, T) for key, r in recs.items()} for name, kind, T in MET}
        lat.append([lab, mid, *[round(x, 3) for x in latency(recs)[:4]], latency(recs)[4]])
        for key, r in recs.items():
            rows.append([lab, mid, key[0], key[1]] + [round(data[lab][n][key], 5) for n, _, _ in MET])
    ref = "depth 2 (Seen2Map)"
    summ, pair = [], []
    for lab in data:
        line = [lab]
        for n, _, _ in MET:
            line += [round(x, 4) for x in boot(scene_means(data[lab][n]))]
        summ.append(line)
        if lab != ref:
            for n, _, _ in MET:
                d = scene_means(data[lab][n]) - scene_means(data[ref][n])
                m, lo, hi = boot(d)
                ep = np.array([data[lab][n][key] - data[ref][n][key] for key in data[ref][n]])
                pair.append([lab, n, round(m, 4), round(lo, 4), round(hi, 4), "yes" if (lo > 0 or hi < 0) else "no",
                             int((d > 0).sum()), int((d < 0).sum()), int((ep > 0).sum()), int((ep < 0).sum())])
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config"] + [f"{n}{s}" for n, _, _ in MET for s in ("", "_ci95_lo", "_ci95_hi")])
        w.writerows(summ)
    with open(os.path.join(OUT, "paired_vs_depth2.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "metric", "mean_diff", "ci95_lo", "ci95_hi", "ci_excludes_0", "scene_wins", "scene_losses", "episode_wins", "episode_losses"])
        w.writerows(pair)
    with open(os.path.join(OUT, "per_episode.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "method_id", "scene", "start"] + [n for n, _, _ in MET])
        w.writerows(rows)
    with open(os.path.join(OUT, "latency.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "method_id", "decision_median_s", "decision_p25_s", "decision_p75_s", "policy_search_median_s", "n_decisions"])
        w.writerows(lat)
    for l in summ:
        print(f"{l[0]:22s} AUC@20 {l[1]:.3f} [{l[2]:.3f},{l[3]:.3f}]  AUC@100 {l[4]:.3f} [{l[5]:.3f},{l[6]:.3f}]  Final {l[7]:.3f} [{l[8]:.3f},{l[9]:.3f}]")
    for p in pair:
        print(f"  {p[0]:22s} {p[1]:8s} {p[2]:+.4f} [{p[3]:+.4f},{p[4]:+.4f}] sig={p[5]} scenes {p[6]}/{p[7]} episodes {p[8]}/{p[9]}")
    for l in lat:
        print("latency", l)


if __name__ == "__main__":
    main()
