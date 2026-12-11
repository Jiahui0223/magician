"""B3 -- St. Sofia (Macarons++ protocol v1.1) analysis (CPU). Pre-declared (RUN_PLAN v1 §2): supplementary only (All-15, Unseen-7);
main tables stay Unseen-6 / All-14 whatever the St. Sofia result.
Reads: 14 scenes = the Table 1 canonical records (Ours = V3-T0-D1, MAG-B, MACARONS, RANDOM), SCONE (scone_baseline outdoor episodes,
official replay checked), FisherRF-full f1c4 (fisherrf_reproduction closed_loop_f1c4, official replay checked); St. Sofia = the B3
records in work_dirs/cvpr_results/supplementary/episodes/<model>/sofia_church_s<k>.json.
Outputs exp_b3_sofia/results/: b3_sofia_per_start.csv, b3_sofia_scene.csv, b3_groups.csv (All-14 / All-15 / Unseen-6 / Unseen-7 means
per method; paired Ours - MAGICIAN CI), b3_vs_paper15.csv (MAGICIAN paper 15-scene averages vs our All-15). Usage: python analyze_b3.py"""
import csv
import glob
import json
import os
import sys

import numpy as np
import yaml

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
sys.path.insert(0, os.path.join(R, "experiments", "cvpr_results", "fig", "scripts"))
import cvpr_lib as L  # noqa: E402

SUPP = os.path.join(R, "work_dirs", "cvpr_results", "supplementary", "episodes")
OUT = os.path.join(R, "experiments", "cvpr_results", "supplementary", "exp_b3_sofia", "results")
SC = os.path.join(R, "work_dirs", "cvpr_results", "scone_baseline", "outdoor")
FRF = os.path.join(R, "work_dirs", "cvpr_results", "fisherrf_reproduction", "full", "outdoor", "closed_loop_f1c4")
METHODS = {"RANDOM": "Random Walk", "SCONE": "SCONE", "MACARONS": "MACARONS", "FISHERRF": "FisherRF (Full)", "MAG-B": "MAGICIAN",
           "V3-T0-D1": "Seen2Map (Ours)"}
EXTRA = {"V3-T0-D1-REP1": "Ours rep 1", "V3-T0-D1-REP2": "Ours rep 2", "V3-T0-DV2": "Ours + D-v2"}
PAPER_KEY = {"RANDOM": "random_walk", "SCONE": "scone", "MACARONS": "macarons", "FISHERRF": "fisherrf", "MAG-B": "magician"}
UNSEEN6 = ["alhambra", "neuschwanstein", "eiffel", "bridge", "barts", "sestino_museum"]
METS = ["AUC@20", "AUC@100", "Final"]


def curves14(m):
    if m in ("V3-T0-D1", "MAG-B", "MACARONS", "RANDOM"):
        return {k: r["coverage_official"] for k, r in L.load(m).items()}
    out = {}
    for s in L.SCENE_ORDER:
        for k in range(5):
            if m == "SCONE":
                ep = json.load(open(os.path.join(SC, "closed_loop", "episodes", f"ep_scone_{s}_s{k}_r0.json")))
                mt = json.load(open(os.path.join(SC, "metrics", "scone", f"scone_{s}_s{k}_r0.json")))
            else:
                ep = json.load(open(os.path.join(FRF, f"{s}_s{k}", "episodes", f"ep_FisherRF_{s}_s{k}_r0.json")))
                mt = json.load(open(os.path.join(FRF, f"{s}_s{k}", "metrics", "FisherRF", f"FisherRF_{s}_s{k}_r0.json")))
            assert mt["official_equal_stored"] is True and mt["cov_official"] == ep["coverage"]
            out[(s, k)] = ep["coverage"]
    return out


def sofia(m):
    ps = [os.path.join(SUPP, m, f"sofia_church_s{k}.json") for k in range(5)]
    return {("sofia_church", k): json.load(open(p))["coverage_official"] for k, p in enumerate(ps) if os.path.exists(p)}


def scene_means(cv, scenes):
    return {s: {met: float(np.mean([L.metric(cv[(s, k)], met) for k in range(5)])) for met in METS}
            for s in scenes if all((s, k) in cv for k in range(5))}


def main():
    os.makedirs(OUT, exist_ok=True)
    cv = {m: {**curves14(m), **sofia(m)} for m in METHODS}
    cv.update({m: sofia(m) for m in EXTRA})
    n_sofia = {m: sum(1 for x in cv[m] if x[0] == "sofia_church") for m in cv}
    print("St. Sofia episodes per model:", n_sofia)
    with open(os.path.join(OUT, "b3_sofia_per_start.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "start"] + METS)
        for m in list(METHODS) + list(EXTRA):
            for k in range(5):
                if ("sofia_church", k) in cv[m]:
                    w.writerow([m, k] + [f"{L.metric(cv[m][('sofia_church', k)], met):.4f}" for met in METS])
    scenes15 = list(L.SCENE_ORDER) + ["sofia_church"]
    T = {m: scene_means(cv[m], scenes15) for m in cv}
    print("\n== St. Sofia (mean of 5 starts)")
    for m in list(METHODS) + list(EXTRA):
        if "sofia_church" in T[m]:
            print(f"  {(METHODS | EXTRA)[m]:18s} " + "  ".join(f"{met} {T[m]['sofia_church'][met]:.3f}" for met in METS))
    with open(os.path.join(OUT, "b3_sofia_scene.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model"] + METS)
        for m in list(METHODS) + list(EXTRA):
            if "sofia_church" in T[m]:
                w.writerow([m] + [f"{T[m]['sofia_church'][met]:.4f}" for met in METS])
    groups = {"All-14": list(L.SCENE_ORDER), "All-15": scenes15, "Unseen-6": UNSEEN6, "Unseen-7": UNSEEN6 + ["sofia_church"]}
    rows = []
    for g, ss in groups.items():
        for m in METHODS:
            if all(s in T[m] for s in ss):
                rows.append([g, m] + [f"{np.mean([T[m][s][met] for s in ss]):.4f}" for met in METS] + ["", "", ""])
        if all(s in T["V3-T0-D1"] and s in T["MAG-B"] for s in ss):
            ci = [L.paired(T["V3-T0-D1"], T["MAG-B"], ss, met) for met in METS]
            rows.append([g, "Ours - MAGICIAN (scene-paired)"] + [f"{c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}]" for c in ci] + [f"{c[4]}/{c[5]}" for c in ci])
    with open(os.path.join(OUT, "b3_groups.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "model"] + METS + [f"wins/losses {met}" for met in METS])
        w.writerows(rows)
    print("\n== groups")
    for r in rows:
        print("  " + " | ".join(str(x) for x in r if x != ""))
    reg = yaml.safe_load(open(os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "closed_loop", "SCENE_REGISTRY.yaml")))
    paper = reg.get("global_protocol", reg).get("paper_average_15") if isinstance(reg, dict) else None
    if paper is None:
        paper = next(v["paper_average_15"] for v in reg.values() if isinstance(v, dict) and "paper_average_15" in v)
    pr = []
    for m, key in PAPER_KEY.items():
        if all(s in T[m] for s in scenes15):
            pr.append([m, paper["auc"][key], f"{np.mean([T[m][s]['AUC@100'] for s in scenes15]):.4f}", paper["final"][key],
                       f"{np.mean([T[m][s]['Final'] for s in scenes15]):.4f}"])
    with open(os.path.join(OUT, "b3_vs_paper15.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "paper_auc_15", "ours_reeval_AUC@100_All-15", "paper_final_15", "ours_reeval_Final_All-15"])
        w.writerows(pr)
    print("\n== MAGICIAN paper 15-scene averages vs our re-evaluation (All-15)")
    for r in pr:
        print("  ", r)


if __name__ == "__main__":
    main()
