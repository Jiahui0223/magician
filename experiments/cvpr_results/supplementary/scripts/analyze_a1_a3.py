"""Supplementary A1 (planner-noise seed replicates) and A3 (T0 + D-v2) -- analysis of the canonical records (CPU).
Pre-declared readouts (RUN_PLAN v1 §2):
  A1  per rep (0 = Table 1 run, 1, 2): Unseen-6 and All-14 AUC@20 / AUC@100 / Final; mean and SD over the three reps;
      Ours(rep r) - MAGICIAN, scene-paired bootstrap 95 % CI (10,000, seed 0) per rep. Table 1 keeps rep 0 whatever the result.
  A3  T0 + D-v2 vs T0 + D1 (rep 0), scene-paired, on Colosseum, Unseen-6, All-14; plus per-start Colosseum values.
      The main row stays D1 whatever the result.
Only scenes with all 5 starts in every compared model enter a group (n is printed). St. Sofia (B3) is reported separately.
Outputs: supplementary/exp_a1_seed/results/*.csv, supplementary/exp_a3_t0_dv2/results/*.csv, and a printed summary.
Usage: python analyze_a1_a3.py"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SUPP = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(SUPP, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "experiments", "cvpr_results", "fig", "scripts"))
import cvpr_lib as L  # noqa: E402

EPI = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "episodes")
UNSEEN6 = ["alhambra", "neuschwanstein", "eiffel", "bridge", "barts", "sestino_museum"]
GROUPS = {"Unseen-6": UNSEEN6, "All-14": list(L.SCENE_ORDER), "Colosseum": ["colosseum"]}
METS = ["AUC@20", "AUC@100", "Final"]


def load_supp(m):
    out = {}
    d = os.path.join(EPI, m)
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        r = json.load(open(os.path.join(d, f)))
        if r["scene"] in L.SCENE_ORDER:
            out[(r["scene"], int(r["start"]))] = r
    return out


def tab(E):
    return L.scene_table(E, METS)


def fmt_ci(m, lo, hi):
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def main():
    T = {"REP0": tab(L.load("V3-T0-D1")), "MAG": tab(L.load("MAG-B")), "REP1": tab(load_supp("V3-T0-D1-REP1")),
         "REP2": tab(load_supp("V3-T0-D1-REP2")), "DV2": tab(load_supp("V3-T0-DV2"))}
    print("complete scenes:", {k: len(v) for k, v in T.items()})

    # ---------------- A3
    rows = []
    for g, ss in GROUPS.items():
        for met in METS:
            m, lo, hi, n, w, l_ = L.paired(T["DV2"], T["REP0"], ss, met)
            if n == 0:
                continue
            a = np.mean([T["REP0"][s][met] for s in ss if s in T["DV2"]])
            b = np.mean([T["DV2"][s][met] for s in ss if s in T["DV2"]])
            rows.append([g, met, n, f"{a:.4f}", f"{b:.4f}", f"{m:.4f}", f"{lo:.4f}", f"{hi:.4f}", w, l_])
    out3 = os.path.join(SUPP, "exp_a3_t0_dv2", "results")
    L.write_csv(os.path.join(out3, "a3_groups.csv"), ["group", "metric", "n_scenes", "T0_D1", "T0_DV2", "diff_DV2_minus_D1", "ci_lo", "ci_hi",
                                                      "scenes_DV2_better", "scenes_DV2_worse"], rows)
    per = []
    E1, E2 = L.load("V3-T0-D1"), load_supp("V3-T0-DV2")
    for s in L.SCENE_ORDER:
        for k in range(5):
            if (s, k) in E2:
                per.append([s, k] + [f"{L.metric(E[(s, k)]['coverage_official'], met):.4f}" for E in (E1, E2) for met in METS])
    L.write_csv(os.path.join(out3, "a3_per_episode.csv"), ["scene", "start"] + [f"{p}_{met}" for p in ("D1", "DV2") for met in METS], per)
    print("\n== A3: T0 + D-v2 minus T0 + D1 (scene-paired, 95 % CI)")
    for r in rows:
        print(f"  {r[0]:10s} {r[1]:8s} n={r[2]:2d}  D1 {r[3]}  D-v2 {r[4]}  diff {fmt_ci(float(r[5]), float(r[6]), float(r[7]))}  better/worse {r[8]}/{r[9]}")
    col = [p for p in per if p[0] == "colosseum"]
    if col:
        print("  colosseum per start (D1 -> D-v2) Final:", [(p[1], p[4], p[7]) for p in col])

    # ---------------- A1
    rows, rows_d = [], []
    reps = [r for r in ("REP0", "REP1", "REP2")]
    for g, ss in GROUPS.items():
        if g == "Colosseum":
            continue
        for met in METS:
            common = [s for s in ss if all(s in T[r] for r in reps)]
            if not common:
                continue
            vals = [float(np.mean([T[r][s][met] for s in common])) for r in reps]
            rows.append([g, met, len(common)] + [f"{v:.4f}" for v in vals] + [f"{np.mean(vals):.4f}", f"{np.std(vals, ddof=1):.4f}"])
            for r in reps:
                m, lo, hi, n, w, l_ = L.paired(T[r], T["MAG"], common, met)
                rows_d.append([g, met, r, n, f"{m:.4f}", f"{lo:.4f}", f"{hi:.4f}", w, l_])
    out1 = os.path.join(SUPP, "exp_a1_seed", "results")
    L.write_csv(os.path.join(out1, "a1_groups.csv"), ["group", "metric", "n_scenes", "rep0", "rep1", "rep2", "mean", "sd"], rows)
    L.write_csv(os.path.join(out1, "a1_vs_magician.csv"), ["group", "metric", "rep", "n_scenes", "ours_minus_mag", "ci_lo", "ci_hi", "wins", "losses"], rows_d)
    sc = []
    for s in L.SCENE_ORDER:
        if all(s in T[r] for r in reps):
            sc.append([s] + [f"{T[r][s][met]:.4f}" for met in METS for r in reps]
                      + [f"{np.std([T[r][s][met] for r in reps], ddof=1):.4f}" for met in METS])
    L.write_csv(os.path.join(out1, "a1_per_scene.csv"), ["scene"] + [f"{met}_{r}" for met in METS for r in reps] + [f"{met}_sd" for met in METS], sc)
    print("\n== A1: seed replicates (rep0 = Table 1)")
    for r in rows:
        print(f"  {r[0]:9s} {r[1]:8s} n={r[2]:2d}  rep0 {r[3]}  rep1 {r[4]}  rep2 {r[5]}  mean {r[6]} sd {r[7]}")
    for r in rows_d:
        print(f"  {r[0]:9s} {r[1]:8s} {r[2]} - MAG  {fmt_ci(float(r[4]), float(r[5]), float(r[6]))}  wins/losses {r[7]}/{r[8]}")


if __name__ == "__main__":
    main()
