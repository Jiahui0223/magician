"""EXP9 Table 4 diagnostic: why is Explicit-only ~ Full RayForge in closed loop? (CPU, reads existing records only)
1) trajectory divergence + per-episode metric differences for the Table 4 pairs, against same-model references
   (K1D2 noise map j vs map 0 = same weights, different noise; K2 vs K4 CDGR; T1 vs T0, both D1);
2) trainer dev-evaluation curves (eval.jsonl, steps 5K..40K) of the three arms.
Outputs: fig/table4/table4_diag_trajectory_divergence.csv, fig/table4/table4_diag_validation_curves.csv."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "scripts"))   # fig/scripts
import cvpr_lib as L  # noqa: E402

OUT = os.path.join(L.FIG, "table4")
W4 = os.path.join(L.REPO, "work_dirs", "cvpr_results", "exp9_ablation_qualitative", "table4")
PAIRS = [("V3-T0-EXPLICIT-ONLY-D1", "V3-T0-D1", "Table 4: Explicit-only vs Full"),
         ("V3-T0-LATENT-ONLY-D1", "V3-T0-D1", "Table 4: Latent-only vs Full"),
         ("V3-T0-LATENT-ONLY-D1", "V3-T0-EXPLICIT-ONLY-D1", "Table 4: Latent-only vs Explicit-only"),
         ("V3-T0-K1D2-N1", "V3-T0-K1D2", "reference, same weights: K1 CDGR noise map 1 vs 0"),
         ("V3-T0-K1D2-N2", "V3-T0-K1D2", "reference, same weights: K1 CDGR noise map 2 vs 0"),
         ("V3-T0-K1D2-N3", "V3-T0-K1D2", "reference, same weights: K1 CDGR noise map 3 vs 0"),
         ("V3-T0-K2D2", "V3-T0-D1", "reference, same weights: K2 vs K4 CDGR"),
         ("V3-D1-H3-NORISK", "V3-T0-D1", "reference, other model: T1 (x-attn) vs T0, both D1"),
         ("MAG-B", "V3-T0-D1", "reference: MAGICIAN beam vs Full")]
RUNS = {"Full RayForge": os.path.join(L.REPO, "work_dirs", "exp6_v3", "task0_vae", "runs", "main", "eval.jsonl"),
        "Explicit-only": os.path.join(W4, "t4_explicit_only", "runs", "main", "eval.jsonl"),
        "Latent-only": os.path.join(W4, "t4_latent_only", "runs", "main", "eval.jsonl")}


def divergence():
    cache, rows = {}, []
    for a, b, label in PAIRS:
        for m in (a, b):
            cache.setdefault(m, L.load(m))
        A, B = cache[a], cache[b]
        ks = sorted(set(A) & set(B))
        fd, d = [], {n: [] for n in ("AUC@20", "AUC@100", "Final")}
        for k in ks:
            ea, eb = A[k]["executed_keys"], B[k]["executed_keys"]
            fd.append(next((t for t in range(len(ea)) if ea[t] != eb[t]), L.MOVES + 1))
            for n in d:
                d[n].append(L.metric(A[k]["coverage_official"], n) - L.metric(B[k]["coverage_official"], n))
        fd = np.array(fd)
        d = {n: np.array(v) for n, v in d.items()}
        rows.append([label, a, b, len(ks), int((fd > L.MOVES).sum()), float(np.median(fd)), float(np.percentile(fd, 25)), float(np.percentile(fd, 75))]
                    + [x for n in d for x in (float(np.mean(np.abs(d[n]))), float(d[n].std(ddof=1)), float(d[n].mean()))])
    L.write_csv(os.path.join(OUT, "table4_diag_trajectory_divergence.csv"),
                ["comparison", "method_a", "method_b", "n_episode_pairs", "n_identical_trajectories", "first_divergence_step_median", "first_divergence_step_q25",
                 "first_divergence_step_q75"] + [f"{n}_{s}" for n in ("AUC@20", "AUC@100", "Final") for s in ("mean_abs_episode_diff", "sd_episode_diff", "mean_diff")], rows)
    return rows


def curves():
    rows = []
    for arm, p in RUNS.items():
        for e in map(json.loads, open(p)):
            if e["step"] < 5000:
                continue
            for part, fm, sp in (("outdoor scenes", "fm_out_sc", "samp_out_sc"), ("indoor val", "fm_in_val", "samp_in_val")):
                rows.append([arm, part, e["step"], e[fm], e[sp]["brier"], e[sp]["fair_es_arclength_vox"], e[sp]["hit_ratio"], os.path.relpath(p, L.REPO)])
    L.write_csv(os.path.join(OUT, "table4_diag_validation_curves.csv"), ["arm", "split", "step", "fm_loss", "brier", "fair_es_arclength_vox", "hit_ratio", "source"], rows)
    return rows


if __name__ == "__main__":
    for r in divergence():
        print(f"{r[0]:52s} identical {r[4]:2d}/{r[3]} first-div median {r[5]:4.1f} | per-ep |dAUC@20| {r[8]:.3f} |dAUC@100| {r[11]:.3f} |dFinal| {r[14]:.3f} | mean dAUC@100 {r[13]:+.4f} dFinal {r[16]:+.4f}")
    print(len(curves()), "validation rows")
