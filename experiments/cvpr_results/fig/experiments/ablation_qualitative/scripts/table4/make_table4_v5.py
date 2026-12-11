"""EXP9 Table 4 V5 (2026-11-16) -- Table 4 v4 with the prediction columns re-measured on ALL six unseen scenes.

Prediction: the T4-U6 fixed states (configs/table4_u6_fixed_set.json, frozen before computing: V3-DV2-KSV Table 1 closed-loop episodes
of the 6 Unseen-6 scenes x 5 official starts, t = 0, 5, ..., 95; 3 arms LR1, group u6_lr1). Inside-mesh exclusion as frozen (start
listed in manifest/start_pose_backface_summary.json, or back-face share >= 0.05 on any service record 0..t + 1); main = valid states,
sensitivity = all states. Per state pooled over candidate cameras and K = 4 samples; mean over the states where the metric is defined
for all three arms; CI = paired bootstrap over scenes (6 clusters; primary) and over trajectories (secondary).
Exploration: unchanged from v4 (Unseen-6 closed loop, 30 episodes per row).
Outputs fig/table4/table4_v5{.tex,.csv,.png,.pdf,_effects.csv,_metric_panel.csv,_states.csv,_checks.csv}. CPU only (seen2scene env)."""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "u6"))
import make_table4_v4 as V4  # noqa: E402
import u6_common as U  # noqa: E402

V2, CA, L = V4.V2, V4.CA, V4.L
plt = V4.plt
OUT = V4.OUT
ARMS = ("T4L", "T4E", "T0")
KEY = {"T4L": "L1", "T4E": "E1", "T0": "F1"}
THR = 0.05
PANEL = ["f1", "rel_tp", "precision", "recall", "accuracy", "brier", "mae_tp", "mae_unk", "new_precision", "new_recall", "new_f1", "disagree",
         "iv_cov", "best_err", "mean_err", "within_best", "within_mean", "rho_spread_err", "es", "top1", "regret", "gain_ratio", "rho"]


def metrics(s):
    p = CA.pred_metrics(s.camlist, s.u)
    S = CA.sumc(s.camlist)
    ntp, nfp, nfn = S.get("new_tp", 0), S.get("new_fp", 0), S.get("new_fn", 0)
    best = s.dec["off_gain"] + s.dec["off_regret"]
    o = {k: p.get(k) for k in PANEL if k in p}
    o.update({"new_f1": (2 * ntp / (2 * ntp + nfp + nfn)) if (2 * ntp + nfp + nfn) else None, "es": V2.state_metrics(s)["es"], "top1": s.dec["off_top1"],
              "regret": s.dec["off_regret"], "gain_ratio": (s.dec["off_gain"] / best) if best > 1e-9 else None, "rho": s.dec.get("rho")})
    return o


def fin(x):
    return x is not None and np.isfinite(x)


def main():
    CA.W, CA.FW = V2.FW, os.path.join(U.W6, "states")
    S = CA.load([U.GROUP])
    by = {}
    for (ck, tag, t), s in S.items():
        by.setdefault((tag, t), {})[ck] = s
    eps = U.episodes()
    want = {(f"conf_{e['scene']}_s{e['start']}", t) for e in eps for t in e["states"]}
    have = {k for k, v in by.items() if all(a in v for a in ARMS)}
    missing = sorted(want - have)
    # ---------------- inside-mesh exclusion (frozen rule)
    inside = set(json.load(open(os.path.join(L.REPO, "experiments", "cvpr_results", "fig", "experiments", "protocol", "manifest", "start_pose_backface_summary.json")))["start_pose_inside_mesh"])
    bf = {}
    for e in eps:
        r = json.load(open(os.path.join(U.W6, "backface", f"{e['scene']}_s{e['start']}.json")))
        bf[(e["scene"], e["start"])] = [x["back_share"] for x in r["records"]]
    st_rows, valid = [], set()
    for (tag, t) in sorted(have & want):
        s0 = by[(tag, t)]["T0"]
        sc, k = s0.scene, int(tag.rsplit("_s", 1)[1])
        mx = max(bf[(sc, k)][: t + 2])
        ok = f"{sc}:{k}" not in inside and mx < THR
        if ok:
            valid.add((tag, t))
        st_rows.append([sc, k, t, f"{sc}:{k}" in inside, round(mx, 4), ok])
    M = {k: {a: metrics(by[k][a]) for a in ARMS} for k in have & want}
    scene_of = {k: by[k]["T0"].scene for k in M}

    def agg(keys, m):
        ks = [k for k in keys if all(fin(M[k][a][m]) for a in ARMS)]
        return ks, {a: float(np.mean([M[k][a][m] for k in ks])) if ks else float("nan") for a in ARMS}

    panel, eff = [], []
    for subset, keys in (("valid", sorted(valid)), ("all", sorted(M))):
        for m in PANEL:
            ks, mean = agg(keys, m)
            row = [subset, m, len(ks), len({scene_of[k] for k in ks}), len({k[0] for k in ks})] + [mean[a] for a in ARMS]
            for a, b, lab in (("T4L", "T0", "Latent only - Both"), ("T4E", "T0", "Geometry only - Both"), ("T4L", "T4E", "Latent only - Geometry only")):
                d = [M[k][a][m] - M[k][b][m] for k in ks]
                for unit, cl in (("scene", [scene_of[k] for k in ks]), ("trajectory", [k[0] for k in ks])):
                    bt = CA.boot(d, cl) if d else None
                    lo, hi = (bt.get("ci") or [np.nan, np.nan]) if bt else [np.nan, np.nan]
                    eff.append(["fixed", subset, lab, m, unit, bt["d"] if bt else np.nan, lo, hi, "yes" if (lo > 0 or hi < 0) else "no", len(ks),
                                f"{bt['wins']}/{bt['losses']} of {bt['clusters']} {unit}s" if bt else ""])
            panel.append(row)
    # ---------------- exploration (unchanged, v4) + its effects
    v4 = {r["row"]: r for r in csv.DictReader(open(os.path.join(OUT, "table4_v4.csv")))}
    T = {r: L.scene_table(L.load(mid), V4.CL) for r, mid in (("L1", "V3-T0-LATENT-ONLY-D1-LR1"), ("E1", "V3-T0-EXPLICIT-ONLY-D1"), ("F1", "V3-T0-D1-LR1"))}
    for a, b, lab in (("L1", "F1", "Latent only - Both"), ("E1", "F1", "Geometry only - Both"), ("L1", "E1", "Latent only - Geometry only")):
        for m in V4.CL:
            d, lo, hi, n, w, l_ = L.paired(T[a], T[b], V4.UNSEEN6, m)
            eff.append(["closed_loop", "Unseen-6", lab, m, "scene", d, lo, hi, "yes" if (lo > 0 or hi < 0) else "no", n, f"{w}/{l_} scenes"])
    vals = {}
    for a in ARMS:
        r = KEY[a]
        vals[r] = {m: agg(sorted(valid), m)[1][a] for m in ("f1", "rel_tp")}
        vals[r].update({m: L.group_mean(T[r], V4.UNSEEN6, m)[0] for m in V4.CL})
    n_valid = len(agg(sorted(valid), "f1")[0])
    # ---------------- checks
    reg = open(os.path.join(U.W6, "logs", "regression.txt")).read() if os.path.exists(os.path.join(U.W6, "logs", "regression.txt")) else ""
    checks = [["states complete", f"{len(have & want)}/{len(want)} states have rows of all three arms", "PASS" if not missing else f"FAIL missing {missing[:5]}"],
              ["wrapper regression", "conf_eiffel_s0 t <= 10: new F rows == experiment F rows, u6 Table 4 rows == lr1 rows (u6_regression.py)",
               "PASS" if "REGRESSION PASS" in reg else "FAIL"],
              ["exploration = v4", "AUC@20 / AUC@100 / Final of the three rows equal table4_v4.csv",
               "PASS" if all(abs(vals[r][m] - float(v4[r][m])) < 1e-12 for r in ("L1", "E1", "F1") for m in ("AUC@20", "AUC@100", "Final")) else "FAIL"],
              ["scenes", "valid prediction states cover all six Unseen-6 scenes", "PASS" if {scene_of[k] for k in valid} == set(V4.UNSEEN6) else "FAIL"]]
    # ---------------- outputs
    L.write_csv(os.path.join(OUT, "table4_v5_states.csv"), ["scene", "start", "t", "start_inside_mesh", "max_back_share_records_0_to_t+1", "valid"], st_rows)
    L.write_csv(os.path.join(OUT, "table4_v5_metric_panel.csv"), ["subset", "metric", "n_states", "n_scenes", "n_trajectories", "latent_only", "geometry_only", "both"], panel)
    L.write_csv(os.path.join(OUT, "table4_v5_effects.csv"), ["kind", "subset", "contrast", "metric", "cluster", "mean_diff", "ci95_lo", "ci95_hi", "ci_excludes_0", "n", "wins_losses"], eff)
    L.write_csv(os.path.join(OUT, "table4_v5_checks.csv"), ["item", "description", "result"], checks)
    L.write_csv(os.path.join(OUT, "table4_v5.csv"), ["row", "latent_context", "ray_geometry", "f1", "rel_tp", "AUC@20", "AUC@100", "Final", "n_prediction_states"],
                [[r, r in ("L1", "F1"), r in ("E1", "F1"), vals[r]["f1"], vals[r]["rel_tp"], vals[r]["AUC@20"], vals[r]["AUC@100"], vals[r]["Final"], n_valid] for r in ("L1", "E1", "F1")])
    rows = [V4.ROWS[0], V4.ROWS[1], V4.ROWS[2]]
    V4.CAP["aligned"] = ("\\textbf{Ablation of ray conditioning in Seen2Map on unseen scenes.} "
                         "\\emph{Ray geometry}: per-ray statistics projected from the partial map (e.g., the depth of the observed surface and the extent "
                         "of the unknown part of the ray); \\emph{Latent context}: features of the learned scene latent sampled along each ray. "
                         f"\\emph{{Prediction}}: surface-hit F1 and relative depth error of the $K{{=}}4$ generated first hits on unknown rays, on {n_valid} fixed "
                         "planner states from closed-loop episodes on the six unseen Macarons++ scenes of Table~\\ref{tab:main} (every 5 steps; identical "
                         "states, candidate views and noise for every row). \\emph{Exploration}: closed-loop AUC@20, AUC@100 and final coverage (Cov@100) on "
                         "the same six scenes (30 episodes per row). All variants share the training recipe and the planner (CDGR, $K{=}4$), and both "
                         "feature types are recomputed at every step. Bold: best.")
    vs = [vals[r] for r in ("L1", "E1", "F1")]
    open(os.path.join(OUT, "table4_v5.tex"), "w").write(V4.tex(vs, rows, "aligned").replace("Table 4 V4 (aligned protocol)", "Table 4 V5 (aligned protocol, prediction on Unseen-6)")
                                                        .replace("make_table4_v4.py", "make_table4_v5.py"))
    V4.draw(vs, rows, os.path.join(OUT, "table4_v5"), "Prediction (Unseen-6)")
    for r in ("L1", "E1", "F1"):
        print(r, f"F1 {100 * vals[r]['f1']:.1f} err {100 * vals[r]['rel_tp']:.1f} | AUC@20 {vals[r]['AUC@20']:.3f} AUC@100 {vals[r]['AUC@100']:.3f} Final {vals[r]['Final']:.3f}")
    print("valid states", n_valid, "of", len(M), "| checks", [c[2] for c in checks])


if __name__ == "__main__":
    main()
