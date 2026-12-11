"""Website: export the data behind the paper's coverage plots (CPU, read-only; no evaluation is re-run).

Sources (identified by caption, see website_assets/quantitative/REPORT.md):
  Table 1 (main)          -> fig/table1/table1_v4.csv (unseen units; = paper PDF)
  Figure 4 (main)         -> fig/scripts/make_fig3_v3.py --group unseen6 (fig/fig3/fig3_v3*, 4 methods)
  Figure S1 (supp)        -> supplementary/fig/fig2/make_fig2_v3.py (per-scene curves, 6 methods; loaders supplementary/scripts/supp_data.py)
  Figure S3 (supp)        -> supplementary/fig/fig4/make_fig4_v4.py (fig4_v4.csv)
The curves are loaded with the same loaders as those figures (supp_data.outdoor / indoor = validated records, official coverage outdoor,
C_obs indoor); aggregation and bands use the procedure of make_fig3_v3.compute, applied unchanged to all six methods and to MP3D.
Output: experiments/cvpr_results/supplementary/website_assets/quantitative/{coverage_curves.json, latency_tradeoff.json};
        check details: work_dirs/cvpr_results/supplementary/website_assets/quantitative/checks.json"""
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
CR = os.path.join(REPO, "experiments", "cvpr_results")
OUT = os.path.join(CR, "supplementary", "website_assets", "quantitative")
CHK = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "website_assets", "quantitative")   # checks (not deployed)
sys.path[:0] = [os.path.join(CR, "supplementary", "scripts"), os.path.join(CR, "fig", "scripts"), os.path.join(CR, "supplementary", "fig", "fig4")]
import supp_data as D  # noqa: E402
import cvpr_lib as L  # noqa: E402

N_BOOT, SEED = 10000, 0
OUT_METHODS = [("seen2map", "V3-T0-D1", "Seen2Map (Ours)"), ("magician", "MAG-B", "MAGICIAN"), ("macarons", "MACARONS", "MACARONS"),
               ("scone", "SCONE", "SCONE"), ("fisherrf_full", "FISHERRF", "FisherRF (Full)"), ("random_walk", "RANDOM", "Random Walk")]
IN_METHODS = [m for m in OUT_METHODS if m[0] != "macarons"]
OUT_LABEL = {"alhambra": "Alhambra", "neuschwanstein": "Neuschwanstein", "eiffel": "Eiffel Tower", "bridge": "Manhattan Bridge",
             "barts": "Barts", "sestino_museum": "Sestino Museum"}
TABLE1 = {   # paper Table 1 (PDF), AUC@20 AUC@50 AUC@final Cov@20 Cov@50 Final
    "macarons_pp": {"seen2map": (.432, .652, .783, .676, .872, .930), "magician": (.300, .516, .686, .518, .758, .901),
                    "macarons": (.331, .495, .604, .489, .669, .752), "scone": (.318, .458, .546, .479, .597, .647),
                    "fisherrf_full": (.158, .274, .402, .246, .446, .591), "random_walk": (.157, .279, .391, .252, .430, .562)},
    "mp3d": {"seen2map": (.137, .227, .396, .213, .342, .568), "magician": (.117, .194, .289, .184, .287, .363),
             "scone": (.131, .201, .302, .197, .281, .410), "fisherrf_full": (.074, .132, .237, .120, .211, .353),
             "random_walk": (.079, .119, .204, .118, .177, .294)}}


def r4(x):
    if x is None:
        return None
    x = float(x)
    assert math.isfinite(x), x
    return round(x, 4)


def auc_curve(c):
    """AUC@T for T = 0..len-1: trapz(C[0..T]) / T, AUC@0 := C[0] (= make_fig3_v3.auc_curve, cvpr_lib.auc)."""
    return np.array([c[0]] + [L.auc(c, T) for T in range(1, len(c))])


def dataset(curves, units, n_starts, methods):
    """Per-unit start means, equal-weight aggregate, scene-bootstrap bands (= make_fig3_v3.compute: same draws for every method)."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(units), (N_BOOT, len(units)))
    res = {}
    for key, mid, _ in methods:
        per = {}
        for u in units:
            ks = sorted(k for k in curves[mid] if k[0] == u)
            assert len(ks) == n_starts, (mid, u, ks)
            per[u] = np.mean([curves[mid][k] for k in ks], 0)
        P = np.stack([per[u] for u in units])
        mc = P.mean(0)
        B = P[idx].mean(1)
        T = P.shape[1] - 1
        BA = np.concatenate([B[:, :1], np.cumsum((B[:, 1:] + B[:, :-1]) / 2, 1) / np.arange(1, T + 1)], 1)
        res[key] = {"per": per, "cov": mc, "auc": auc_curve(mc), "cov_lo": np.percentile(B, 2.5, 0), "cov_hi": np.percentile(B, 97.5, 0),
                    "auc_lo": np.percentile(BA, 2.5, 0), "auc_hi": np.percentile(BA, 97.5, 0)}
    return res


def method_json(r, label, ids):
    return {"label": label, "coverage": [r4(x) for x in r["cov"]], "coverage_ci": [[r4(a), r4(b)] for a, b in zip(r["cov_lo"], r["cov_hi"])],
            "auc_at_t": [r4(x) for x in r["auc"]], "auc_at_t_ci": [[r4(a), r4(b)] for a, b in zip(r["auc_lo"], r["auc_hi"])],
            "per_scene": {ids[u]: [r4(x) for x in c] for u, c in r["per"].items()}}


def main():
    os.makedirs(OUT, exist_ok=True)
    checks = {}
    # ------------------------------------------------------------------ curves
    co = D.outdoor()
    ci, split = D.indoor()
    HO = sorted(u for u, s in split.items() if s == "HO")
    assert len(HO) == 12, HO
    out = dataset(co, D.UNSEEN6, 5, OUT_METHODS)
    ind = dataset(ci, HO, 2, IN_METHODS)
    out_ids = {s: s for s in D.UNSEEN6}
    in_ids = {lv: D.mp3d_short(lv).replace(" ", "_") for lv in HO}
    doc = {
        "metric": "surface coverage, official benchmark protocol (same as Table 1): Macarons++ = official MAGICIAN coverage; "
                  "MP3D = observed-surface coverage C_obs of the MP3D-150 benchmark",
        "aggregation": "mean over starting viewpoints per scene/floor, then equal weight per scene/floor",
        "auc_definition": "AUC@T = trapezoidal integral of the aggregate coverage from step 0 to T divided by T (unit step); AUC@0 := coverage at step 0",
        "ci_method": f"95% percentile bootstrap over scenes/floors (Figure 4 procedure, make_fig3_v3.py): {N_BOOT} resamples with replacement of the "
                     f"per-scene start-mean curves (numpy default_rng(seed={SEED}); the same resample indices for every method of a dataset), "
                     "equal-weight mean of each resample; per step the 2.5th and 97.5th percentiles (coverage_ci); auc_at_t_ci integrates each "
                     "resampled mean curve with the same AUC@T definition. Macarons++: 6 scenes; MP3D: 12 floors.",
        "rounding": "4 decimals",
        "datasets": {
            "macarons_pp": {"label": "Macarons++", "split": "six scenes unseen during training (no method was trained on them)", "steps": 100,
                            "n_starts_per_scene": 5, "scenes": [{"id": s, "label": OUT_LABEL[s]} for s in D.UNSEEN6],
                            "figure_4_methods": ["seen2map", "magician", "macarons", "random_walk"],
                            "methods": {k: method_json(out[k], lab, out_ids) for k, _, lab in OUT_METHODS}},
            "mp3d": {"label": "MP3D", "split": "12 floors of the 5 held-out houses (HO-12)", "steps": 150, "n_starts_per_scene": 2,
                     "scenes": [{"id": in_ids[lv], "label": D.mp3d_label(lv), "mp3d_level": lv} for lv in HO],
                     "methods": {k: method_json(ind[k], lab, in_ids) for k, _, lab in IN_METHODS}}}}
    # ------------------------------------------------------------------ check 1: Table 1 (3 decimals), sampled from the exported (rounded) arrays
    t1, mism = [], []
    for dk, T, res in (("macarons_pp", 100, out), ("mp3d", 150, ind)):
        for key, ref in TABLE1[dk].items():
            m = doc["datasets"][dk]["methods"][key]
            got = (m["auc_at_t"][20], m["auc_at_t"][50], m["auc_at_t"][T], m["coverage"][20], m["coverage"][50], m["coverage"][T])
            full = (res[key]["auc"][20], res[key]["auc"][50], res[key]["auc"][T], res[key]["cov"][20], res[key]["cov"][50], res[key]["cov"][T])
            for name, g, f, r in zip(("AUC@20", "AUC@50", f"AUC@{T}", "Cov@20", "Cov@50", f"Final@{T}"), got, full, ref):
                ok = f"{f:.3f}" == f"{r:.3f}"
                t1.append({"dataset": dk, "method": key, "metric": name, "paper": r, "export_4dp": g, "full_precision": float(f), "match_3dp": ok})
                if not ok:
                    mism.append(t1[-1])
    # also against the table file itself (full precision)
    tv = list(csv.DictReader(open(os.path.join(CR, "fig", "table1", "table1_v4.csv"))))
    checks["table1_vs_paper"] = {"n": len(t1), "n_match_3dp": sum(r["match_3dp"] for r in t1), "mismatches": mism, "rows": t1}
    checks["table1_v4_csv_header"] = list(tv[0].keys()) if tv else None
    # ------------------------------------------------------------------ check 2: Figure 4 (fig3_v3 compute + excel csv)
    import make_fig3_v3 as F3
    cov3, auc3, band3 = F3.compute("unseen6")
    mapm = {"V3-T0-D1": "seen2map", "MAG-B": "magician", "MACARONS": "macarons", "RANDOM": "random_walk"}
    c2 = {}
    for m3, key in mapm.items():
        assert m3 in cov3, (m3, list(cov3))
        r = out[key]
        c2[key] = {"max_abs_diff_coverage": float(np.abs(r["cov"] - cov3[m3]).max()), "max_abs_diff_auc": float(np.abs(r["auc"] - auc3[m3]).max()),
                   "max_abs_diff_bands": float(max(np.abs(r[k] - band3[m3][k]).max() for k in ("cov_lo", "cov_hi", "auc_lo", "auc_hi")))}
    ex = list(csv.DictReader(open(os.path.join(CR, "fig", "fig3", "fig3_v3_excel_data.csv"))))
    lab3 = {"seen2map": "Ours", "magician": "MAGICIAN", "macarons": "MACARONS", "random_walk": "Random Walk"}
    for key, lab in lab3.items():
        r = out[key]
        d = 0.0
        for row in ex:
            t = int(row["step"])
            for col, arr in ((f"Coverage {lab}", r["cov"]), (f"Coverage {lab} CI95 low", r["cov_lo"]), (f"Coverage {lab} CI95 high", r["cov_hi"]),
                             (f"AUC {lab}", r["auc"]), (f"AUC {lab} CI95 low", r["auc_lo"]), (f"AUC {lab} CI95 high", r["auc_hi"])):
                d = max(d, abs(float(row[col]) - arr[t]))
        c2[key]["max_abs_diff_vs_fig3_v3_excel_csv_6dp"] = d
    checks["figure4"] = c2
    # Fig. S1 values.csv (5 decimals) vs per-scene arrays
    vs = list(csv.DictReader(open(os.path.join(CR, "supplementary", "fig", "fig2", "values.csv"))))
    inv = {mid: key for key, mid, _ in OUT_METHODS}
    dS1 = 0.0
    n = 0
    for row in vs:
        key = inv[row["method"]]
        res = out if row["domain"] == "outdoor" else ind
        c = res[key]["per"][row["unit"]]
        v = np.array([float(row[f"c{t}"]) for t in range(len(c))])
        dS1 = max(dS1, float(np.abs(v - c).max()))
        n += 1
    checks["figure_s1_values_csv"] = {"rows_compared": n, "max_abs_diff_5dp_csv": dS1}
    # ------------------------------------------------------------------ check 4: lengths
    lens = {}
    for dk, want in (("macarons_pp", 101), ("mp3d", 151)):
        ok = True
        for m in doc["datasets"][dk]["methods"].values():
            ok &= all(len(m[f]) == want for f in ("coverage", "coverage_ci", "auc_at_t", "auc_at_t_ci"))
            ok &= all(len(v) == want for v in m["per_scene"].values())
        lens[dk] = ok
    checks["array_lengths"] = lens
    json.dump(doc, open(os.path.join(OUT, "coverage_curves.json"), "w"), indent=1, allow_nan=False)
    # ------------------------------------------------------------------ latency (Figure S3 = supplementary fig4_v4)
    rows = list(csv.DictReader(open(os.path.join(CR, "supplementary", "fig", "fig4", "fig4_v4.csv"))))
    pts = []
    for r in rows:
        is_mag = r["config"] == "MAG-B"
        K = None if is_mag else int(r["K"])
        variant = None if is_mag else ("one_step" if r["planner"] == "One-Step" else "joint_coverage")
        pts.append({"method": "magician" if is_mag else "seen2map", "variant": variant, "K": K, "config_id": r["config"],
                    "latency_s": r4(r["latency_median_s"]), "latency_err": [r4(r["latency_p25_s"]), r4(r["latency_p75_s"])],
                    "auc20": r4(r["AUC@20"]), "auc20_err": [r4(r["AUC@20_ci95_lo"]), r4(r["AUC@20_ci95_hi"])],
                    "auc100": r4(r["AUC@100"]), "auc100_err": [r4(r["AUC@100_ci95_lo"]), r4(r["AUC@100_ci95_hi"])],
                    "final": r4(r["Final"]), "final_err": [r4(r["Final_ci95_lo"]), r4(r["Final_ci95_hi"])],
                    "n_decisions": int(r["n_decisions"]), "is_default": variant == "joint_coverage" and K == 4})
    order = [("joint_coverage", k) for k in (1, 2, 4, 8)] + [("one_step", k) for k in (1, 2, 4, 8)] + [(None, None)]
    pts = sorted(pts, key=lambda p: order.index((p["variant"], p["K"])))
    lat = {"dataset": "macarons_pp", "source": "Supplementary Figure S3",
           "scope": "six unseen Macarons++ scenes (the setting of the main-paper planning ablation); accuracy over 30 closed-loop episodes "
                    "(6 scenes x 5 starts; K = 1 and 2 averaged over their noise-map replicates); latency over 540 decisions per configuration "
                    "(start 0 of each scene, steps 10-99, exclusive replays of the same six trajectories)",
           "latency_definition": "median planning-decision latency per step (s): from the end of the map update to the selected action "
                                 "(Seen2Map: decision_s - p1_s; MAGICIAN: occupancy + novelty + beam search); plotted on a log axis",
           "latency_timing_runs": "Seen2Map K = 4 joint_coverage and MAGICIAN use the timing of main-paper Table 2 (EXP8-R2); the other seven "
                                  "configurations come from the EXP9 replay timing",
           "hardware": "one NVIDIA L40S GPU, exclusive (one planner process at a time)",
           "x_error": "interquartile range (25th-75th percentile) of the per-step decision latency over the 540 pooled decisions",
           "y_error": "95% percentile bootstrap CI over the 6 scenes (10,000 resamples, seed 0) of the scene-equal mean",
           "points": pts}
    json.dump(lat, open(os.path.join(OUT, "latency_tradeoff.json"), "w"), indent=1, allow_nan=False)
    # ------------------------------------------------------------------ check 3: Figure S3
    import make_fig4_v4 as F4
    T4 = F4.timing()
    A4 = F4.accuracy()
    c3 = {"default_auc20": next(p["auc20"] for p in pts if p["is_default"]),
          "one_step_k4_auc20": next(p["auc20"] for p in pts if p["variant"] == "one_step" and p["K"] == 4)}
    c3["default_auc20_is_0.432"] = f"{c3['default_auc20']:.3f}" == "0.432"
    c3["one_step_k4_auc20_is_0.401"] = f"{c3['one_step_k4_auc20']:.3f}" == "0.401"
    # recompute every point from the S3 script's own loaders (timing records + Table 4 csv + MAGICIAN episodes) vs the exported values
    dl, da = 0.0, 0.0
    for p in pts:
        st = T4["MAG-B" if p["method"] == "magician" else f"OURS-K{p['K']}D{1 if p['variant'] == 'one_step' else 2}"]
        ac = A4["MAG" if p["method"] == "magician" else (p["K"], 1 if p["variant"] == "one_step" else 2)]
        dl = max(dl, abs(st["median"] - p["latency_s"]), abs(st["p25"] - p["latency_err"][0]), abs(st["p75"] - p["latency_err"][1]))
        assert st["n"] == p["n_decisions"] == 540, (p, st["n"])
        for n, f in (("AUC@20", "auc20"), ("AUC@100", "auc100"), ("Final", "final")):
            v, lo, hi = ac[n]
            da = max(da, abs(v - p[f]), abs(lo - p[f + "_err"][0]), abs(hi - p[f + "_err"][1]))
    c3["max_abs_diff_latency_vs_recomputed"] = dl
    c3["max_abs_diff_accuracy_vs_recomputed"] = da
    t2 = {r["method"]: float(r["planning_per_step_s"]) for r in csv.DictReader(open(os.path.join(CR, "fig", "table2", "table2_v3.csv")))}
    c3["table2_plan_seen2map_magician"] = [t2["Seen2Map"], t2["MAGICIAN"]]
    c3["table2_plan_paper_3_37_5_64"] = f"{t2['Seen2Map']:.2f}" == "3.37" and f"{t2['MAGICIAN']:.2f}" == "5.64"
    # paper Table 4 (PDF): K -> (One-Step AUC@20, AUC@100, Final, Joint AUC@20, AUC@100, Final)
    TABLE4 = {1: (.388, .748, .900, .423, .778, .919), 2: (.395, .757, .909, .431, .782, .926),
              4: (.401, .756, .901, .432, .783, .930), 8: (.404, .759, .911, .425, .781, .916)}
    rows4 = []
    for K, ref in TABLE4.items():
        for i, (d, n, f) in enumerate([(1, "AUC@20", "auc20"), (1, "AUC@100", "auc100"), (1, "Final", "final"),
                                       (2, "AUC@20", "auc20"), (2, "AUC@100", "auc100"), (2, "Final", "final")]):
            full = A4[(K, d)][n][0]
            exp = next(p[f] for p in pts if p["K"] == K and p["variant"] == ("one_step" if d == 1 else "joint_coverage"))
            rows4.append({"K": K, "variant": "one_step" if d == 1 else "joint_coverage", "metric": n, "paper": ref[i], "full_precision": full,
                          "export_4dp": exp, "match_3dp": f"{full:.3f}" == f"{ref[i]:.3f}",
                          "export_4dp_rerounded_matches": f"{exp:.3f}" == f"{ref[i]:.3f}"})
    c3["table4_vs_paper"] = {"n": len(rows4), "n_match_3dp": sum(r["match_3dp"] for r in rows4),
                             "boundary_cells": [r for r in rows4 if not r["export_4dp_rerounded_matches"] or f"{r['export_4dp']:.4f}".endswith("5")],
                             "rows": rows4}
    checks["figure_s3"] = c3
    os.makedirs(CHK, exist_ok=True)
    json.dump(checks, open(os.path.join(CHK, "checks.json"), "w"), indent=1, default=float)
    print(json.dumps({"table1": f"{checks['table1_vs_paper']['n_match_3dp']}/{checks['table1_vs_paper']['n']}",
                      "fig4": checks["figure4"], "s1": checks["figure_s1_values_csv"], "lengths": lens,
                      "s3": {k: v for k, v in c3.items() if not k.endswith("keys")}}, indent=1, default=float))


if __name__ == "__main__":
    main()
