"""EXP9 Table 4 V4 (user request 2026-11-16) -- the ray-conditioning ablation re-aggregated on UNSEEN scenes with readable metrics.
No new run: every number comes from the Table 4 V3 records (closed-loop episodes + fixed-state rows).

Changes vs V3:
  1. Scenes. Closed loop: Unseen-6 = the 6 Macarons++ scenes no compared method (and not MAGICIAN) was trained on (alhambra,
     neuschwanstein, eiffel, bridge, barts, sestino_museum; = Table 1 v4 outdoor block); 30 episodes per row. Fixed states only exist for
     the Dev-5 scenes, so the prediction columns use the 3 Dev scenes inside Unseen-6 (eiffel, barts, sestino_museum; 211 states, of which 192
     have both metrics defined for all three variants -- the table uses these same 192 states in every row).
  2. Metrics. fair-ES and Regret are replaced by readable ones:
       Hit F1 (%)        surface-hit F1 of the K = 4 generated first hits on labelled UNKNOWN rays (per state pooled over candidate views
                         and samples, then mean over states; ct_analyze.pred_metrics "f1");
       Depth err. (%)    mean |z_gen - z_gt| / z_gt over rays where the sample and the GT both hit (ct_analyze "rel_tp");
       AUC@20, AUC@100, Final (= Cov@100) of the closed loop (cvpr_lib, official coverage).
     Brier / fair-ES / Regret / Top-1 / Cov@20 / AUC@50 / Cov@50 stay in table4_v4_long.csv (all rows, all scene groups).
  3. Names. Explicit -> "Ray geometry" (the 11 analytic per-ray statistics projected from the partial map), Latent -> "Latent context"
     (per-ray features sampled from the scene latent).
Main table = V3 main block (aligned information freshness: both feature types re-computed at every step). Alternative table = deployed
protocol (latent re-encoded every 10 steps; Both = Table 1 Seen2Map). Outputs fig/table4/table4_v4{,_r10}.tex, table4_v4.csv,
table4_v4_long.csv, table4_v4_effects.csv, table4_v4_checks.csv, table4_v4.{png,pdf}. CPU only (seen2scene env)."""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_table4_v3 as V3  # noqa: E402

V2, CA, L = V3.V2, V3.CA, V3.L
plt = V3.plt
OUT = V3.OUT
UNSEEN6 = V3.UNSEEN6
UNSEEN_DEV = sorted(set(UNSEEN6) & set(L.GROUPS["Dev-5"]))
# key, fixed-state arm, fixed-state group, closed-loop method, latent, geometry, protocol
ROWS = [("L1", "T4L", "lr1", "V3-T0-LATENT-ONLY-D1-LR1", True, False, "aligned"),
        ("E1", "T4E", "lr1", "V3-T0-EXPLICIT-ONLY-D1", False, True, "aligned"),
        ("F1", "T0", "lr1", "V3-T0-D1-LR1", True, True, "aligned"),
        ("L10", "T4L", "main", "V3-T0-LATENT-ONLY-D1", True, False, "deployed"),
        ("E10", "T4E", "main", "V3-T0-EXPLICIT-ONLY-D1", False, True, "deployed"),
        ("F10", "T0", "main", "V3-T0-D1", True, True, "deployed")]
FIXED = ["f1", "rel_tp", "brier", "es", "regret", "top1"]
CL = ["AUC@20", "AUC@50", "AUC@100", "Cov@20", "Cov@50", "Final"]
MAIN = [("f1", "Hit F1 (\\%)", +1, 100), ("rel_tp", "Depth err. (\\%)", -1, 100), ("AUC@20", "AUC@20", +1, 1), ("AUC@100", "AUC@100", +1, 1),
        ("Final", "Final", +1, 1)]


def state_metrics(s):
    pm = CA.pred_metrics(s.camlist, s.u)
    m = V2.state_metrics(s)
    return {"f1": pm["f1"], "rel_tp": pm["rel_tp"], "brier": m["brier"], "es": m["es"], "regret": m["regret"], "top1": m["top1"]}


def nanmean(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if x else float("nan")


def main():
    FS = V3.fixed_states()
    lay = {g: {k: next(iter(v.values())) for k, v in FS[g].items()} for g in FS}
    M = {g: {k: {a: state_metrics(v[a]) for a in v} for k, v in FS[g].items()} for g in FS}
    subsets = {"Unseen-Dev-3": lambda s: s.layer == "outdoor_dev" and s.scene in UNSEEN_DEV, "Dev-5": lambda s: s.layer == "outdoor_dev"}
    keys = {(g, sub): sorted(k for k in FS[g] if f(lay[g][k])) for g in FS for sub, f in subsets.items()}
    T = {r[0]: L.scene_table(L.load(r[3]), CL) for r in ROWS}
    groups = {"Unseen-6": UNSEEN6, "All-14": L.GROUPS["All-14"], "Dev+Test-8": L.GROUPS["Dev+Test-8"]}
    long, vals = [], {}

    def common(g, sub, m):
        """states of the subset where the metric is defined for all three variants (same states in every row)."""
        return [k for k in keys[(g, sub)] if all(M[g][k][a][m] is not None and np.isfinite(M[g][k][a][m]) for a in ("T4L", "T4E", "T0"))]
    for key, arm, g, mid, lat, geo, prot in ROWS:
        for sub in subsets:
            ks = keys[(g, sub)]
            cs = {m: common(g, sub, m) for m in FIXED}
            long.append([key, prot, lat, geo, mid, "fixed", sub, len(cs["f1"]), len({k[0] for k in cs["f1"]})] + [nanmean([M[g][k][arm][m] for k in cs[m]]) for m in FIXED] + [""] * len(CL))
        for gn, sc in groups.items():
            long.append([key, prot, lat, geo, mid, "closed_loop", gn, 5 * len(sc), len(sc)] + [""] * len(FIXED) + [L.group_mean(T[key], sc, m)[0] for m in CL])
        vals[key] = {m: nanmean([M[g][k][arm][m] for k in common(g, "Unseen-Dev-3", m)]) for m in FIXED}
        vals[key]["n_states"] = len(common(g, "Unseen-Dev-3", "f1"))
        vals[key].update({m: L.group_mean(T[key], UNSEEN6, m)[0] for m in CL})
    # ---------------- paired effects (fixed: trajectory-cluster bootstrap, CA.boot; closed loop: scene bootstrap, L.paired)
    rid = {r[0]: r for r in ROWS}
    eff = []
    for a, b, lab in (("L1", "F1", "aligned: Latent only - Both"), ("E1", "F1", "aligned: Geometry only - Both"), ("L1", "E1", "aligned: Latent only - Geometry only"),
                      ("L10", "F10", "deployed: Latent only - Both"), ("E10", "F10", "deployed: Geometry only - Both")):
        ga, gb = rid[a][2], rid[b][2]
        for sub in subsets:
            ks = [k for k in keys[(ga, sub)] if k in FS[gb]]
            for m in FIXED:
                ok = [k for k in ks if all(x is not None and np.isfinite(x) for x in (M[ga][k][rid[a][1]][m], M[gb][k][rid[b][1]][m]))]
                d = [M[ga][k][rid[a][1]][m] - M[gb][k][rid[b][1]][m] for k in ok]
                bt = CA.boot(d, [k[0] for k in ok])
                lo, hi = bt.get("ci") or [np.nan, np.nan]
                eff.append(["fixed", sub, lab, m, bt["d"], lo, hi, "yes" if lo > 0 or hi < 0 else "no", len(ok), f"{bt['wins']}/{bt['losses']} of {bt['clusters']} trajectories"])
        for gn, sc in groups.items():
            for m in CL:
                d, lo, hi, n, w, l_ = L.paired(T[a], T[b], sc, m)
                eff.append(["closed_loop", gn, lab, m, d, lo, hi, "yes" if lo > 0 or hi < 0 else "no", n, f"{w}/{l_} scenes"])
    # ---------------- checks against V3 and Table 1 v4
    checks = []
    assert all(vals[k]["n_states"] == 192 for k in vals), {k: vals[k]["n_states"] for k in vals}      # the caption names 192 states
    v3 = {r["row"]: r for r in csv.DictReader(open(os.path.join(OUT, "table4_v3.csv")))}
    ok = True
    for key, v3key in (("L1", "L1"), ("E1", "E1"), ("F1", "F1"), ("L10", "L10"), ("F10", "F10")):
        g, arm = rid[key][2], rid[key][1]
        ks = keys[(g, "Dev-5")]
        mine = {m: nanmean([M[g][k][arm][m] for k in ks]) for m in ("brier", "es", "regret")}
        mine.update({m: L.group_mean(T[key], L.GROUPS["All-14"], m)[0] for m in ("AUC@20", "AUC@100", "Final")})
        ok &= all(abs(mine[m] - float(v3[v3key][m])) < 1e-9 for m in mine)
    checks.append(["V3 reproduction", "Dev-5 Brier / ES / Regret and All-14 AUC@20 / AUC@100 / Final of the 5 V3 rows == table4_v3.csv", "PASS" if ok else "FAIL"])
    t1 = {(r.get("method") or r.get("Method")): r for r in csv.DictReader(open(os.path.join(L.FIG, "table1", "table1_v4.csv"), encoding="utf-8-sig"))}
    ours = [r for n, r in t1.items() if "Seen2Map" in n or "Ours" in n]
    assert len(ours) == 1, list(t1)
    ok1 = all(abs(round(vals["F10"][m], 3) - float(ours[0][c])) < 1e-9 for m, c in (("AUC@20", "outdoor_AUC@20"), ("AUC@100", "outdoor_AUC@100"), ("Final", "outdoor_Final@100")))
    checks.append(["Table 1 v4", "deployed Both row on Unseen-6 == Table 1 v4 Seen2Map outdoor AUC@20 / AUC@100 / Final (3 decimals)", "PASS" if ok1 else "FAIL"])
    ok2 = all(abs(vals["E1"][m] - vals["E10"][m]) < 1e-12 for m in FIXED + CL)
    checks.append(["Geometry only", "aligned and deployed rows identical (it does not read the latent)", "PASS" if ok2 else "FAIL"])
    n_st = {sub: len(keys[("lr1", sub)]) for sub in subsets}
    checks.append(["fixed states", f"Unseen-Dev-3 = {UNSEEN_DEV}: {n_st['Unseen-Dev-3']} states; Dev-5: {n_st['Dev-5']} states", "PASS" if n_st["Dev-5"] == 495 else "FAIL"])
    assert all(c[2] == "PASS" for c in checks), checks
    # ---------------- outputs
    hdr = ["row", "protocol", "latent_context", "ray_geometry", "method_id", "kind", "scene_group", "n_units", "n_clusters"] + FIXED + CL
    L.write_csv(os.path.join(OUT, "table4_v4_long.csv"), hdr, long)
    L.write_csv(os.path.join(OUT, "table4_v4_effects.csv"), ["kind", "scene_group", "contrast", "metric", "mean_diff", "ci95_lo", "ci95_hi", "ci_excludes_0", "n", "wins_losses"], eff)
    L.write_csv(os.path.join(OUT, "table4_v4_checks.csv"), ["item", "description", "result"], checks)
    L.write_csv(os.path.join(OUT, "table4_v4.csv"), ["row", "protocol", "latent_context", "ray_geometry"] + [m for m, *_ in MAIN],
                [[k, rid[k][6], rid[k][4], rid[k][5]] + [vals[k][m] for m, *_ in MAIN] for k in vals])
    for keys_, name, prot in ((("L1", "E1", "F1"), "table4_v4", "aligned"), (("L10", "E10", "F10"), "table4_v4_r10", "deployed")):
        open(os.path.join(OUT, name + ".tex"), "w").write(tex([vals[k] for k in keys_], [rid[k] for k in keys_], prot))
    draw([vals[k] for k in ("L1", "E1", "F1")], [rid[k] for k in ("L1", "E1", "F1")], os.path.join(OUT, "table4_v4"))
    for k in ("L1", "E1", "F1", "L10", "E10", "F10"):
        print(k, " ".join(f"{m} {vals[k][m] * s:.{1 if s == 100 else 3}f}" for m, _, _, s in MAIN))
    print("checks", [c[2] for c in checks])


def fmt(v, s):
    return f"{v * s:.1f}" if s == 100 else f"{v:.3f}"


def best_idx(vs, m, sign, s):
    r = [round(v[m] * s, 1 if s == 100 else 3) for v in vs]
    b = max(r) if sign > 0 else min(r)
    return {i for i, x in enumerate(r) if x == b}


CAP = {"aligned": ("\\textbf{Ablation of ray conditioning in Seen2Map on unseen scenes.} "
                   "\\emph{Ray geometry}: per-ray statistics projected from the partial map (e.g., the depth of the observed surface and the extent "
                   "of the unknown part of the ray); \\emph{Latent context}: features of the learned scene latent sampled along each ray. "
                   "\\emph{Prediction}: surface-hit F1 and relative depth error of the $K{=}4$ generated first hits on unknown rays, on 192 fixed "
                   "planner states from the unseen scenes Eiffel, Barts and Sestino whose unknown rays contain real surfaces (identical states, candidate views and noise for every row). "
                   "\\emph{Exploration}: closed-loop AUC@20, AUC@100 and final coverage (Cov@100) on the six unseen Macarons++ scenes of "
                   "Table~\\ref{tab:main} (30 episodes per row). All variants share the training recipe and the planner (CDGR, $K{=}4$), and both "
                   "feature types are recomputed at every step. Bold: best."),
       "deployed": ("\\textbf{Ablation of ray conditioning in Seen2Map on unseen scenes} (deployed protocol: latent context re-encoded every "
                    "10 steps, ray geometry every step; the last row is Seen2Map of Table~\\ref{tab:main}). Metrics and scenes as in the main "
                    "version. Bold: best.")}


def tex(vs, rows, prot):
    cells = []
    for i, (v, r) in enumerate(zip(vs, rows)):
        c = ["$\\checkmark$" if r[5] else "--", "$\\checkmark$" if r[4] else "--"]
        for m, _, sign, s in MAIN:
            x = fmt(v[m], s)
            c.append(f"\\textbf{{{x}}}" if i in best_idx(vs, m, sign, s) else x)
        cells.append(("\\rowcolor{gray!15} " if r[4] and r[5] else "") + " & ".join(c) + " \\\\")
    body = "\n".join("        " + c for c in cells)
    H = {k: "\\textbf{\\begin{tabular}[b]{@{}c@{}}" + v + "\\end{tabular}}" for k, v in
         (("geo", "Ray\\\\geometry"), ("lat", "Latent\\\\context"), ("f1", "Hit F1\\\\(\\%)$\\uparrow$"), ("err", "Depth\\\\err. (\\%)$\\downarrow$"),
          ("a20", "AUC@20\\\\$\\uparrow$"), ("a100", "AUC@100\\\\$\\uparrow$"), ("fin", "Final\\\\$\\uparrow$"))}
    return f"""% Table 4 V4 ({prot} protocol), generated by experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4/make_table4_v4.py -- do not edit by hand
% needs booktabs, amssymb (checkmark), xcolor + colortbl (shaded row)
\\begin{{table}}[t]
    \\caption{{{CAP[prot]}}}
    \\label{{tab:conditioning_ablation}}
    \\centering
    \\footnotesize
    \\setlength{{\\tabcolsep}}{{3pt}}
    \\renewcommand{{\\arraystretch}}{{1.15}}
    \\begin{{tabular}}{{@{{}}ccccccc@{{}}}}
        \\toprule
        \\multicolumn{{2}}{{c}}{{\\textbf{{Conditioning}}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{Prediction}}}} & \\multicolumn{{3}}{{c}}{{\\textbf{{Exploration}}}} \\\\
        \\cmidrule(lr){{1-2}} \\cmidrule(lr){{3-4}} \\cmidrule(lr){{5-7}}
        {H["geo"]} & {H["lat"]} & {H["f1"]} & {H["err"]}
        & {H["a20"]} & {H["a100"]} & {H["fin"]} \\\\
        \\midrule
{body}
        \\bottomrule
    \\end{{tabular}}
\\end{{table}}
"""


def draw(vs, rows, path_noext, pred_label="Prediction (Unseen-Dev-3)"):
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})
    hd = ["Ray\ngeometry", "Latent\ncontext", "Hit F1\n(%) ↑", "Depth\nerr. (%) ↓", "AUC@20\n↑", "AUC@100\n↑", "Final\n↑"]
    xs = [0.07, 0.19, 0.33, 0.47, 0.62, 0.76, 0.90]
    fig = plt.figure(figsize=(4.6, 1.45))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.13, 0.95, "Conditioning", ha="center", va="top", fontsize=8, weight="bold")
    ax.text(0.40, 0.95, pred_label, ha="center", va="top", fontsize=8, weight="bold")
    ax.text(0.76, 0.95, "Exploration (Unseen-6)", ha="center", va="top", fontsize=8, weight="bold")
    for x, h in zip(xs, hd):
        ax.text(x, 0.78, h, ha="center", va="top", fontsize=7.5, linespacing=1.0)
    for y in (0.99, 0.52, 0.03):
        ax.plot([0.01, 0.99], [y, y], color="black", lw=0.8 if y != 0.52 else 0.5)
    for i, (v, r) in enumerate(zip(vs, rows)):
        y = 0.43 - i * 0.15
        if r[4] and r[5]:
            ax.add_patch(plt.Rectangle((0.01, y - 0.07), 0.98, 0.14, color="#EDEDED", zorder=0))
        cells = ["✓" if r[5] else "–", "✓" if r[4] else "–"]
        for j, (m, _, sign, s) in enumerate(MAIN):
            cells.append((fmt(v[m], s), i in best_idx(vs, m, sign, s)))
        for j, c in enumerate(cells):
            t, b = (c, False) if isinstance(c, str) else c
            ax.text(xs[j], y, t, ha="center", va="center", fontsize=8, weight="bold" if b else "normal",
                    family="DejaVu Sans" if t in ("✓", "–") else None)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_noext}.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
