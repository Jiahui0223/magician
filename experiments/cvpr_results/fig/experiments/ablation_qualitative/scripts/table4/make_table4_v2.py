"""EXP9 Table 4 V2 -- RayForge conditioning ablation at three levels: prediction (Brier, fair ES) and decision (oracle regret) on fixed
states, plus the closed-loop outcome (AUC@100, Final; Table 4 V1). CPU only; reads the t4_fixed.py rows (group main) and, for the outdoor
truth, the Experiment F rows, through the unchanged Experiment CT analysis (ct_analyze.State: pick rule, official regret, Top-1).

Pre-registered (written before the main rows existed, 2026-11-12 18:55; reports/04_TABLE4_RESULTS.md section 7):
  layers   main = outdoor Dev-5 (495 states of the F pool on colosseum, barts, pantheon, eiffel, sestino_museum; never trained on, never used
           to select any of the three checkpoints); secondary = outdoor Train (260 states, seen scenes) and indoor VALSEL (90 states, H0
           one-step planner, overlaps the trainer's validation subset)
  per state (all candidate views of the state = first-layer legal views outdoor, oracle candidates indoor):
           Brier   = sum over labelled UNKNOWN rays of (mean_k hit_k - label)^2 / #labelled rays
           fair ES = mean over the state's views of the trainer's fair energy score in arc-length voxels
           regret  = official one-step gain of the best candidate - that of the planner's pick (percentage points of coverage); Top-1
  aggregate  unweighted mean over states; paired differences per state, 95 % cluster bootstrap over trajectories (10,000 draws, seed 0),
           scene-cluster bootstrap as a sensitivity column; a difference is called a difference only if the trajectory-cluster CI excludes 0
  closed loop  All-14 AUC@100 and Final from fig/table4/table4_ray_conditioning.csv (70 episodes per arm)
Outputs fig/table4/table4_v2_*.{csv,tex,pdf,png}. Run: python make_table4_v2.py (seen2scene env, CUDA_VISIBLE_DEVICES="")."""
import csv
import glob
import json
import os
import sys
import textwrap

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
sys.path.insert(0, os.path.join(R, "experiments", "exp6_v3", "ablation_study", "experiment_CT_continued_training", "scripts"))
import ct_analyze as CA  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "scripts"))   # fig/scripts
import cvpr_lib as L  # noqa: E402
import render as RD  # noqa: E402

plt = RD.plt
FW = os.path.join(R, "work_dirs", "cvpr_results", "exp9_ablation_qualitative", "table4", "fixed", "states")
OUT = os.path.join(L.FIG, "table4")
ARMS = [("T4L", "V3-T0-LATENT-ONLY-D1", "Latent only"), ("T4E", "V3-T0-EXPLICIT-ONLY-D1", "Explicit only"), ("T0", "V3-T0-D1", "Explicit + Latent (Full)")]
FULL = "T0"
NAME = {a[0]: a[2] for a in ARMS}
LAYERS = [("outdoor_dev", "Outdoor Dev-5 (main)"), ("outdoor_train", "Outdoor Train (seen scenes)"), ("indoor", "Indoor VALSEL (H0 planner)")]
METS = [("brier", "Brier", -1), ("es", "fair ES (vox)", -1), ("regret", "Regret (pp)", -1), ("top1", "Top-1", +1)]
CONTRASTS = [("T4E", "T0"), ("T4L", "T0"), ("T4L", "T4E")]
NOTE = ("Brier / fair ES / Regret: outdoor Dev-5 fixed states (495 states on 5 scenes never used for training or checkpoint selection; "
        "identical states, candidates and noise for every row; planner D1, K = 4). Regret = official one-step coverage gain of the best candidate "
        "minus that of the planner's pick (percentage points). AUC@100 / Final: Macarons++ All-14 closed loop (70 episodes per row). "
        "All three generators share the training recipe (40K steps, seed 0); only the conditioning inputs differ.")


def state_metrics(s):
    cams = s.camlist
    nlm = sum(c["n_lm"] for c in cams)
    es = [c["es_view"] for c in cams if c.get("es_view") is not None]
    return {"brier": (sum(c["brier"] for c in cams) / nlm) if nlm else np.nan, "es": float(np.mean(es)) if es else np.nan,
            "regret": s.dec["off_regret"], "top1": s.dec["off_top1"], "n_lm": nlm, "n_es": len(es)}


def main():
    CA.W = FW
    S = CA.load(["main"])
    keys = {}
    for (ck, tag, t), s in S.items():
        keys.setdefault((tag, t), {})[ck] = s
    full = {k: v for k, v in keys.items() if all(a[0] in v for a in ARMS)}
    checks = [["paired", "all layers", "states with rows of all three arms / all states", "PASS" if len(full) == len(keys) else "FAIL", f"{len(full)}/{len(keys)}"]]
    M = {k: {ck: state_metrics(v[ck]) for ck in v} for k, v in full.items()}
    lay = {k: next(iter(v.values())).layer for k, v in full.items()}
    scene = {k: next(iter(v.values())).scene for k, v in full.items()}
    rows, eff, per_layer = [], [], {}
    for lname, ldisp in LAYERS:
        ks = sorted(k for k in full if lay[k] == lname)
        per_layer[lname] = {"n_states": len(ks), "n_traj": len({k[0] for k in ks}), "n_scenes": len({scene[k] for k in ks})}
        for ck, mid, disp in ARMS:
            vals = {m: float(np.nanmean([M[k][ck][m] for k in ks])) for m, _, _ in METS}
            nlm = sum(M[k][ck]["n_lm"] for k in ks)
            pooled = sum(M[k][ck]["brier"] * M[k][ck]["n_lm"] for k in ks) / nlm if nlm else None
            rows.append([lname, ldisp, ck, mid, disp, len(ks), per_layer[lname]["n_traj"], per_layer[lname]["n_scenes"]] + [vals[m] for m, _, _ in METS] + [pooled])
            per_layer[lname][ck] = vals
        for a, b in CONTRASTS:
            for m, mdisp, _ in METS:
                ok = [k for k in ks if np.isfinite(M[k][a][m]) and np.isfinite(M[k][b][m])]
                d = [M[k][a][m] - M[k][b][m] for k in ok]
                bt = CA.boot(d, [k[0] for k in ok])
                bs = CA.boot(d, [scene[k] for k in ok])
                base = float(np.mean([M[k][b][m] for k in ok]))
                ci = bt.get("ci") if bt else None
                eff.append([lname, f"{NAME[a]} - {NAME[b]}", a, b, m, bt["d"], ci[0] if ci else None, ci[1] if ci else None,
                            "yes" if ci and (ci[0] > 0 or ci[1] < 0) else "no", bt["d"] / base * 100 if base else None, len(ok), bt["clusters"], bt["wins"], bt["losses"],
                            (bs.get("ci") or [None, None])[0], (bs.get("ci") or [None, None])[1], bs["clusters"], int(sum(x > 1e-12 for x in d)), int(sum(x < -1e-12 for x in d))])
    # closed-loop columns (Table 4 V1)
    t1 = {r["method_id"]: r for r in csv.DictReader(open(os.path.join(OUT, "table4_ray_conditioning.csv")))}
    cl = {ck: (float(t1[mid]["AUC@100"]), float(t1[mid]["Final"])) for ck, mid, _ in ARMS}
    # regression / completeness checks
    reg = {}
    for g, f in (("reg_r1", "e3_colosseum_s0"), ("reg_r2", "e3_colosseum_s0"), ("reg_in", "8194nk5LbLH_L0_ogr_p10")):
        p = os.path.join(FW, g, f + ".jsonl")
        rr = [json.loads(x) for x in open(p)] if os.path.exists(p) else []
        reg[g] = [r["regression"] for r in rr if r["ckpt"] == "A_40K"]
    checks.append(["regression R1", "A_40K (T1), D-v2, e3_colosseum_s0 t <= 10", "two-step scores and per-sample V12 == Experiment F rows bitwise",
                   "PASS" if reg["reg_r1"] and all(x.get("scores_bitwise_F") and x.get("V12_bitwise_F") for x in reg["reg_r1"]) else "FAIL", str(len(reg["reg_r1"]))])
    checks.append(["regression R2", "A_40K (T1), D1, e3_colosseum_s0 t <= 10", "D1 scores == V3-D1-H3-NORISK closed-loop planner log bitwise",
                   "PASS" if reg["reg_r2"] and all(x.get("d1_log_bitwise") for x in reg["reg_r2"]) else "FAIL", str(len(reg["reg_r2"]))])
    checks.append(["regression indoor", "A_40K (T1), H0, 8194nk5LbLH_L0 t <= 25", "DistP1 == eval_fixed valsel_s_final T1 rows bitwise",
                   "PASS" if reg["reg_in"] and all(x.get("bitwise_eval_fixed") for x in reg["reg_in"]) else "FAIL", str(len(reg["reg_in"]))])
    sha = {}
    for (ck, tag, t), s in S.items():
        sha.setdefault(ck, set()).add(s.r["ckpt_sha"])
    want = {"T0": L.T0_SHA, "T4E": L.T4_SHA["V3-T0-EXPLICIT-ONLY-D1"], "T4L": L.T4_SHA["V3-T0-LATENT-ONLY-D1"]}
    checks.append(["checkpoints", "3 arms", "every row carries the expected checkpoint sha", "PASS" if all(sha.get(c) == {w} for c, w in want.items()) else "FAIL", str({c: sorted(v) for c, v in sha.items()})[:200]])
    pl = {s.r.get("t4", {}).get("planner") for s in S.values()}
    checks.append(["planner", "rows", "outdoor rows D1 (D-v2 off), indoor rows H0", "PASS" if pl <= {"D1", "H0"} else "FAIL", str(sorted(pl))])
    nes = sum(1 for s in S.values() for c in s.camlist if c.get("es_missing"))
    agree = all(c.get("es_hit_agree_hu", 1) for s in S.values() for c in s.camlist)
    checks.append(["fair ES", "all cameras", "samples found for every camera; trainer hit rule == decoder hit_u on labelled rays", "PASS" if nes == 0 and agree else "FAIL", f"missing {nes}, agree {agree}"])
    exp = {"outdoor_dev": 495, "outdoor_train": 260, "indoor": 90}
    checks.append(["coverage", "layers", f"states per layer == CT fixed-state pool {exp}", "PASS" if all(per_layer[l]["n_states"] == n for l, n in exp.items()) else "FAIL",
                   str({l: per_layer[l]["n_states"] for l in exp})])
    # write
    L.write_csv(os.path.join(OUT, "table4_v2_fixed_states.csv"), ["layer", "layer_display", "arm", "method_id", "row", "n_states", "n_trajectories", "n_scenes"]
                + [m for m, _, _ in METS] + ["brier_pooled_over_rays"], rows)
    L.write_csv(os.path.join(OUT, "table4_v2_effects.csv"), ["layer", "contrast", "arm_a", "arm_b", "metric", "mean_diff", "ci95_lo_traj", "ci95_hi_traj", "ci_excludes_0",
                                                             "relative_change_pct", "n_states", "n_traj_clusters", "traj_wins", "traj_losses", "ci95_lo_scene", "ci95_hi_scene",
                                                             "n_scene_clusters", "state_wins", "state_losses"], eff)
    main_rows = [[NAME[ck], ck, mid, per_layer["outdoor_dev"][ck]["brier"], per_layer["outdoor_dev"][ck]["es"], per_layer["outdoor_dev"][ck]["regret"],
                  per_layer["outdoor_dev"][ck]["top1"], cl[ck][0], cl[ck][1]] for ck, mid, _ in ARMS]
    L.write_csv(os.path.join(OUT, "table4_v2.csv"), ["conditioning", "arm", "method_id", "Brier_outdoor_dev5", "fairES_vox_outdoor_dev5", "regret_pp_outdoor_dev5",
                                                     "top1_outdoor_dev5", "AUC@100_all14_closed_loop", "Final_all14_closed_loop"], main_rows)
    L.write_csv(os.path.join(OUT, "table4_v2_checks.csv"), ["check", "item", "description", "result", "detail"], checks)
    V = {r[1]: r for r in main_rows}
    RD.save(draw(V), os.path.join(OUT, "table4_v2"))
    open(os.path.join(OUT, "table4_v2.tex"), "w").write(tex(V))
    return main_rows, eff, checks, per_layer


COLS = [(3, "Brier", -1, "{:.4f}"), (4, "fair-ES", -1, "{:.2f}"), (5, "Regret", -1, "{:.3f}"), (7, "AUC@100", +1, "{:.3f}"), (8, "Final", +1, "{:.3f}")]


def best(V):
    out = {}
    for i, _, sgn, f in COLS:
        vals = {k: float(f.format(v[i])) for k, v in V.items()}
        tgt = max(vals.values()) if sgn > 0 else min(vals.values())
        out[i] = {k for k, x in vals.items() if x == tgt}
    return out


def draw(V, width=3.45, fs=7.2):
    bst = best(V)
    wn = 1.12
    cw = (width - 0.06 - wn) / len(COLS)
    xs = [0.03 + wn + i * cw for i in range(len(COLS))]
    xr, rh = xs[-1] + cw, 0.17
    notes = textwrap.wrap(NOTE, width=106)
    H = rh * (len(ARMS) + 1.9) + 0.1 * len(notes) + 0.1
    fig = plt.figure(figsize=(width, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, width); ax.set_ylim(0, H); ax.axis("off")
    y = H - 0.04
    ax.plot([0.03, xr], [y, y], color="k", lw=0.9)
    yg = y - rh * 0.45
    ax.text((xs[0] + xs[2] + cw) / 2, yg, "Fixed states (Dev-5)", fontsize=fs - 1.2, ha="center", va="center", style="italic")
    ax.text((xs[3] + xs[4] + cw) / 2, yg, "Closed loop (All-14)", fontsize=fs - 1.2, ha="center", va="center", style="italic")
    ax.plot([xs[0] + 0.03, xs[2] + cw - 0.03], [yg - rh * 0.35] * 2, color="k", lw=0.45)
    ax.plot([xs[3] + 0.03, xs[4] + cw - 0.03], [yg - rh * 0.35] * 2, color="k", lw=0.45)
    yh = yg - rh * 0.8
    ax.text(0.05, yh, "Conditioning", fontsize=fs - 0.6, ha="left", va="center")
    for i, (_, n, sgn, _) in enumerate(COLS):
        ax.text(xs[i] + cw / 2, yh, n + ("↑" if sgn > 0 else "↓"), fontsize=fs - 1.2, ha="center", va="center", family="DejaVu Sans" if False else None)
    y = yh - rh * 0.55
    ax.plot([0.03, xr], [y, y], color="k", lw=0.5)
    for ck, _, disp in ARMS:
        yc = y - rh * 0.5
        if ck == FULL:
            ax.add_patch(plt.Rectangle((0.03, y - rh * 0.97), xr - 0.03, rh * 0.94, facecolor="#E6E6E6", edgecolor="none", zorder=0))
        ax.text(0.05, yc, disp, fontsize=fs - 0.4, ha="left", va="center")
        for i, (j, _, _, f) in enumerate(COLS):
            ax.text(xs[i] + cw / 2, yc, f.format(V[ck][j]), fontsize=fs, ha="center", va="center", fontweight="bold" if ck in bst[j] else "normal")
        y -= rh
    ax.plot([0.03, xr], [y, y], color="k", lw=0.9)
    y -= 0.03
    for t in notes:
        y -= 0.1
        ax.text(0.03, y, t, fontsize=fs - 2.3, va="center", ha="left", color="#333333")
    return fig


def tex(V):
    bst = best(V)
    L_ = [r"% Table 4 V2 (RayForge conditioning: prediction / decision / closed loop), generated by experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4/make_table4_v2.py -- do not edit by hand",
          r"% needs \usepackage{booktabs} and \usepackage{xcolor,colortbl} (shaded full model)", r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.4pt}",
          r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
          r" & \multicolumn{3}{c}{\textit{Fixed states (Dev-5)}} & \multicolumn{2}{c}{\textit{Closed loop (All-14)}} \\", r"\cmidrule(lr){2-4} \cmidrule(lr){5-6}",
          r"Conditioning & Brier$\downarrow$ & fair-ES$\downarrow$ & Regret (pp)$\downarrow$ & AUC@100$\uparrow$ & Final$\uparrow$ \\", r"\midrule"]
    for ck, _, disp in ARMS:
        cells = []
        for j, _, _, f in COLS:
            v = f.format(V[ck][j])
            cells.append(r"\textbf{" + v + "}" if ck in bst[j] else v)
        L_.append((r"\rowcolor{gray!15} " if ck == FULL else "") + " & ".join([disp] + cells) + r" \\")
    L_ += [r"\bottomrule", r"\end{tabular}",
           r"\caption{RayForge conditioning ablation at three levels. Brier and fair energy score (fair-ES, arc-length voxels) measure the predicted first hits on "
           r"labelled unknown rays; Regret is the official one-step coverage gain of the best candidate view minus that of the planner's choice (percentage points). "
           r"These three columns use 495 fixed planner states on the five Dev scenes (never used for training or checkpoint selection), with identical states, "
           r"candidates and noise for every row and the CDGR planner ($K{=}4$). AUC@100 and Final are the Macarons++ All-14 closed loop (70 episodes per row). "
           r"All generators share the training recipe (40K steps, seed 0); only the conditioning inputs differ. Paired 95\% trajectory-cluster bootstrap CIs are in the supplement.}",
           r"\label{tab:ablation_rayforge}", r"\end{table}"]
    return "\n".join(L_) + "\n"


if __name__ == "__main__":
    main_rows, eff, checks, per_layer = main()
    for c in checks:
        print(f"[{c[3]}] {c[0]} {c[1]}: {c[4][:150]}")
    print({k: {kk: vv for kk, vv in v.items() if kk.startswith("n_")} for k, v in per_layer.items()})
    for r in main_rows:
        print(f"  {r[0]:26s} Brier {r[3]:.4f}  ES {r[4]:.2f}  regret {r[5]:.3f}  top1 {r[6]:.3f} | AUC@100 {r[7]:.3f}  Final {r[8]:.3f}")
    for e in eff:
        print(f"  {e[0]:14s} {e[1]:40s} {e[4]:7s} {e[5]:+.4f} [{e[6]:+.4f}, {e[7]:+.4f}] excl0={e[8]} rel {e[9]:+.1f}% traj {e[12]}/{e[13]} of {e[11]} | scene CI [{e[14]:+.4f}, {e[15]:+.4f}]")
