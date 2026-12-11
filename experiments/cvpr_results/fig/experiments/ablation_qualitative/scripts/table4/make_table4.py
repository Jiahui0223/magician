"""EXP9 Table 4 -- RayForge conditioning ablation (V3-T0 + D1), 3 real closed-loop arms on Macarons++ All-14 (CPU only).

Arms (same train_v3.json recipe, 40K steps, seed 0, 4 ranks, same selection rule -> EMA@40000 for all three; same D1 planner, K = 4, R10):
  Full RayForge   V3-T0-D1                 latent ray features + 11 explicit geometry channels  (= Table 1 main row, reused)
  Latent-only     V3-T0-LATENT-ONLY-D1     latent ray features only (11 explicit channels removed, U-Net input 67)
  Explicit-only   V3-T0-EXPLICIT-ONLY-D1   11 explicit channels only (rays = None, U-Net input 14; VAE still trained, unused by the generator)
Each arm: 14 scenes x 5 official starts x 100 steps = 70 episodes, MAGICIAN official coverage, replay-verified (manifest/episodes.csv COMPLETE).

Metrics / aggregation as in cvpr_lib (scene = mean of 5 starts, All-14 = unweighted scene mean); CIs: scene bootstrap 10,000 draws, seed 0,
percentile 95 %; effects are scene-paired. Pre-registered reading rule (reports/audit_parts/B_table4.md section 5.1): one seed per arm and a
training-variance sd of 0.003-0.005 (XB) -> a difference is called a difference only if |mean| >= 0.01 AND the paired CI excludes 0.

Outputs (fig/table4/): table4_ray_conditioning.{csv,tex,pdf,png}, table4_effects.csv, table4_per_scene.csv, table4_training_validation.csv,
table4_manifest.csv, table4_checks.csv. Run: CUDA_VISIBLE_DEVICES= python make_table4.py (seen2scene env)."""
import csv
import glob
import json
import os
import re
import sys
import textwrap

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "scripts"))   # fig/scripts
import cvpr_lib as L  # noqa: E402
import render as RD  # noqa: E402

plt = RD.plt
OUT = os.path.join(L.FIG, "table4")
W4 = os.path.join(L.REPO, "work_dirs", "cvpr_results", "exp9_ablation_qualitative", "table4")
# (method id, short name, latent rays, explicit geometry, U-Net input channels, checkpoint sha, run dir with eval.jsonl)
ARMS = [("V3-T0-EXPLICIT-ONLY-D1", "Explicit-only", False, True, 14, L.T4_SHA["V3-T0-EXPLICIT-ONLY-D1"], os.path.join(W4, "t4_explicit_only", "runs", "main")),
        ("V3-T0-LATENT-ONLY-D1", "Latent-only", True, False, 67, L.T4_SHA["V3-T0-LATENT-ONLY-D1"], os.path.join(W4, "t4_latent_only", "runs", "main")),
        ("V3-T0-D1", "Full RayForge", True, True, 78, L.T0_SHA, os.path.join(L.REPO, "work_dirs", "exp6_v3", "task0_vae", "runs", "main"))]
FULL = "V3-T0-D1"
SHORT = {a[0]: a[1] for a in ARMS}
METS = ["AUC@20", "AUC@50", "AUC@100", "Cov@20", "Final"]
REF_T1 = {"AUC@20": 0.420, "AUC@50": 0.633, "AUC@100": 0.763, "Cov@20": 0.646, "Final": 0.911}
THR = 0.01
CONTRASTS = [("V3-T0-EXPLICIT-ONLY-D1", FULL), ("V3-T0-LATENT-ONLY-D1", FULL), ("V3-T0-LATENT-ONLY-D1", "V3-T0-EXPLICIT-ONLY-D1")]
GROUPS = ["All-14", "Dev+Test-8", "Train-6"]
NOTE = ("Macarons++ All-14: 14 scenes × 5 official starts, 100 steps, official coverage, scene-equal means; each row = 70 real closed-loop episodes. "
        "All three generators are trained from scratch with the identical recipe (40K steps, seed 0, same data stream, same selection rule -> EMA@40K) "
        "and planned with the identical D1 planner (K = 4); only the conditioning inputs differ. One seed per arm: differences below 0.01 are not interpreted. "
        "Paired 95 % scene-bootstrap CIs: table4_effects.csv.")


def handshake(E):
    """Episode planner handshake (ckpt sha, K, depth, lambda, eps, R10, frozen D-v1 hashes) + T4_MODEL stderr line (cond flags, U-Net input)."""
    ref = None
    checks, man = [], []
    for m, short, lat, exp, inch, sha, _ in ARMS:
        bad, seen = [], {k: set() for k in ("ckpt", "K", "depth", "lam", "eps", "refresh", "d_cfg", "d_pol", "h_pol", "t4")}
        for key, r in sorted(E[m].items()):
            ep = json.load(open(os.path.join(L.REPO, r["episode_file"])))
            h = ep["planner_hello"][0] if isinstance(ep.get("planner_hello"), list) else ep["planner_hello"]
            p = h["planner"]
            dp = p["d_policy"]
            got = {"ckpt": h["ckpt_sha256"], "K": p["K"], "depth": dp["policy_cfg"]["depth"], "lam": dp["policy_cfg"]["lambda_risk"], "eps": dp["policy_cfg"]["eps_cov"],
                   "refresh": p["refresh"], "d_cfg": dp["config_sha256"], "d_pol": dp["d_policy_file_sha256"], "h_pol": dp["h_policy_file_sha256"]}
            if m != FULL:                                      # T4 runner: planner stderr carries the T4_MODEL line
                sd = os.path.join(os.path.dirname(os.path.dirname(os.path.join(L.REPO, r["episode_file"]))), "planner_logs",
                                  os.path.basename(r["episode_file"]).replace("ep_", "pl_").replace(".json", ".stderr"))
                t4 = [json.loads(x.split("T4_MODEL ", 1)[1]) for x in open(sd) if x.startswith("T4_MODEL ")] if os.path.exists(sd) else []
                got["t4"] = (t4[0]["sha256"], t4[0]["cond"]["latent"], t4[0]["cond"]["explicit"], t4[0]["unet_in_ch"], t4[0]["params"]["total"]) if t4 else None
            for k, v in got.items():
                seen[k].add(str(v))
            core = (got["K"], got["depth"], got["lam"], got["eps"], got["refresh"], got["d_cfg"], got["d_pol"], got["h_pol"])
            if m == FULL:
                ref = ref or core
            ok = got["ckpt"] == sha and got["K"] == 4 and got["depth"] == 2 and got["lam"] == 0.0 and got["eps"] == 1.0 and got["refresh"] == "R10" \
                and len(ep["coverage"]) == L.MOVES + 1
            if m != FULL:
                ok = ok and got["t4"] is not None and got["t4"][:4] == (sha, lat, exp, inch)
            if not ok:
                bad.append(f"{key[0]}_s{key[1]}")
            seen.setdefault("_core", set()).add(core)
        checks.append(["handshake", m, f"70 episodes: ckpt sha {sha[:8]}, K 4, depth 2, lambda 0, eps 1.0, R10" + ("" if m == FULL else f"; T4_MODEL latent={lat} explicit={exp} unet_in_ch={inch}"),
                       "PASS" if not bad and len(E[m]) == 70 else "FAIL", f"{len(E[m]) - len(bad)}/{len(E[m])} ok {bad[:3]}"])
        man.append([m, short, int(lat), int(exp), inch, len(E[m]), "REUSED_VERIFIED (Table 1 main row)" if m == FULL else "NEWLY_TRAINED_AND_RUN",
                    "experiments/exp6_v3/ablation_study/experiment_D_h3_lookahead/scripts/sim_out_d.py (Table 1)" if m == FULL else
                    "experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4/sim_out_t4.py (EXP9, 2026-11-12)"]
                   + [";".join(sorted(seen[k])) for k in ("ckpt", "K", "depth", "lam", "refresh", "d_cfg", "d_pol", "h_pol", "t4")])
    return checks, man, ref


def training_validation():
    """eval.jsonl @ step 40000 of each arm (trainer's own dev evaluation: indoor val + outdoor scenes); lower is better except hit_ratio (-> 1)."""
    rows = []
    for m, short, *_, run in ARMS:
        ev = [json.loads(x) for x in open(os.path.join(run, "eval.jsonl"))]
        e = [x for x in ev if x["step"] == 40000][-1]
        for part, fm, samp in (("indoor val", "fm_in_val", "samp_in_val"), ("outdoor scenes", "fm_out_sc", "samp_out_sc")):
            s = e[samp]
            rows.append([m, short, part, 40000, repr(e[fm]), repr(s["brier"]), repr(s["fair_es_arclength_vox"]), repr(s["false_wall"]), repr(s["hit_ratio"]),
                         os.path.relpath(os.path.join(run, "eval.jsonl"), L.REPO)])
    return rows


def main():
    E = {a[0]: L.load_manifest(a[0]) for a in ARMS}
    tab = {m: L.scene_table(E[m], METS) for m in E}
    checks = []
    g0 = set(E[FULL])
    checks.append(["grid", "3 arms", "70 COMPLETE (replay-verified) episodes per arm on the identical 14 scenes x 5 official starts",
                   "PASS" if all(set(E[m]) == g0 and len(E[m]) == 70 and len(tab[m]) == 14 for m in E) else "FAIL", ";".join(f"{m}={len(E[m])}" for m in E)])
    hs, man, _ = handshake(E)
    checks += hs
    V = {m: {n: L.boot_ci([tab[m][s][n] for s in L.SCENE_ORDER]) for n in METS} for m in E}
    got = {n: round(V[FULL][n][0], 3) for n in METS}
    checks.append(["table1", FULL, f"Full RayForge row == Table 1 main row {REF_T1} (3 decimals)", "PASS" if got == REF_T1 else "FAIL", str(got)])
    t1 = {r["method_id"]: r for r in csv.DictReader(open(os.path.join(L.FIG, "table1", "table1_all14_full.csv")))}
    dmax = max(abs(V[FULL][n][0] - float(t1[FULL][n])) for n in METS)
    checks.append(["table1", FULL, "Full RayForge row == fig/table1/table1_all14_full.csv (full precision)", "PASS" if dmax < 1e-12 else "FAIL", f"max abs diff {dmax:.1e}"])

    # main table
    hdr = ["row", "method_id", "latent_ray_features", "explicit_geometry", "unet_in_ch", "n_episodes", "n_scenes"] + METS + [f"{n}_{b}" for n in METS for b in ("ci95_lo", "ci95_hi")]
    rows = [[short, m, int(lat), int(exp), inch, len(E[m]), len(tab[m])] + [repr(V[m][n][0]) for n in METS] + [repr(x) for n in METS for x in V[m][n][1:]]
            for m, short, lat, exp, inch, *_ in ARMS]
    L.write_csv(os.path.join(OUT, "table4_ray_conditioning.csv"), hdr, rows)
    L.write_csv(os.path.join(OUT, "table4_per_scene.csv"), ["scene_id", "official_name", "split", "row", "method_id", "n_starts"] + METS,
                [[s, L.NAME[s], L.SPLIT[s], SHORT[m], m, 5] + [repr(tab[m][s][n]) for n in METS] for s in L.SCENE_ORDER for m, *_ in ARMS])
    # paired effects
    eff = []
    for a, b in CONTRASTS:
        for g in GROUPS:
            ss = L.GROUPS[g]
            for n in METS:
                d = np.array([tab[a][s][n] - tab[b][s][n] for s in ss])
                mu, lo, hi = L.boot_ci(d)
                ks = sorted(k for k in E[a] if k[0] in ss)
                ep = np.array([L.metric(E[a][k]["coverage_official"], n) - L.metric(E[b][k]["coverage_official"], n) for k in ks])
                excl = lo > 0 or hi < 0
                eff.append([f"{SHORT[a]} - {SHORT[b]}", a, b, g, n, repr(mu), repr(lo), repr(hi), "yes" if excl else "no",
                            "yes" if (excl and abs(mu) >= THR) else "no", len(ss), int((d > 0).sum()), int((d < 0).sum()), int((ep > 0).sum()), int((ep < 0).sum()), len(ep)])
    L.write_csv(os.path.join(OUT, "table4_effects.csv"),
                ["contrast", "method_a", "method_b", "scene_group", "metric", "mean_diff", "ci95_lo", "ci95_hi", "ci_excludes_0", f"meets_preregistered_rule(|d|>={THR}_and_ci_excl_0)",
                 "n_scenes", "scene_wins", "scene_losses", "episode_wins", "episode_losses", "n_episode_pairs"], eff)
    L.write_csv(os.path.join(OUT, "table4_training_validation.csv"),
                ["method_id", "row", "split", "step", "fm_loss", "brier", "fair_es_arclength_vox", "false_wall", "hit_ratio", "source"], training_validation())
    L.write_csv(os.path.join(OUT, "table4_manifest.csv"),
                ["method_id", "row", "latent_ray_features", "explicit_geometry", "unet_in_ch", "n_episodes", "status", "closed_loop_runner", "ckpt_sha256", "K_handshake",
                 "depth_handshake", "lambda", "refresh", "d_config_sha256", "d_policy_sha256", "h_policy_sha256", "t4_model_line(sha,latent,explicit,unet_in_ch,params)"], man)
    core = {r[0]: r[9:16] for r in man}
    same = len({tuple(v[:-1]) for v in core.values()}) == 1                     # K, depth, lambda, refresh, configs/policies identical across arms
    checks.append(["planner", "3 arms", "identical planner handshake across arms (K, depth, lambda, R10, frozen D-v1 config / policy hashes)", "PASS" if same else "FAIL",
                   str({k: v[:-1] for k, v in core.items()})[:300]])
    L.write_csv(os.path.join(OUT, "table4_checks.csv"), ["check", "item", "description", "result", "detail"], checks)
    RD.save(draw(V), os.path.join(OUT, "table4_ray_conditioning"))
    open(os.path.join(OUT, "table4_ray_conditioning.tex"), "w").write(tex(V))
    return V, eff, checks


def best(V):
    return {n: {m for m in V if round(V[m][n][0], 3) == max(round(V[x][n][0], 3) for x in V)} for n in METS}


def draw(V, width=3.45, fs=7.4):
    bst = best(V)
    wn, wc = 0.78, 0.36
    cw = (width - 0.06 - wn - 2 * wc) / len(METS)
    xs = [0.03 + wn + 2 * wc + i * cw for i in range(len(METS))]
    xr, rh = xs[-1] + cw, 0.17
    notes = textwrap.wrap(NOTE, width=104)
    H = rh * (len(ARMS) + 1.3) + 0.1 * len(notes) + 0.1
    fig = plt.figure(figsize=(width, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, width); ax.set_ylim(0, H); ax.axis("off")
    y = H - 0.04
    ax.plot([0.03, xr], [y, y], color="k", lw=0.9)
    yh = y - rh * 0.6
    ax.text(0.05, yh, "Conditioning", fontsize=fs, ha="left", va="center")
    ax.text(0.03 + wn + wc / 2, yh, "Latent", fontsize=fs - 1.4, ha="center", va="center")
    ax.text(0.03 + wn + 1.5 * wc, yh, "Explicit", fontsize=fs - 1.4, ha="center", va="center")
    for i, n in enumerate(METS):
        ax.text(xs[i] + cw / 2, yh, n, fontsize=fs - 1.4, ha="center", va="center")
    y = yh - rh * 0.6
    ax.plot([0.03, xr], [y, y], color="k", lw=0.5)
    for m, short, lat, exp, *_ in ARMS:
        yc = y - rh * 0.5
        if m == FULL:
            ax.add_patch(plt.Rectangle((0.03, y - rh * 0.97), xr - 0.03, rh * 0.94, facecolor="#E6E6E6", edgecolor="none", zorder=0))
        ax.text(0.05, yc, short, fontsize=fs, ha="left", va="center")
        ax.text(0.03 + wn + wc / 2, yc, "✓" if lat else "–", fontsize=fs, ha="center", va="center", family="DejaVu Sans")
        ax.text(0.03 + wn + 1.5 * wc, yc, "✓" if exp else "–", fontsize=fs, ha="center", va="center", family="DejaVu Sans")
        for i, n in enumerate(METS):
            ax.text(xs[i] + cw / 2, yc, f"{V[m][n][0]:.3f}", fontsize=fs, ha="center", va="center", fontweight="bold" if m in bst[n] else "normal")
        y -= rh
    ax.plot([0.03, xr], [y, y], color="k", lw=0.9)
    y -= 0.03
    for t in notes:
        y -= 0.1
        ax.text(0.03, y, t, fontsize=fs - 2.5, va="center", ha="left", color="#333333")
    return fig


def tex(V):
    bst = best(V)
    L_ = [r"% Table 4 (RayForge conditioning ablation), generated by experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4/make_table4.py -- do not edit by hand",
          r"% needs \usepackage{booktabs}, \usepackage{xcolor} (shaded full model) and \usepackage{amssymb} (\checkmark)", r"\begin{table}[t]", r"\centering", r"\footnotesize",
          r"\setlength{\tabcolsep}{3.4pt}", r"\begin{tabular}{@{}lcc" + "c" * len(METS) + "@{}}", r"\toprule",
          r"Conditioning & Latent & Explicit & " + " & ".join(METS) + r" \\", r"\midrule"]
    for m, short, lat, exp, *_ in ARMS:
        cells = [r"\textbf{" + f"{V[m][n][0]:.3f}" + "}" if m in bst[n] else f"{V[m][n][0]:.3f}" for n in METS]
        row = " & ".join([short, r"\checkmark" if lat else "--", r"\checkmark" if exp else "--"] + cells) + r" \\"
        L_.append((r"\rowcolor{gray!15} " if m == FULL else "") + row)
    L_ += [r"\bottomrule", r"\end{tabular}",
           r"\caption{RayForge conditioning ablation on Macarons++ (All-14: 14 scenes $\times$ 5 official starts, 100 steps, official coverage, scene-equal means; "
           r"70 real closed-loop episodes per row). Latent: per-ray latent features from the scene encoder; Explicit: the 11 explicit ray-geometry channels. "
           r"Every generator is trained from scratch with the identical recipe (40K steps, seed 0, same data stream and checkpoint rule) and planned with the identical "
           r"CDGR planner ($K{=}4$); only the conditioning inputs change. Shaded: full model (Table~1). Bold: best per column. One training seed per row; paired "
           r"95\% scene-bootstrap CIs are given in the supplement.}",
           r"\label{tab:ablation_rayforge}", r"\end{table}"]
    return "\n".join(L_) + "\n"


if __name__ == "__main__":
    V, eff, checks = main()
    for c in checks:
        print(f"[{c[3]}] {c[0]} {c[1]}: {c[4][:160]}")
    print("TABLE 4 (All-14 mean [95% scene-bootstrap CI])")
    for m, short, *_ in ARMS:
        print(f"  {short:14s} " + "  ".join(f"{n} {V[m][n][0]:.3f} [{V[m][n][1]:.3f},{V[m][n][2]:.3f}]" for n in METS))
    for r in eff:
        print(f"  {r[0]:30s} {r[3]:10s} {r[4]:8s} {float(r[5]):+.4f} [{float(r[6]):+.4f}, {float(r[7]):+.4f}] excl0={r[8]} rule={r[9]} scenes {r[11]}/{r[12]} ep {r[13]}/{r[14]}")
