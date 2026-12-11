"""EXP9 Table 3 -- hypothesis count K x planner (One-Step Coverage vs CDGR), 8 real closed-loop cells on Macarons++ All-14 (CPU only).

Cells (all the frozen V3-T0 EMA@40K checkpoint, R10, Euler 10, value_cov eps 1.0 / cell 1.0, lambda 0, nested noise maps 0..K-1):
              K = 1          K = 2          K = 4                        K = 8
  One-Step    V3-T0-K1D1     V3-T0-K2D1     V3-T0-K4D1                   V3-T0-K8D1
  CDGR        V3-T0-K1D2     V3-T0-K2D2     V3-T0-D1 (= Table 1 row)     V3-T0-K8D2
One-Step = KD-v1 depth 1 (mean over the K samples of the per-sample value_cov of the first step); CDGR = frozen D-v1 policy d1 (per-sample
two-view coverage union, averaged over the K samples; only the first step is executed). Each cell: 14 scenes x 5 official starts x 100
steps = 70 episodes, MAGICIAN official coverage, replay-verified (manifest/episodes.csv COMPLETE rows, written by build_manifest.py).

Metrics as in cvpr_lib: AUC@T = trapz(C[0..T]) / T, Cov@T = C[T], Final = C[100]; scene value = mean of the 5 starts, All-14 = unweighted mean
over the 14 scenes. CIs: scene bootstrap (10,000 draws, seed 0, percentile 95 %); effects are scene-paired (same scene, same 5 starts).

Outputs (fig/table3/): table3_hypothesis_planning.{csv,tex,pdf,png}, table3_per_scene.csv, K_effect_by_planner.csv, CDGR_effect_by_K.csv,
table3_k1_noise_replicates.csv, table3_manifest.csv, table3_checks.csv. Run: python make_table3.py (seen2scene env, CUDA_VISIBLE_DEVICES="")."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "scripts"))   # fig/scripts
import cvpr_lib as L  # noqa: E402
import render as RD  # noqa: E402

plt = RD.plt
OUT = os.path.join(L.FIG, "table3")
KS = (1, 2, 4, 8)
PLAN = [(1, "One-Step", "One-Step Coverage"), (2, "CDGR", "CDGR")]          # (planning depth, short name, display)
CELL = {(1, 1): "V3-T0-K1D1", (2, 1): "V3-T0-K2D1", (4, 1): "V3-T0-K4D1", (8, 1): "V3-T0-K8D1",
        (1, 2): "V3-T0-K1D2", (2, 2): "V3-T0-K2D2", (4, 2): "V3-T0-D1", (8, 2): "V3-T0-K8D2"}
FULL = (4, 2)                                                                  # full model = Table 1 main row
METS = ["AUC@20", "AUC@50", "AUC@100", "Cov@20", "Final"]
PAPER_METS = ["AUC@20", "AUC@100", "Final"]
REF_T1 = {"AUC@20": 0.420, "AUC@50": 0.633, "AUC@100": 0.763, "Cov@20": 0.646, "Final": 0.911}   # Table 1 main row (3 decimals)
SHA = {"kd_policy": L.sha_file(os.path.join(L.CV, "fig", "scripts", "table3", "kd_policy.py")),
       "kd9_policy": L.sha_file(os.path.join(L.CV, "fig", "experiments", "ablation_qualitative", "scripts", "table3_k", "kd9_policy.py")),
       "kd_config": L.sha_file(os.path.join(L.CV, "fig", "scripts", "table3", "kd_config.yaml")),
       "d_config": L.sha_file(os.path.join(L.REPO, "experiments/exp6_v3/ablation_study/experiment_D_h3_lookahead/configs/d_config.yaml")),
       "d_policy": L.sha_file(os.path.join(L.REPO, "experiments/exp6_v3/ablation_study/experiment_D_h3_lookahead/scripts/d_policy.py")),
       "h_policy": L.sha_file(os.path.join(L.REPO, "experiments/exp6_v3/H/scripts/h_policy.py"))}
NOTE = ("Macarons++ All-14: 14 scenes × 5 official starts, 100 steps, official coverage, scene-equal means; every cell = 70 real closed-loop "
        "episodes with the same frozen V3-T0 checkpoint, candidates, value_cov and noise keys (K uses the nested noise maps 0..K-1). "
        "Only K and the planner change. Shaded: full model (K = 4, CDGR = Table 1 main row). Bold: highest value per metric over all 8 cells "
        "(3 decimals). 95 % scene-bootstrap CIs and paired effects: K_effect_by_planner.csv, CDGR_effect_by_K.csv.")


def data():
    """-> E {cell: {(scene, start): record}} (manifest COMPLETE rows), tab {cell: {scene: {metric: mean over 5 starts}}}."""
    E = {c: L.load_manifest(m) for c, m in CELL.items()}
    tab = {c: L.scene_table(E[c], METS) for c in CELL}
    return E, tab


def handshake_checks(E):
    """Open every episode file of the 8 cells and check the planner handshake; -> rows for table3_checks.csv and table3_manifest.csv."""
    checks, man = [], []
    for (K, d), m in CELL.items():
        bad, seen = [], {k: set() for k in ("ckpt", "K", "depth", "lam", "eps", "cell", "refresh", "noise", "d_cfg", "d_pol", "h_pol", "kd")}
        for key, r in sorted(E[(K, d)].items()):
            ep = json.load(open(os.path.join(L.REPO, r["episode_file"])))
            h = ep["planner_hello"][0] if isinstance(ep.get("planner_hello"), list) else ep["planner_hello"]
            p = h["planner"]
            dp, kd = p["d_policy"], p.get("kd") or {}
            got = {"ckpt": h["ckpt_sha256"], "K": p["K"], "depth": kd.get("depth", dp["policy_cfg"]["depth"]), "lam": dp["policy_cfg"]["lambda_risk"],
                   "eps": dp["policy_cfg"]["eps_cov"], "cell": dp["policy_cfg"]["cell_size"], "refresh": p["refresh"], "noise": kd.get("noise_offset", 0),
                   "d_cfg": dp["config_sha256"], "d_pol": dp["d_policy_file_sha256"], "h_pol": dp["h_policy_file_sha256"],
                   "kd": kd.get("kd_policy_file_sha256", "none (frozen sim_out_d.py)")}
            for k, v in got.items():
                seen[k].add(v)
            want_kd = "none (frozen sim_out_d.py)" if m == "V3-T0-D1" else (SHA["kd_policy"] if K in (1, 4) else SHA["kd9_policy"])
            ok = (got["ckpt"] == L.T0_SHA and got["K"] == K and got["depth"] == d and got["lam"] == 0.0 and got["eps"] == 1.0 and got["cell"] == 1.0
                  and got["refresh"] == "R10" and got["noise"] == 0 and got["d_cfg"] == (SHA["kd_config"] if d == 1 else SHA["d_config"])
                  and got["d_pol"] == SHA["d_policy"] and got["h_pol"] == SHA["h_policy"] and got["kd"] == want_kd and len(ep["coverage"]) == 101)
            if not ok:
                bad.append(f"{key[0]}_s{key[1]}")
        checks.append(["handshake", m, f"K={K} depth={d}: 70 episodes, T0 sha, K, depth, lambda 0, eps 1.0, cell 1.0, R10, noise offset 0, frozen policy/config hashes, "
                       f"kd file = {'none' if m == 'V3-T0-D1' else ('table3/kd_policy.py' if K in (1, 4) else 'exp9 kd9_policy.py')}",
                       "PASS" if not bad and len(E[(K, d)]) == 70 else "FAIL", f"{len(E[(K, d)]) - len(bad)}/{len(E[(K, d)])} ok {bad[:3]}"])
        runner = ("experiments/exp6_v3/ablation_study/experiment_D_h3_lookahead/scripts/sim_out_d.py (Table 1)" if m == "V3-T0-D1" else
                  "experiments/cvpr_results/fig/scripts/table3/sim_out_kd.py (KD-v1, 2026-11-10)" if K in (1, 4) else
                  "experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table3_k/sim_out_kd9.py (EXP9, 2026-11-11)")
        man.append([m, K, PLAN[d - 1][1], d, 0, len(E[(K, d)]), "REUSED_VERIFIED" if K in (1, 4) else "NEWLY_RUN", runner]
                   + [";".join(sorted(str(x) for x in seen[k])) for k in ("ckpt", "K", "depth", "lam", "refresh", "noise", "d_cfg", "d_pol", "h_pol", "kd")])
    return checks, man


def cell_values(tab):
    """{cell: {metric: (mean, lo, hi)}} All-14 with the scene-bootstrap CI of the mean."""
    return {c: {n: L.boot_ci([tab[c][s][n] for s in L.SCENE_ORDER]) for n in METS} for c in CELL}


def effects(E, tab):
    def row(name, a, b, n):
        d = np.array([tab[a][s][n] - tab[b][s][n] for s in L.SCENE_ORDER])
        m, lo, hi = L.boot_ci(d)
        ep = np.array([L.metric(E[a][k]["coverage_official"], n) - L.metric(E[b][k]["coverage_official"], n) for k in sorted(E[a])])
        return [name, n, repr(m), repr(lo), repr(hi), "yes" if (lo > 0 or hi < 0) else "no", 14, int((d > 0).sum()), int((d < 0).sum()), int((ep > 0).sum()), int((ep < 0).sum()), len(ep)]
    ke, ce = [], []
    for d, short, _ in PLAN:
        for K in (1, 2, 8):
            for n in METS:
                ke.append([short, f"K={K} - K=4"] + row(f"{short}: K={K} minus K=4", (K, d), (4, d), n)[1:])
    for K in KS:
        for n in METS:
            ce.append([f"K={K}", "CDGR - One-Step"] + row(f"K={K}: CDGR minus One-Step", (K, 2), (K, 1), n)[1:])
    for n in METS:                                                              # planner main effect: mean over K of the per-scene CDGR - One-Step
        d = np.array([np.mean([tab[(K, 2)][s][n] - tab[(K, 1)][s][n] for K in KS]) for s in L.SCENE_ORDER])
        m, lo, hi = L.boot_ci(d)
        ce.append(["mean over K=1,2,4,8", "CDGR - One-Step", n, repr(m), repr(lo), repr(hi), "yes" if (lo > 0 or hi < 0) else "no", 14, int((d > 0).sum()), int((d < 0).sum()), "", "", ""])
    return ke, ce


def noise_replicates(tab):
    """K = 1 noise-map replicates (maps 0..3 of the K = 4 set, pre-declared, none selected) as a noise-sensitivity reference."""
    rows = []
    for d, short, _ in PLAN:
        ids = [f"V3-T0-K1D{d}"] + [f"V3-T0-K1D{d}-N{j}" for j in (1, 2, 3)]
        tn = {j: L.scene_table(L.load_manifest(m), METS) for j, m in enumerate(ids)}
        assert all(len(t) == 14 for t in tn.values()), "K = 1 noise replicate incomplete"
        for n in METS:
            v = [float(np.mean([tn[j][s][n] for s in L.SCENE_ORDER])) for j in range(4)]
            k1m = np.array([np.mean([tn[j][s][n] for j in range(4)]) for s in L.SCENE_ORDER])           # per-scene mean over the 4 maps
            r = [short, n, ";".join(ids), ";".join(repr(x) for x in v), repr(float(np.mean(v))), repr(float(np.std(v, ddof=1))), repr(float(max(v) - min(v)))]
            for K in (2, 4, 8):
                dm, lo, hi = L.boot_ci(np.array([tab[(K, d)][s][n] for s in L.SCENE_ORDER]) - k1m)
                r += [repr(dm), repr(lo), repr(hi)]
            rows.append(r)
    return rows


def best_cells(V):
    return {n: {c for c in CELL if round(V[c][n][0], 3) == max(round(V[x][n][0], 3) for x in CELL)} for n in PAPER_METS}


def draw(V, width=3.45, fs=7.6):
    best = best_cells(V)
    wk, gap = 0.36, 0.10
    cw = (width - 0.06 - wk - gap) / (2 * len(PAPER_METS))
    xs, x = [], 0.03 + wk
    for bi in range(2):
        if bi:
            x += gap
        for _ in PAPER_METS:
            xs.append(x)
            x += cw
    xr, rh = x, 0.165
    notes = __import__("textwrap").wrap(NOTE, width=108)
    H = rh * (len(KS) + 2.6) + 0.105 * len(notes) + 0.12
    fig = plt.figure(figsize=(width, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, width); ax.set_ylim(0, H); ax.axis("off")
    y = H - 0.04
    ax.plot([0.03, xr], [y, y], color="k", lw=0.9)
    yd, ys = y - rh * 0.6, y - rh * 1.6
    ax.text(0.03 + wk / 2, ys, "$K$", fontsize=fs, ha="center", va="center")
    for bi, (_, _, disp) in enumerate(PLAN):
        a, b = bi * len(PAPER_METS), bi * len(PAPER_METS) + len(PAPER_METS) - 1
        ax.text((xs[a] + xs[b] + cw) / 2, yd, disp, fontsize=fs + 0.2, ha="center", va="center", fontweight="bold")
        ax.plot([xs[a] + 0.03, xs[b] + cw - 0.03], [yd - rh * 0.45] * 2, color="k", lw=0.45)
        for i, n in enumerate(PAPER_METS):
            ax.text(xs[a + i] + cw / 2, ys, n, fontsize=fs - 0.6, ha="center", va="center")
    y = ys - rh * 0.55
    ax.plot([0.03, xr], [y, y], color="k", lw=0.5)
    y -= rh * 0.1
    for K in KS:
        yc = y - rh * 0.5
        ax.text(0.03 + wk / 2, yc, str(K), fontsize=fs, ha="center", va="center")
        for bi, (d, _, _) in enumerate(PLAN):
            if (K, d) == FULL:
                a = bi * len(PAPER_METS)
                ax.add_patch(plt.Rectangle((xs[a] + 0.01, y - rh * 0.97), cw * len(PAPER_METS) - 0.02, rh * 0.94, facecolor="#E6E6E6", edgecolor="none", zorder=0))
            for i, n in enumerate(PAPER_METS):
                ax.text(xs[bi * len(PAPER_METS) + i] + cw / 2, yc, f"{V[(K, d)][n][0]:.3f}", fontsize=fs, ha="center", va="center",
                        fontweight="bold" if (K, d) in best[n] else "normal")
        y -= rh
    y -= rh * 0.1
    ax.plot([0.03, xr], [y, y], color="k", lw=0.9)
    y -= 0.03
    for t in notes:
        y -= 0.105
        ax.text(0.03, y, t, fontsize=fs - 2.6, va="center", ha="left", color="#333333")
    return fig


def tex(V):
    best = best_cells(V)
    n = len(PAPER_METS)
    L_ = [r"% Table 3 (K x planner), generated by experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table3_fig5/make_table3.py -- do not edit by hand",
          r"% needs \usepackage{booktabs} and \usepackage{xcolor} (shaded full-model cells)", r"\begin{table}[t]", r"\centering", r"\footnotesize",
          r"\setlength{\tabcolsep}{3.6pt}", r"\newcommand{\fullm}[1]{{\setlength{\fboxsep}{1pt}\colorbox{gray!18}{#1}}}",
          r"\begin{tabular}{@{}c" + "c" * n + "@{\\hspace{6pt}}" + "c" * n + "@{}}", r"\toprule",
          rf" & \multicolumn{{{n}}}{{c}}{{\textbf{{One-Step Coverage}}}} & \multicolumn{{{n}}}{{c}}{{\textbf{{CDGR}}}} \\",
          rf"\cmidrule(lr){{2-{1 + n}}} \cmidrule(lr){{{2 + n}-{1 + 2 * n}}}",
          "$K$ & " + " & ".join(PAPER_METS + PAPER_METS) + r" \\", r"\midrule"]
    for K in KS:
        row = [str(K)]
        for d, _, _ in PLAN:
            for m in PAPER_METS:
                v = f"{V[(K, d)][m][0]:.3f}"
                v = r"\textbf{" + v + "}" if (K, d) in best[m] else v
                row.append(r"\fullm{" + v + "}" if (K, d) == FULL else v)
        L_.append(" & ".join(row) + r" \\")
    L_ += [r"\bottomrule", r"\end{tabular}",
           r"\caption{Hypothesis count $K$ $\times$ planner on Macarons++ (All-14: 14 scenes $\times$ 5 official starts, 100 steps, official coverage, "
           r"scene-equal means; every cell is 70 real closed-loop episodes). Same frozen checkpoint, candidates, coverage score and nested noise maps in every "
           r"cell; only $K$ and the planning horizon change. One-Step Coverage scores the first view only; CDGR scores the two-view coverage union per hypothesis. "
           r"Shaded: full model ($K{=}4$, CDGR; Table~1). Bold: highest value per metric over the 8 cells. Paired differences with 95\% scene-bootstrap CIs are given in the supplement.}",
           r"\label{tab:ablation_hypotheses_planning}", r"\end{table}"]
    return "\n".join(L_) + "\n"


def main():
    E, tab = data()
    checks = []
    grid = {c: set(E[c]) for c in CELL}
    g0 = grid[FULL]
    checks.append(["grid", "all 8 cells", "70 COMPLETE (replay-verified) episodes per cell on the identical 14 scenes x 5 official starts",
                   "PASS" if all(g == g0 and len(g) == 70 for g in grid.values()) and len(tab[FULL]) == 14 and all(len(t) == 14 for t in tab.values()) else "FAIL",
                   ";".join(f"{CELL[c]}={len(grid[c])}" for c in CELL)])
    hs, man = handshake_checks(E)
    checks += hs
    V = cell_values(tab)
    got = {n: round(V[FULL][n][0], 3) for n in METS}
    checks.append(["table1", "V3-T0-D1", f"K=4 CDGR cell == Table 1 main row {REF_T1} (3 decimals)", "PASS" if got == REF_T1 else "FAIL", str(got)])
    t1 = {r["method_id"]: r for r in __import__("csv").DictReader(open(os.path.join(L.FIG, "table1", "table1_all14_full.csv")))}
    dmax = max(abs(V[FULL][n][0] - float(t1["V3-T0-D1"][n])) for n in METS)
    checks.append(["table1", "V3-T0-D1", "K=4 CDGR cell == fig/table1/table1_all14_full.csv (full precision)", "PASS" if dmax < 1e-12 else "FAIL", f"max abs diff {dmax:.1e}"])
    # outputs
    hdr = ["K", "planner", "planning_depth", "method_id", "n_episodes", "n_scenes", "full_model"]
    rows = []
    for d, short, _ in PLAN:
        for K in KS:
            c = (K, d)
            rows.append([K, short, d, CELL[c], len(E[c]), len(tab[c]), int(c == FULL)] + [repr(V[c][n][0]) for n in METS]
                        + [x for n in METS for x in (repr(V[c][n][1]), repr(V[c][n][2]))])
    L.write_csv(os.path.join(OUT, "table3_hypothesis_planning.csv"), hdr + METS + [f"{n}_{b}" for n in METS for b in ("ci95_lo", "ci95_hi")], rows)
    ps = [[s, L.NAME[s], L.SPLIT[s], PLAN[d - 1][1], K, CELL[(K, d)], 5] + [repr(tab[(K, d)][s][n]) for n in METS] for s in L.SCENE_ORDER for d, _, _ in PLAN for K in KS]
    L.write_csv(os.path.join(OUT, "table3_per_scene.csv"), ["scene_id", "official_name", "split", "planner", "K", "method_id", "n_starts"] + METS, ps)
    ke, ce = effects(E, tab)
    eh = ["metric", "mean_diff", "ci95_lo", "ci95_hi", "ci_excludes_0", "n_scenes", "scene_wins", "scene_losses", "episode_wins", "episode_losses", "n_episode_pairs"]
    L.write_csv(os.path.join(OUT, "K_effect_by_planner.csv"), ["planner", "contrast"] + eh, ke)
    L.write_csv(os.path.join(OUT, "CDGR_effect_by_K.csv"), ["K", "contrast"] + eh, ce)
    nz = noise_replicates(tab)
    L.write_csv(os.path.join(OUT, "table3_k1_noise_replicates.csv"),
                ["planner", "metric", "K1_method_ids(noise maps 0..3)", "all14_value_per_noise_map", "mean_over_maps", "sd_over_maps(ddof1)", "range_max_minus_min"]
                + [f"K{K}_minus_mean_K1_{x}" for K in (2, 4, 8) for x in ("diff", "ci95_lo", "ci95_hi")], nz)
    L.write_csv(os.path.join(OUT, "table3_manifest.csv"), ["method_id", "K", "planner", "planning_depth", "noise_map_offset", "n_episodes", "status", "closed_loop_runner",
                                                           "ckpt_sha256", "K_handshake", "depth_handshake", "lambda", "refresh", "noise_offset", "depth_config_sha256",
                                                           "d_policy_sha256", "h_policy_sha256", "kd_policy_sha256"], man)
    L.write_csv(os.path.join(OUT, "table3_checks.csv"), ["check", "item", "description", "result", "detail"], checks)
    RD.save(draw(V), os.path.join(OUT, "table3_hypothesis_planning"))
    open(os.path.join(OUT, "table3_hypothesis_planning.tex"), "w").write(tex(V))
    return V, ke, ce, nz, checks


if __name__ == "__main__":
    V, ke, ce, nz, checks = main()
    for c in checks:
        print(f"[{c[3]}] {c[0]} {c[1]}: {c[4][:120]}")
    print("TABLE 3 (All-14 mean [95% scene-bootstrap CI])")
    for d, short, _ in PLAN:
        for K in KS:
            print(f"  {short:9s} K={K}: " + "  ".join(f"{n} {V[(K, d)][n][0]:.3f} [{V[(K, d)][n][1]:.3f},{V[(K, d)][n][2]:.3f}]" for n in METS))
    for r in ke + ce:
        if r[2] in PAPER_METS:
            print(f"  {r[0]:20s} {r[1]:16s} {r[2]:8s} {float(r[3]):+.4f} [{float(r[4]):+.4f}, {float(r[5]):+.4f}] excl0={r[6]} scenes {r[8]}/{r[9]} ep {r[10]}/{r[11]}")
    for r in nz:
        if r[1] in PAPER_METS:
            print(f"  K1 noise {r[0]} {r[1]}: maps {[round(float(x), 3) for x in r[3].split(';')]} sd {float(r[5]):.4f} range {float(r[6]):.4f}")
