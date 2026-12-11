"""Latent-context ablation as figures + an incremental table (2026-11-16, user request: the check-mark table invites reading
"latent 51.5 + geometry 68.6 = 72.0"; show what ADDING latent context to ray geometry brings).
All numbers recomputed from the Table 4 v5 records (prediction: T4-U6 fixed states, group u6_lr1, inside-mesh exclusion as frozen;
exploration: Unseen-6 closed loop, aligned rows). Contrast everywhere: Seen2Map (ray geometry + latent context, LR1) - ray geometry only.
CIs: paired bootstrap over the 6 scenes (10000, seed 0). Panel (b) bins and the forest-plot error framing were chosen after the
Table 4 v5 results were known (exploratory; documented in fig/fig_latent_context/README.md).
Outputs fig/fig_latent_context/: fig_latent_context.{pdf,png} (3 panels, full width; variant A with the coverage-gain curve), fig_latent_context_B.{pdf,png} (variant B with the forest plot), fig_latent_forest.{pdf,png} (relative error
reduction, single column), panel_*.{pdf,png} (single panels), figure_data.csv, and fig/table4/table4_v5b.tex (incremental table)."""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "u6"))
import make_table4_v5 as V5  # noqa: E402

CA, L, V4 = V5.CA, V5.L, V5.V4
plt = V4.plt
OUT = os.path.join(L.FIG, "fig_latent_context")
T4OUT = V4.OUT
OURS, GEO, LAT, INK, MUTED, GRID = "#D55E00", "#555555", "#0072B2", "#222222", "#6B6B6B", "#E6E6E6"
U6 = V4.UNSEEN6
NB = 10000
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.edgecolor": "#444444", "axes.linewidth": 0.6, "xtick.color": "#444444", "ytick.color": "#444444",
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5})
META = {"pdf": {"CreationDate": None, "Creator": "EXP9 make_fig_latent_context.py"}, "png": {"Software": "EXP9 make_fig_latent_context.py"}}


def boot_scene(per_scene_fn, scenes, seed=0):
    """per_scene_fn(idx array of scene positions) -> statistic; returns point, lo, hi over a scene bootstrap."""
    rng = np.random.default_rng(seed)
    b = np.array([per_scene_fn(rng.integers(0, len(scenes), len(scenes))) for _ in range(NB)])
    return per_scene_fn(np.arange(len(scenes))), np.quantile(b, 0.025, axis=0), np.quantile(b, 0.975, axis=0)


def load():
    CA.W, CA.FW = V5.V2.FW, os.path.join(V5.U.W6, "states")
    valid = {(r["scene"], int(r["start"]), int(r["t"])) for r in csv.DictReader(open(os.path.join(T4OUT, "table4_v5_states.csv"))) if r["valid"] == "True"}
    S = CA.load([V5.U.GROUP])
    by = {}
    for (ck, tag, t), s in S.items():
        by.setdefault((tag, t), {})[ck] = s
    R = []
    for (tag, t), v in by.items():
        sc = v["T0"].scene
        if (sc, int(tag.rsplit("_s", 1)[1]), t) not in valid:
            continue
        R.append({"scene": sc, "tag": tag, "t": t, "unk": CA.pred_metrics(v["T0"].camlist, 1.0)["unk_share"], "m": {a: V5.metrics(v[a]) for a in V5.ARMS}})
    return R


def rows_with(R, met):
    return [r for r in R if all(V5.fin(r["m"][a][met]) for a in V5.ARMS)]


def main():
    os.makedirs(OUT, exist_ok=True)
    R = load()
    data = []
    # ---------------- (a) per-trajectory hit F1
    rf = rows_with(R, "f1")
    assert len(rf) == 363, len(rf)                                        # = Table 4 v5
    traj = {}
    for r in rf:
        traj.setdefault((r["scene"], r["tag"]), []).append([r["m"]["T4E"]["f1"], r["m"]["T0"]["f1"]])
    TR = {k: 100 * np.mean(v, 0) for k, v in traj.items()}
    n_up = sum(v[1] > v[0] for v in TR.values())
    d_f1 = 100 * (np.mean([r["m"]["T0"]["f1"] for r in rf]) - np.mean([r["m"]["T4E"]["f1"] for r in rf]))
    for (sc, tag), v in sorted(TR.items()):
        data.append(["a_trajectory_hit_f1", sc, tag, "", v[0], v[1], "", ""])
    # ---------------- (b) gain vs unknown share (quartiles of the state's unknown-ray share)
    q = np.quantile([r["unk"] for r in rf], [0, 0.25, 0.5, 0.75, 1])
    bins = []
    for i in range(4):
        sel = [r for r in rf if q[i] <= r["unk"] and (r["unk"] < q[i + 1] or (i == 3 and r["unk"] <= q[4]))]
        sc = sorted({r["scene"] for r in sel})
        A = {s: np.array([[r["m"]["T4E"]["f1"], r["m"]["T0"]["f1"]] for r in sel if r["scene"] == s]) for s in sc}
        tot = np.array([A[s].sum(0) for s in sc])
        cnt = np.array([len(A[s]) for s in sc], float)
        f = lambda idx, tot=tot, cnt=cnt: 100 * (tot[idx, 1].sum() - tot[idx, 0].sum()) / cnt[idx].sum()  # noqa: E731
        p, lo, hi = boot_scene(f, sc)
        bins.append((q[i], q[i + 1], p, lo, hi, len(sel), int(sum((tot[j, 1] - tot[j, 0]) > 0 for j in range(len(sc)))), len(sc)))
        data.append(["b_gain_vs_unknown_share", f"{100 * q[i]:.0f}-{100 * q[i + 1]:.0f}%", "", len(sel), p, lo, hi, f"{bins[-1][6]}/{len(sc)} scenes"])
    # ---------------- (c) closed-loop coverage difference curve
    E = {r: L.load(mid) for r, mid in (("E1", "V3-T0-EXPLICIT-ONLY-D1"), ("F1", "V3-T0-D1-LR1"))}
    cur = {r: np.array([np.mean([E[r][(s, k)]["coverage_official"] for k in range(5)], 0) for s in U6]) for r in E}
    D = 100 * (cur["F1"] - cur["E1"])
    pc, loc, hic = boot_scene(lambda idx: D[idx].mean(0), U6)
    final_up = int(sum(D[:, 100] > 0))
    for t in range(101):
        data.append(["c_coverage_gain_curve", t, "", 30, pc[t], loc[t], hic[t], ""])
    # ---------------- forest: relative error reduction (error = 1 - accuracy, Brier, 1 - F1, relative depth error; 1 - AUC, 1 - Final)
    forest = []
    for name, met, err in (("Hit error (1 − accuracy)", "accuracy", lambda x: 1 - x), ("Brier score", "brier", lambda x: x),
                           ("Hit F1 error (1 − F1)", "f1", lambda x: 1 - x), ("Depth error (relative)", "rel_tp", lambda x: x)):
        rs = rows_with(R, met)
        sc = sorted({r["scene"] for r in rs})
        tot = np.array([np.array([[err(r["m"][a][met]) for a in ("T4E", "T0")] for r in rs if r["scene"] == s]).sum(0) for s in sc])
        p, lo, hi = boot_scene(lambda idx, tot=tot: 100 * (1 - tot[idx, 1].sum() / tot[idx, 0].sum()), sc)
        forest.append(("Prediction", name, p, lo, hi))
    TT = {r: L.scene_table(L.load(mid), ["AUC@20", "AUC@100", "Final"]) for r, mid in (("E1", "V3-T0-EXPLICIT-ONLY-D1"), ("F1", "V3-T0-D1-LR1"))}
    for name, m in (("Uncovered surface, 100 steps", "Final"), ("1 − AUC@100", "AUC@100"), ("1 − AUC@20", "AUC@20")):
        A = np.array([[1 - TT["E1"][s][m], 1 - TT["F1"][s][m]] for s in U6])
        p, lo, hi = boot_scene(lambda idx, A=A: 100 * (1 - A[idx, 1].mean() / A[idx, 0].mean()), U6)
        forest.append(("Exploration", name, p, lo, hi))
    for g, name, p, lo, hi in forest:
        data.append(["forest_relative_error_reduction", g, name, "", p, lo, hi, "CI excludes 0" if lo > 0 or hi < 0 else "n.s."])
    L.write_csv(os.path.join(OUT, "figure_data.csv"), ["panel", "key1", "key2", "n", "value", "ci95_lo", "ci95_hi", "note"], data)
    # ---------------- figures
    W, H = 6.875, 1.95
    fig = plt.figure(figsize=(W, H))
    axs = [fig.add_axes([0.065, 0.19, 0.245, 0.67]), fig.add_axes([0.395, 0.19, 0.245, 0.67]), fig.add_axes([0.725, 0.19, 0.255, 0.67])]
    panel_a(axs[0], TR, n_up, d_f1)
    panel_b(axs[1], bins)
    panel_c(axs[2], pc, loc, hic, final_up)
    for ax, t in zip(axs, ("(a) Prediction, per trajectory", "(b) Gain vs. unknown share", "(c) Exploration, closed loop")):
        ax.set_title(t, fontsize=8.0, pad=4, loc="left")
    save(fig, os.path.join(OUT, "fig_latent_context"))
    for name, fn, args in (("panel_a_trajectory_scatter", panel_a, (TR, n_up, d_f1)), ("panel_b_gain_vs_unknown", panel_b, (bins,)),
                           ("panel_c_coverage_gain", panel_c, (pc, loc, hic, final_up))):
        f2 = plt.figure(figsize=(2.3, 1.95))
        fn(f2.add_axes([0.2, 0.2, 0.75, 0.72]), *args)
        save(f2, os.path.join(OUT, name))
    fig = plt.figure(figsize=(3.3, 2.0))
    panel_forest(fig.add_axes([0.47, 0.17, 0.48, 0.78]), forest)
    save(fig, os.path.join(OUT, "fig_latent_forest"))
    # variant B: (a) + (b) + forest (relative error reduction) instead of the coverage-gain curve
    fig = plt.figure(figsize=(W, 2.05))
    axs = [fig.add_axes([0.055, 0.19, 0.20, 0.64]), fig.add_axes([0.32, 0.19, 0.21, 0.64]), fig.add_axes([0.765, 0.19, 0.225, 0.64])]
    panel_a(axs[0], TR, n_up, d_f1)
    panel_b(axs[1], bins)
    panel_forest(axs[2], forest, label_x=-1.02, fs=6.6)
    for ax, t, x in zip(axs, ("(a) Prediction, per trajectory", "(b) Gain vs. unknown share", "(c) Error reduction"), (0, 0, -0.95)):
        ax.set_title(t, fontsize=8.0, pad=6, loc="left", x=x)
    axs[2].set_xlabel("Relative error reduction (%)", fontsize=7.3, labelpad=1.5)
    save(fig, os.path.join(OUT, "fig_latent_context_B"))
    # single-plot figure (user 2026-11-16: one figure, one plot): forest plot of the relative error reduction + embedded value table
    rows_single = single_rows(R, TT)
    for r in rows_single:
        data.append(["single_forest_table", r["group"], r["label"], r["n"], r["p"], r["lo"], r["hi"],
                     f"geometry {r['geo_txt']} -> +latent {r['both_txt']}; scenes improved {r['up']}/{r['ns']}"])
    L.write_csv(os.path.join(OUT, "figure_data.csv"), ["panel", "key1", "key2", "n", "value", "ci95_lo", "ci95_hi", "note"], data)
    single_figure(rows_single, os.path.join(OUT, "fig_latent_single"))
    # ---------------- incremental table (same metrics as Table 4 v5)
    t5 = {r["row"]: r for r in csv.DictReader(open(os.path.join(T4OUT, "table4_v5.csv")))}
    eff = {(r["subset"], r["contrast"], r["metric"], r["cluster"]): r for r in csv.DictReader(open(os.path.join(T4OUT, "table4_v5_effects.csv")))}
    open(os.path.join(T4OUT, "table4_v5b.tex"), "w").write(table_b(t5, eff))
    print("a: trajectories", len(TR), "improved", n_up, f"mean dF1 {d_f1:+.2f}")
    print("b:", [(f"{100 * a:.0f}-{100 * b:.0f}%", round(p, 2), round(lo, 2), round(hi, 2)) for a, b, p, lo, hi, *_ in bins])
    print("c: gain at 100", round(pc[100], 2), [round(loc[100], 2), round(hic[100], 2)], "scenes up", final_up)
    print("forest:", [(n, round(p, 1), round(lo, 1), round(hi, 1)) for _, n, p, lo, hi in forest])


def style(ax):
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7)


def panel_a(ax, TR, n_up, d_f1):
    style(ax)
    v = np.array(list(TR.values()))
    lo, hi = np.floor(v.min() / 10) * 10 - 2, min(100, np.ceil(v.max() / 10) * 10 + 2)
    ax.fill_between([lo, hi], [lo, hi], [hi, hi], color=OURS, alpha=0.06, lw=0, zorder=0)
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.scatter(v[:, 0], v[:, 1], s=16, color=OURS, edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Hit F1 (%), ray geometry only", fontsize=7.5, labelpad=1.5)
    ax.set_ylabel("Hit F1 (%), + latent context", fontsize=7.5, labelpad=1.5)
    ax.text(0.97, 0.05, f"{n_up}/{len(TR)} trajectories improve\nmean +{d_f1:.1f} pts", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=INK,
            linespacing=1.1)


def panel_b(ax, bins):
    style(ax)
    x = np.arange(len(bins))
    p = np.array([b[2] for b in bins])
    lo, hi = np.array([b[3] for b in bins]), np.array([b[4] for b in bins])
    ax.axhline(0, color=MUTED, lw=0.7)
    ax.bar(x, p, width=0.55, color=OURS, alpha=0.85, zorder=2)
    ax.errorbar(x, p, yerr=[p - lo, hi - p], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
    for i, b in enumerate(bins):
        ax.text(i, hi[i] + 0.25, f"+{b[2]:.1f}", ha="center", va="bottom", fontsize=6.8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{100 * b[0]:.0f}–{100 * b[1]:.0f}%" for b in bins], fontsize=6.8)
    ax.set_xlabel("Share of unknown rays in the view (quartiles)", fontsize=7.5, labelpad=1.5)
    ax.set_ylabel("Δ Hit F1 (pts)", fontsize=7.5, labelpad=1.5)
    ax.set_ylim(min(0, lo.min() - 0.5), hi.max() + 1.6)


def panel_c(ax, pc, lo, hi, final_up):
    style(ax)
    t = np.arange(len(pc))
    ax.axhline(0, color=MUTED, lw=0.7)
    ax.fill_between(t, lo, hi, color=OURS, alpha=0.18, lw=0)
    ax.plot(t, pc, color=OURS, lw=1.5)
    ax.plot([100], [pc[100]], "o", ms=3.5, color=OURS, markeredgecolor="white", markeredgewidth=0.6)
    ax.text(97, pc[100] + 0.55, f"+{pc[100]:.1f} pts at 100 steps\n({final_up}/6 scenes)", ha="right", va="bottom", fontsize=6.8, color=INK, linespacing=1.1)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Step", fontsize=7.5, labelpad=1.5)
    ax.set_ylabel("Δ coverage (pts)", fontsize=7.5, labelpad=1.5)
    ax.text(0.02, 0.04, "band: 95% CI over scenes", transform=ax.transAxes, fontsize=6.3, color=MUTED, ha="left", va="bottom")


def panel_forest(ax, forest, label_x=-0.98, fs=7.0):
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=fs)
    ax.tick_params(axis="x", labelsize=7)
    y = np.arange(len(forest))[::-1].astype(float)
    y[len([f for f in forest if f[0] == "Prediction"]):] -= 0.6                 # gap between the two groups
    ax.axvline(0, color=MUTED, lw=0.7)
    for yi, (g, name, p, lo, hi) in zip(y, forest):
        sig = lo > 0 or hi < 0
        ax.plot([lo, hi], [yi, yi], color=OURS if sig else "#9A9A9A", lw=1.2, solid_capstyle="round")
        ax.plot([p], [yi], "o", ms=4.2, color=OURS if sig else "white", markeredgecolor=OURS if sig else "#9A9A9A", markeredgewidth=1.0)
        ax.text(max(hi, p) + 0.8, yi, f"{p:.0f}%" if sig else f"{p:.0f}% (n.s.)", va="center", ha="left", fontsize=6.6, color=INK if sig else MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels([f[1] for f in forest])
    ax.set_xlabel("Error reduction from adding latent context (%)", fontsize=7.3, labelpad=1.5)
    n_pred = len([f for f in forest if f[0] == "Prediction"])
    ax.text(label_x, y[0] + 0.75, "Prediction", transform=ax.get_yaxis_transform(), fontsize=fs + 0.2, ha="left", va="center", weight="bold")
    ax.text(label_x, y[n_pred] + 0.75, "Exploration", transform=ax.get_yaxis_transform(), fontsize=fs + 0.2, ha="left", va="center", weight="bold")
    ax.set_xlim(min(-10, min(f[3] for f in forest) - 2), max(f[4] for f in forest) + 12)
    ax.set_ylim(y.min() - 0.6, y.max() + 1.2)


def save(fig, base):
    for ext in ("pdf", "png"):
        fig.savefig(f"{base}.{ext}", dpi=300, metadata=META[ext])
    plt.close(fig)


def table_b(t5, eff):
    def g(r, m):
        return float(t5[r][m])

    def star(m):
        e = eff[("valid", "Geometry only - Both", m, "scene")] if m in ("f1", "rel_tp") else eff[("Unseen-6", "Geometry only - Both", m, "scene")]
        return "^{*}" if e["ci_excludes_0"] == "yes" else ""

    E, F, Lr = "E1", "F1", "L1"
    M = ("f1", "rel_tp", "AUC@20", "AUC@100", "Final")
    pct = ("f1", "rel_tp")
    fm = lambda r, m: f"{100 * g(r, m):.1f}" if m in pct else f"{g(r, m):.3f}"  # noqa: E731

    def delta(m):
        d = g(F, m) - g(E, m)
        v = f"{abs(d) * (100 if m in pct else 1):.{1 if m in pct else 3}f}"
        return f"\\textcolor{{OursGain}}{{${'+' if d >= 0 else '-'}{v}{star(m)}$}}"

    hd = lambda a, b: f"\\begin{{tabular}}[b]{{@{{}}c@{{}}}}{a}\\\\{b}\\end{{tabular}}"  # noqa: E731
    row_e = " & ".join(fm(E, m) for m in M)
    row_f = " & ".join(f"\\textbf{{{fm(F, m)}}}" for m in M)
    row_d = " & ".join(delta(m) for m in M)
    row_l = " & ".join(f"\\textcolor{{gray}}{{{fm(Lr, m)}}}" for m in M)
    heads = " & ".join((hd("Hit F1", "(\\%)$\\uparrow$"), hd("Depth", "err. (\\%)$\\downarrow$"), hd("AUC@20", "$\\uparrow$"), hd("AUC@100", "$\\uparrow$"),
                        hd("Final", "$\\uparrow$")))
    return f"""% Table 4 V5b (incremental layout of Table 4 v5; same numbers), generated by
% experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4/make_fig_latent_context.py -- do not edit by hand
% needs booktabs, xcolor + colortbl; defines the colour OursGain (= the Ours colour of the paper figures, #D55E00)
\\definecolor{{OursGain}}{{HTML}}{{D55E00}}
\\begin{{table}}[t]
    \\caption{{\\textbf{{What latent context adds to ray geometry}} on the six unseen scenes. \\emph{{Ray geometry}}: per-ray statistics
    projected from the partial map; \\emph{{+ latent context}}: adding features of the learned scene latent sampled along each ray (= Seen2Map);
    $\\Delta$: change from adding latent context ($^{{*}}$: 95\\% CI over scenes excludes 0). Prediction: surface-hit F1 and relative depth
    error of the $K{{=}}4$ generated first hits on unknown rays (363 fixed planner states); exploration: closed-loop AUC@20, AUC@100 and final
    coverage (30 episodes per row). \\emph{{Latent only}}: latent context without ray geometry (reference).}}
    \\label{{tab:conditioning_ablation}}
    \\centering
    \\footnotesize
    \\setlength{{\\tabcolsep}}{{2.5pt}}
    \\renewcommand{{\\arraystretch}}{{1.15}}
    \\begin{{tabular}}{{@{{}}lccccc@{{}}}}
        \\toprule
        & \\multicolumn{{2}}{{c}}{{\\textbf{{Prediction}}}} & \\multicolumn{{3}}{{c}}{{\\textbf{{Exploration}}}} \\\\
        \\cmidrule(lr){{2-3}} \\cmidrule(lr){{4-6}}
        \\textbf{{Inputs}} & {heads} \\\\
        \\midrule
        Ray geometry & {row_e} \\\\
        \\rowcolor{{gray!12}} + Latent context & {row_f} \\\\
        \\rowcolor{{gray!12}} \\quad\\textcolor{{OursGain}}{{$\\Delta$}} & {row_d} \\\\
        \\midrule
        \\textcolor{{gray}}{{Latent only}} & {row_l} \\\\
        \\bottomrule
    \\end{{tabular}}
\\end{{table}}
"""


def single_rows(R, TT):
    """Rows of the single-plot figure: relative error reduction (scene bootstrap), absolute values, scenes improved."""
    out = []
    for met, label, err, fmt in (("f1", "Hit F1 (%)", lambda x: 1 - x, lambda v: f"{100 * v:.1f}"),
                                 ("accuracy", "Hit accuracy (%)", lambda x: 1 - x, lambda v: f"{100 * v:.1f}"),
                                 ("brier", "Brier score", lambda x: x, lambda v: f"{v:.3f}"),
                                 ("rel_tp", "Depth error (%)", lambda x: x, lambda v: f"{100 * v:.1f}")):
        rs = rows_with(R, met)
        sc = sorted({r["scene"] for r in rs})
        per = {s_: np.array([[r["m"][a][met] for a in ("T4E", "T0")] for r in rs if r["scene"] == s_]) for s_ in sc}
        tot = np.array([np.vectorize(err)(per[s_]).sum(0) for s_ in sc])
        p, lo, hi = boot_scene(lambda idx, tot=tot: 100 * (1 - tot[idx, 1].sum() / tot[idx, 0].sum()), sc)
        allv = np.concatenate([per[s_] for s_ in sc])
        up = int(sum(tot[i, 1] < tot[i, 0] for i in range(len(sc))))
        out.append({"group": "Prediction", "label": label, "n": len(rs), "p": p, "lo": lo, "hi": hi, "geo_txt": fmt(allv[:, 0].mean()),
                    "both_txt": fmt(allv[:, 1].mean()), "up": up, "ns": len(sc)})
    for m, label in (("Final", "Final coverage"), ("AUC@100", "AUC@100"), ("AUC@20", "AUC@20")):
        A = np.array([[1 - TT["E1"][s_][m], 1 - TT["F1"][s_][m]] for s_ in U6])
        p, lo, hi = boot_scene(lambda idx, A=A: 100 * (1 - A[idx, 1].mean() / A[idx, 0].mean()), U6)
        out.append({"group": "Exploration", "label": label, "n": 30, "p": p, "lo": lo, "hi": hi, "geo_txt": f"{1 - A[:, 0].mean():.3f}",
                    "both_txt": f"{1 - A[:, 1].mean():.3f}", "up": int(sum(A[:, 1] < A[:, 0])), "ns": len(U6)})
    return out


def single_figure(rows, base):
    from matplotlib.transforms import blended_transform_factory as blend
    W, ROW, TOP, BOT = 3.35, 0.205, 0.36, 0.40
    groups = [("Prediction", "363 states"), ("Exploration", "30 episodes")]
    lines = []
    for g, sub in groups:
        lines.append(("head", g, sub))
        lines += [("row", r) for r in rows if r["group"] == g]
    H = TOP + BOT + ROW * len(lines)
    fig = plt.figure(figsize=(W, H))
    X0, X1 = 1.02, 2.06                                                    # plot area (in)
    ax = fig.add_axes([X0 / W, BOT / H, (X1 - X0) / W, ROW * len(lines) / H])
    ys = np.arange(len(lines))[::-1] + 0.5
    lo_x = min(-6.0, min(r["lo"] for r in rows) - 2)
    hi_x = max(r["hi"] for r in rows) + 9
    ax.set_xlim(lo_x, hi_x)
    ax.set_ylim(0, len(lines))
    for sname in ("top", "right", "left"):
        ax.spines[sname].set_visible(False)
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=6.6, pad=1.5)
    ax.axvline(0, color=MUTED, lw=0.7)
    tf = blend(fig.transFigure, ax.transData)
    xl, xg, xb, xs = 0.04 / W, 2.30 / W, 2.70 / W, 3.31 / W               # label | geometry | + latent | scenes
    yh = len(lines) + 0.55
    fig.text(xl, (BOT + ROW * len(lines) + 0.13) / H, "Metric", fontsize=6.8, weight="bold", ha="left", va="bottom")
    fig.text((X0 + X1) / 2 / W, (BOT + ROW * len(lines) + 0.13) / H, "Error reduction (%)", fontsize=6.8, weight="bold", ha="center", va="bottom")
    fig.text(xg, (BOT + ROW * len(lines) + 0.13) / H, "Ray geom.", fontsize=6.6, weight="bold", ha="center", va="bottom")
    fig.text(xb, (BOT + ROW * len(lines) + 0.13) / H, "+ Latent", fontsize=6.4, weight="bold", ha="center", va="bottom", color=OURS)
    fig.text(xs, (BOT + ROW * len(lines) + 0.13) / H, "Scenes", fontsize=6.4, weight="bold", ha="right", va="bottom")
    fig.add_artist(plt.Line2D([0.02 / W, (W - 0.02) / W], [(BOT + ROW * len(lines) + 0.08) / H] * 2, color="#444444", lw=0.6))
    for y, ln in zip(ys, lines):
        if ln[0] == "head":
            ax.text(xl, y - 0.05, f"{ln[1]}", transform=tf, fontsize=6.8, weight="bold", ha="left", va="center", color=INK)
            ax.text(xl + 0.66 / W, y - 0.05, f"({ln[2]})", transform=tf, fontsize=6.2, ha="left", va="center", color=MUTED)
            continue
        r = ln[1]
        sig = r["lo"] > 0 or r["hi"] < 0
        col = OURS if sig else "#9A9A9A"
        ax.plot([r["lo"], r["hi"]], [y, y], color=col, lw=1.3, solid_capstyle="round", zorder=2)
        ax.plot([r["p"]], [y], "o", ms=4.3, color=col if sig else "white", markeredgecolor=col, markeredgewidth=1.0, zorder=3)
        ax.text(r["hi"] + 1.2, y, f"{r['p']:.0f}%" + ("" if sig else " n.s."), fontsize=6.4, va="center", ha="left", color=INK if sig else MUTED)
        ax.text(xl + 0.08 / W, y, r["label"], transform=tf, fontsize=6.6, ha="left", va="center", color=INK)
        ax.text(xg, y, r["geo_txt"], transform=tf, fontsize=6.6, ha="center", va="center", color=INK)
        ax.text((xg + xb) / 2, y, "\u2192", transform=tf, fontsize=6.4, ha="center", va="center", color=MUTED)
        ax.text(xb, y, r["both_txt"], transform=tf, fontsize=6.6, ha="center", va="center", color=INK, weight="bold")
        ax.text(xs, y, f"{r['up']}/{r['ns']}", transform=tf, fontsize=6.6, ha="right", va="center", color=INK if r["up"] == r["ns"] else MUTED)
    ax.set_xticks([t for t in (0, 10, 20, 30) if lo_x <= t <= hi_x])
    ax.set_xlabel("bars: 95% CI over the 6 unseen scenes", fontsize=6.0, color=MUTED, labelpad=1.5)
    fig.add_artist(plt.Line2D([0.02 / W, (W - 0.02) / W], [(BOT - 0.005) / H] * 2, color="#444444", lw=0.6, alpha=0))
    save(fig, base)


if __name__ == "__main__":
    main()
