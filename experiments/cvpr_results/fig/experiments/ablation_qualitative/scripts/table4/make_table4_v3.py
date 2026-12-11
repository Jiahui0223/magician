"""EXP9 Table 4 V3 (T4-R1, 2026-11-14) -- RayForge conditioning ablation with ALIGNED information freshness.

Why V3: in V1/V2 the latent ray features came from h = encode(map) refreshed only every 10 steps (R10), while the 11 explicit channels were
rebuilt every step, so Latent-only saw a map up to 9 steps old. V3 re-encodes the latent at EVERY step / every evaluated state ("LR1";
t4r1_out_planner.py for the closed loop, t4r1_fixed.py for the fixed states; noise schedule and seed keys unchanged). Explicit-only does
not read h, so its V2 rows are reused (closed loop: 2 LR1 re-runs bitwise identical; fixed states: lr1 rows identical to main).
Rows: Latent only / Explicit only / Full, all LR1 (main block); reference block = the V2 R10 rows of Latent only and Full (Full R10 =
Table 1 main row V3-T0-D1). Columns: outdoor Dev-5 fixed states (495; Brier, fair ES, Regret, as V2) | Macarons++ All-14 closed loop
(AUC@20, AUC@100, Final; 70 episodes per row). Pre-registered reading rule (unchanged from V1): a difference needs |delta| >= 0.01 (closed
loop) and a 95 % CI excluding 0. Outdoor only (user decision; indoor VALSEL not re-run).
Outputs fig/table4/table4_v3.{csv,png,pdf,tex}, table4_v3_effects.csv, table4_v3_checks.csv. CPU only (seen2scene env)."""
import json
import os
import sys
import textwrap

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_table4_v2 as V2  # noqa: E402

CA, L, RD = V2.CA, V2.L, V2.RD
plt = RD.plt
OUT = V2.OUT
FW = V2.FW
MAG_TRAIN = ("dunnottar", "pisa", "bannerman", "redeemer", "pantheon", "fushimi", "liberty", "colosseum")
UNSEEN6 = [s for s in L.GROUPS["All-14"] if s not in MAG_TRAIN]
# (key, fixed-state arm, fixed-state group, closed-loop method id, display, block)
ROWS = [("L1", "T4L", "lr1", "V3-T0-LATENT-ONLY-D1-LR1", "Latent only", "main"),
        ("E1", "T4E", "lr1", "V3-T0-EXPLICIT-ONLY-D1", "Explicit only", "main"),
        ("F1", "T0", "lr1", "V3-T0-D1-LR1", "Explicit + Latent (Full)", "main"),
        ("L10", "T4L", "main", "V3-T0-LATENT-ONLY-D1", "Latent only", "ref"),
        ("F10", "T0", "main", "V3-T0-D1", "Explicit + Latent (Full)", "ref")]
FULL = "F1"
CL = ["AUC@20", "AUC@100", "Final"]
COLS = [("brier", "Brier", -1, "{:.4f}"), ("es", "fair-ES", -1, "{:.2f}"), ("regret", "Regret", -1, "{:.3f}"),
        ("AUC@20", "AUC@20", +1, "{:.3f}"), ("AUC@100", "AUC@100", +1, "{:.3f}"), ("Final", "Final", +1, "{:.3f}")]
NOTE = ("Main block: the latent ray features are re-encoded from the current map at every step, like the 11 explicit channels (aligned "
        "information freshness). Reference block: Table 4 V2 rows, latent re-encoded only every 10 steps (Full = Table 1 main row). "
        "Brier / fair ES / Regret: 495 outdoor Dev-5 fixed states (never used for training or checkpoint selection; identical states, candidates "
        "and noise for every row; planner D1, K = 4); Regret in percentage points of official coverage. AUC@20 / AUC@100 / Final: Macarons++ "
        "All-14 closed loop, 70 episodes per row. All generators share the training recipe (40K steps, seed 0); only the conditioning inputs differ.")


def fixed_states():
    """{group: {(tag, t): {arm: state}}} restricted to complete outdoor states."""
    out = {}
    CA.W = FW                                                            # the Table 4 fixed-state root (as make_table4_v2.main)
    for g in ("main", "lr1"):
        S = CA.load([g])
        keys = {}
        for (ck, tag, t), s in S.items():
            keys.setdefault((tag, t), {})[ck] = s
        out[g] = {k: v for k, v in keys.items() if all(a in v for a in ("T4L", "T4E", "T0")) and next(iter(v.values())).layer.startswith("outdoor")}
    return out


def main():
    FS = fixed_states()
    M = {g: {k: {ck: V2.state_metrics(v[ck]) for ck in v} for k, v in FS[g].items()} for g in FS}
    lay = {g: {k: next(iter(v.values())).layer for k, v in FS[g].items()} for g in FS}
    T = {mid: L.scene_table(L.load(mid), CL) for _, _, _, mid, _, _ in ROWS}
    vals, eff, checks = {}, [], []
    dev = {g: sorted(k for k in FS[g] if lay[g][k] == "outdoor_dev") for g in FS}
    for key, arm, g, mid, disp, blk in ROWS:
        v = {m: float(np.nanmean([M[g][k][arm][m] for k in dev[g]])) for m, _, _, _ in COLS[:3]}
        v.update({m: L.group_mean(T[mid], L.GROUPS["All-14"], m)[0] for m in CL})
        vals[key] = v
    # ---------------- effects: fixed states (per layer) and closed loop (All-14, Unseen-6, Train-6, Dev+Test-8)
    def fixed_contrast(layer, ga, a, gb, b, label):
        ks = sorted(k for k in FS[ga] if lay[ga][k] == layer and k in FS[gb])
        for m, _, _, _ in COLS[:3] + [("top1", "", 0, "")]:
            ok = [k for k in ks if np.isfinite(M[ga][k][a][m]) and np.isfinite(M[gb][k][b][m])]
            d = [M[ga][k][a][m] - M[gb][k][b][m] for k in ok]
            bt = CA.boot(d, [k[0] for k in ok])
            ci = bt.get("ci") or [np.nan, np.nan]
            base = float(np.mean([M[gb][k][b][m] for k in ok]))
            eff.append(["fixed", layer, label, m, bt["d"], ci[0], ci[1], "yes" if ci[0] > 0 or ci[1] < 0 else "no", bt["d"] / base * 100 if base else np.nan,
                        len(ok), f"{bt['wins']}/{bt['losses']} of {bt['clusters']} trajectories"])
    for layer in ("outdoor_dev", "outdoor_train"):
        for a, b in (("T4L", "T0"), ("T4E", "T0"), ("T4L", "T4E")):
            fixed_contrast(layer, "lr1", a, "lr1", b, f"aligned: {V2.NAME[a]} - {V2.NAME[b]}")
        for a in ("T4L", "T0"):
            fixed_contrast(layer, "lr1", a, "main", a, f"freshness: {V2.NAME[a]} every step - every 10 steps")
    groups = {"All-14": L.GROUPS["All-14"], "Unseen-6": UNSEEN6, "Train-6": L.GROUPS["Train-6"], "Dev+Test-8": L.GROUPS["Dev+Test-8"]}
    rid = {r[0]: r for r in ROWS}
    for gname, sc in groups.items():
        for a, b, lab in (("L1", "F1", "aligned: Latent only - Full"), ("E1", "F1", "aligned: Explicit only - Full"), ("L1", "E1", "aligned: Latent only - Explicit only"),
                          ("L10", "L1", "reference: Latent only every 10 steps - every step"), ("F10", "F1", "reference: Full every 10 steps - every step"),
                          ("L10", "E1", "V2 contrast: Latent only (every 10 steps) - Explicit only")):
            for m in CL:
                d, lo, hi, n, w, l_ = L.paired(T[rid[a][3]], T[rid[b][3]], sc, m)
                sig = (lo > 0 or hi < 0)
                eff.append(["closed_loop", gname, lab, m, d, lo, hi, "yes" if sig else "no", np.nan, n, f"{w}/{l_} scenes",
                            ] + [])
                eff[-1].append("difference" if sig and abs(d) >= 0.01 else "no difference (rule |d| >= 0.01 and CI excludes 0)")
    for e in eff:
        if len(e) == 11:
            e.append("difference" if e[7] == "yes" else "no difference")
    # ---------------- checks
    E = L.EPI
    n = {mid: len([f for f in os.listdir(os.path.join(E, mid)) if f.endswith(".json")]) for mid in ("V3-T0-LATENT-ONLY-D1-LR1", "V3-T0-D1-LR1")}
    checks.append(["closed loop", "LR1 episodes", "70 records per LR1 arm (official replay bitwise, canonical import)", "PASS" if all(v == 70 for v in n.values()) else "FAIL", json.dumps(n)])
    reuse = []
    for s, k in (("liberty", 0), ("eiffel", 2)):
        a = json.load(open(os.path.join(E, "V3-T0-EXPLICIT-ONLY-D1-LR1", f"{s}_s{k}.json")))
        b = json.load(open(os.path.join(E, "V3-T0-EXPLICIT-ONLY-D1", f"{s}_s{k}.json")))
        reuse.append(a["executed_keys"] == b["executed_keys"] and a["coverage_official"] == b["coverage_official"])
    checks.append(["closed loop", "Explicit-only reuse", "2 LR1 re-runs == V2 records (actions and official curve bitwise)", "PASS" if all(reuse) else "FAIL", str(reuse)])
    enc = {}
    for mid in ("V3-T0-LATENT-ONLY-D1-LR1", "V3-T0-D1-LR1"):
        cnt = []
        for f in sorted(os.listdir(os.path.join(E, mid))):
            r = json.load(open(os.path.join(E, mid, f)))
            p = os.path.join(L.REPO, "work_dirs", "cvpr_results", "table1", "g3", "closed_loop", "outdoor", mid, "V2M", "planner_logs", f"pl_V2M_{r['scene']}_s{r['start']}_r0.stderr")
            txt = open(p).read()
            nh = r.get("n_hover") or 0
            cnt.append(txt.count("T4R1_ENCODE") + nh == 100)
        enc[mid] = f"{sum(cnt)}/{len(cnt)}"
    checks.append(["closed loop", "per-step encoding", "planner log: one T4R1_ENCODE per scored step (encodes + hover steps == 100)", "PASS" if all(v == "70/70" for v in enc.values()) else "FAIL", json.dumps(enc)])
    same0, sameE, ndiff = True, True, 0
    for k, v in FS["lr1"].items():
        if k not in FS["main"]:
            continue
        for ck in ("T4L", "T4E", "T0"):
            a, b = v[ck].r, FS["main"][k][ck].r
            eq = json.dumps(a.get("score"), default=float) == json.dumps(b.get("score"), default=float)
            if k[1] % 10 == 0 and not eq:
                same0 = False
            if ck == "T4E" and not eq:
                sameE = False
            if ck != "T4E" and k[1] % 10 != 0 and not eq:
                ndiff += 1
    checks.append(["fixed states", "refresh-step regression", "states with t % 10 == 0: lr1 scores == main scores for all three arms", "PASS" if same0 else "FAIL", ""])
    checks.append(["fixed states", "Explicit-only invariance", "Explicit-only lr1 scores == main scores at every state", "PASS" if sameE else "FAIL", ""])
    checks.append(["fixed states", "coverage", "outdoor states per layer (Dev-5 495, Train 260) in lr1",
                   "PASS" if len(dev["lr1"]) == 495 and sum(1 for k in FS["lr1"] if lay["lr1"][k] == "outdoor_train") == 260 else "FAIL",
                   f"dev {len(dev['lr1'])}, train {sum(1 for k in FS['lr1'] if lay['lr1'][k] == 'outdoor_train')}, changed rows (t % 10 == 5, latent arms) {ndiff}"])
    # ---------------- write
    L.write_csv(os.path.join(OUT, "table4_v3.csv"), ["row", "block", "conditioning", "method_id_closed_loop", "fixed_state_group"] + [c[0] for c in COLS],
                [[k, blk, disp, mid, g] + [vals[k][c[0]] for c in COLS] for k, _, g, mid, disp, blk in ROWS])
    L.write_csv(os.path.join(OUT, "table4_v3_effects.csv"), ["kind", "layer_or_scene_group", "contrast", "metric", "mean_diff", "ci95_lo", "ci95_hi", "ci_excludes_0",
                                                             "relative_change_pct", "n_pairs", "wins_losses", "reading"], eff)
    L.write_csv(os.path.join(OUT, "table4_v3_checks.csv"), ["kind", "item", "description", "result", "detail"], checks)
    RD.save(draw(vals), os.path.join(OUT, "table4_v3"))
    open(os.path.join(OUT, "table4_v3.tex"), "w").write(tex(vals))
    return vals, eff, checks


def best(vals):
    out = {}
    for m, _, sgn, f in COLS:
        v = {k: float(f.format(vals[k][m])) for k, *_ in ROWS if k in ("L1", "E1", "F1")}
        tgt = max(v.values()) if sgn > 0 else min(v.values())
        out[m] = {k for k, x in v.items() if x == tgt}
    return out


def draw(vals, width=3.45, fs=6.9):
    bst = best(vals)
    wn = 1.02
    cw = (width - 0.06 - wn) / len(COLS)
    xs = [0.03 + wn + i * cw for i in range(len(COLS))]
    xr, rh = xs[-1] + cw, 0.165
    notes = textwrap.wrap(NOTE, width=104)
    H = rh * (len(ROWS) + 3.0) + 0.095 * len(notes) + 0.1
    fig = plt.figure(figsize=(width, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, width); ax.set_ylim(0, H); ax.axis("off")
    y = H - 0.04
    ax.plot([0.03, xr], [y, y], color="k", lw=0.9)
    yg = y - rh * 0.45
    ax.text((xs[0] + xs[2] + cw) / 2, yg, "Fixed states (Dev-5)", fontsize=fs - 1.2, ha="center", va="center", style="italic")
    ax.text((xs[3] + xs[5] + cw) / 2, yg, "Closed loop (All-14)", fontsize=fs - 1.2, ha="center", va="center", style="italic")
    ax.plot([xs[0] + 0.03, xs[2] + cw - 0.03], [yg - rh * 0.35] * 2, color="k", lw=0.45)
    ax.plot([xs[3] + 0.03, xs[5] + cw - 0.03], [yg - rh * 0.35] * 2, color="k", lw=0.45)
    yh = yg - rh * 0.8
    ax.text(0.05, yh, "Conditioning", fontsize=fs - 0.6, ha="left", va="center")
    for i, (_, n, sgn, _) in enumerate(COLS):
        ax.text(xs[i] + cw / 2, yh, n + ("↑" if sgn > 0 else "↓"), fontsize=fs - 1.6, ha="center", va="center")
    y = yh - rh * 0.55
    ax.plot([0.03, xr], [y, y], color="k", lw=0.5)
    for key, _, _, _, disp, blk in ROWS:
        if key == "L10":
            ax.plot([0.03, xr], [y, y], color="k", lw=0.5)
            ax.text(0.05, y - rh * 0.5, "Reference: latent re-encoded every 10 steps (V2)", fontsize=fs - 1.6, ha="left", va="center", style="italic", color="#555555")
            y -= rh
        yc = y - rh * 0.5
        ref = blk == "ref"
        if key == FULL:
            ax.add_patch(plt.Rectangle((0.03, y - rh * 0.97), xr - 0.03, rh * 0.94, facecolor="#E6E6E6", edgecolor="none", zorder=0))
        ax.text(0.05 + (0.06 if ref else 0), yc, disp, fontsize=fs - 0.5, ha="left", va="center", color="#666666" if ref else "k")
        for i, (m, _, _, f) in enumerate(COLS):
            bold = (not ref) and key in bst[m]
            ax.text(xs[i] + cw / 2, yc, f.format(vals[key][m]), fontsize=fs - 0.2, ha="center", va="center", fontweight="bold" if bold else "normal",
                    color="#666666" if ref else "k")
        y -= rh
    ax.plot([0.03, xr], [y, y], color="k", lw=0.9)
    y -= 0.03
    for t in notes:
        y -= 0.095
        ax.text(0.03, y, t, fontsize=fs - 2.2, va="center", ha="left", color="#333333")
    return fig


def tex(vals):
    bst = best(vals)
    L_ = [r"% Table 4 V3 (RayForge conditioning, aligned latent refresh), generated by experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4/make_table4_v3.py -- do not edit by hand",
          r"% needs \usepackage{booktabs} and \usepackage{xcolor,colortbl}", r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.6pt}",
          r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
          r" & \multicolumn{3}{c}{\textit{Fixed states (Dev-5)}} & \multicolumn{3}{c}{\textit{Closed loop (All-14)}} \\", r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
          r"Conditioning & Brier$\downarrow$ & fair-ES$\downarrow$ & Regret$\downarrow$ & AUC@20$\uparrow$ & AUC@100$\uparrow$ & Final$\uparrow$ \\", r"\midrule"]
    for key, _, _, _, disp, blk in ROWS:
        if key == "L10":
            L_ += [r"\midrule", r"\multicolumn{7}{@{}l}{\textit{Reference: latent re-encoded every 10 steps}} \\"]
        cells = []
        for m, _, _, f in COLS:
            v = f.format(vals[key][m])
            cells.append(r"\textbf{" + v + "}" if blk == "main" and key in bst[m] else (r"\textcolor{gray}{" + v + "}" if blk == "ref" else v))
        name = disp if blk == "main" else r"\quad\textcolor{gray}{" + disp + "}"
        L_.append((r"\rowcolor{gray!15} " if key == FULL else "") + " & ".join([name] + cells) + r" \\")
    L_ += [r"\bottomrule", r"\end{tabular}",
           r"\caption{RayForge conditioning ablation with aligned information freshness: in the main block the latent ray features are re-encoded from the current map at "
           r"every step, like the explicit geometry channels. Brier and fair energy score (fair-ES, arc-length voxels) measure the predicted first hits on labelled unknown rays; "
           r"Regret is the official one-step coverage gain of the best candidate minus that of the planner's choice (percentage points); 495 fixed states on the five Dev scenes, "
           r"identical states, candidates and noise for every row, CDGR planner ($K{=}4$). AUC@20, AUC@100 and Final: Macarons++ All-14 closed loop (70 episodes per row). "
           r"Reference rows: latent re-encoded only every 10 steps (the earlier protocol; Full = main result). All generators share the training recipe (40K steps, seed 0).}",
           r"\label{tab:ablation_rayforge}", r"\end{table}"]
    return "\n".join(L_) + "\n"


if __name__ == "__main__":
    vals, eff, checks = main()
    for c in checks:
        print(f"[{c[3]}] {c[0]} / {c[1]}: {c[4][:160]}")
    for key, _, _, _, disp, blk in ROWS:
        print(f"  {blk:4s} {disp:26s} " + "  ".join(f"{m} {vals[key][m]:.4f}" for m, *_ in COLS))
