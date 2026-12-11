"""CVPR Table 1, paper layout v3 (CPU): one wide table with two symmetric dataset blocks side by side (layout chosen by the user 2026-11-11).

           | Outdoor · 100 steps (Macarons++, MAGICIAN benchmark)       | Indoor · 150 steps (MP3D, EXP7 MP3D-150)
    Method | AUC@20 AUC@50 AUC@100 Cov@20 Cov@50 Final@100              | AUC@20 AUC@50 AUC@150 Cov@20 Cov@50 Final@150

Rows = the Table 1 method list (cvpr_lib.TABLE1). A (method, dataset) cell block is filled only when that method is COMPLETE on that
dataset (outdoor: 70/70 episodes = 14 scenes x 5 official starts; indoor: 22/22 levels = 44/44 episodes); otherwise it is drawn as a
grey dash and listed as PENDING in the CSVs (nothing imputed, no paper-reported numbers). Best bold / second best underlined per
column among the filled cells, after rounding to 3 decimals. No Delta row / gain annotations (user decision 2026-11-10); the paired
differences with CIs are collected in table1_v3_paired.csv.

Inputs (all generated files, never typed by hand):
  outdoor  fig/table1/table1_all14_full.csv, fig/table1/table1_paired_ours_minus_baseline.csv   (make_tables.py, from manifest/episodes.csv)
  indoor   fig/experiments/mp3d_uav/results/mp3d150_summary.csv (split ALL-22), fig/experiments/mp3d_uav/results/mp3d150_paired.csv,
           fig/experiments/mp3d_uav/results/mp3d150_episodes.csv                                                   (fig/experiments/mp3d_uav/scripts/make_mp3d150_report.py)
Outputs: fig/table1/table1_v3.{pdf,png,tex,csv}, table1_v3_long.csv, table1_v3_paired.csv, README.md.
PDF / PNG drawn with matplotlib (STIX, vector, embedded TrueType; no LaTeX on the cluster); the .tex is booktabs (table*)."""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cvpr_lib as L  # noqa: E402
import render as RD  # noqa: E402

plt = RD.plt
OUT = os.path.join(L.FIG, "table1")
EXP7 = os.path.join(L.CV, "fig", "experiments", "mp3d_uav", "results")
IN_ID = {"RANDOM": "RANDOM", "MAG-B": "MAG-B", "V3-T0-D1": "OURS"}          # Table 1 id -> EXP7 MP3D-150 id (others: not run indoors)
NAMES = {"RANDOM": "Random Walk$^{\\dagger}$", "SCONE": "SCONE", "MACARONS": "MACARONS$^{\\dagger}$", "FISHERRF": "FisherRF", "MAG-B": "MAGICIAN", "V3-T0-D1": "Ours"}
# dataset blocks: key, display, tex display, [(group, column header, metric key in the source CSV)]; 6 columns each (symmetric)
DS = [("out", "Outdoor · 100 steps", r"Outdoor $\cdot$ 100 steps",
       [("AUC", "AUC@20", "AUC@20"), ("AUC", "AUC@50", "AUC@50"), ("AUC", "AUC@100", "AUC@100"),
        ("Coverage", "Cov@20", "Cov@20"), ("Coverage", "Cov@50", "Cov@50"), ("Coverage", "Final@100", "Final")]),
      ("in", "Indoor · 150 steps", r"Indoor $\cdot$ 150 steps",
       [("AUC", "AUC@20", "AUC@20"), ("AUC", "AUC@50", "AUC@50"), ("AUC", "AUC@150", "AUC@150"),
        ("Coverage", "Cov@20", "Cov@20"), ("Coverage", "Cov@50", "Cov@50"), ("Coverage", "Final@150", "Final")])]
DS_LONG = {"out": "Macarons++ All-14 (MAGICIAN benchmark)", "in": "MP3D-150 ALL-22 (EXP7)"}
NOTES = ["Outdoor: Macarons++ (MAGICIAN benchmark), 14 scenes $\\times$ 5 official starts, official coverage, scene-equal mean.",
         "Indoor: MP3D, 22 val levels $\\times$ 2 starts, level-scale surface coverage, level-equal mean. Final@T = coverage after T steps.",
         "All metrics: higher is better. Budgets and evaluators differ, so values are not comparable across blocks. Bold: best; underline: second best.",
         "$\\dagger$ adapted under the same frozen protocol. – not evaluated yet."]


def rd(p):
    return list(csv.DictReader(open(p)))


def load():
    """-> cells {(method, ds): {metric: float}} for COMPLETE blocks only; status {(method, ds): (status, done, expected, unit)}."""
    cells, status = {}, {}
    out = {r["method_id"]: r for r in rd(os.path.join(OUT, "table1_all14_full.csv"))}
    for m in L.TABLE1:
        r = out[m]
        status[(m, "out")] = (r["status"], r["n_completed"], r["n_expected"], "episodes")
        if r["status"] == "COMPLETE":
            assert int(r["n_completed"]) == int(r["n_expected"]) == 70 and int(r["n_scenes_complete"]) == 14, m
            cells[(m, "out")] = {k: float(r[k]) for _, _, k in DS[0][3]}
            assert abs(float(r["Final"]) - float(r["Cov@100"])) < 1e-12, m             # Final = C[100]
    ind = {r["method"]: r for r in rd(os.path.join(EXP7, "mp3d150_summary.csv")) if r["split"] == "ALL-22"}
    n_ep = {}
    for r in rd(os.path.join(EXP7, "mp3d150_episodes.csv")):
        n_ep[r["method"]] = n_ep.get(r["method"], 0) + (r["valid"] == "1")
    for m in L.TABLE1:
        r = ind.get(IN_ID.get(m))
        if r is None:
            status[(m, "in")] = ("PENDING" if m not in L.BLOCKED else "BLOCKED", "0", "44", "episodes")
            continue
        ok = r["status"] == "COMPLETE" and int(r["levels_complete"]) == int(r["levels_total"]) == 22 and n_ep[IN_ID[m]] == 44
        status[(m, "in")] = ("COMPLETE" if ok else r["status"], str(n_ep[IN_ID[m]]), "44", "episodes")
        if ok:
            cells[(m, "in")] = {k: float(r[k]) for _, _, k in DS[1][3]}
    return cells, status


def ranks(cells):
    """{(ds, metric): (best set, second set)} among the filled cells, compared after rounding to 3 decimals."""
    rk = {}
    for ds, _, _, cols in DS:
        have = [m for m in L.TABLE1 if (m, ds) in cells]
        for _, _, k in cols:
            v = sorted({round(cells[(m, ds)][k], 3) for m in have}, reverse=True)
            rk[(ds, k)] = ({m for m in have if round(cells[(m, ds)][k], 3) == v[0]},
                           {m for m in have if len(v) > 1 and round(cells[(m, ds)][k], 3) == v[1]})
    return rk


def draw(cells, width=7.0, fs=7.6):
    rk = ranks(cells)
    ncol = sum(len(c) for *_, c in DS)
    wm, gap = 0.86, 0.16                                                  # method column, gap between the two dataset blocks
    cw = (width - 0.06 - wm - gap) / ncol
    xs, x = [], 0.03 + wm                                                 # left edge of every numeric column
    for bi, (_, _, _, cols) in enumerate(DS):
        if bi:
            x += gap
        for _ in cols:
            xs.append(x)
            x += cw
    xr = x
    rh = 0.158
    nrow = len(L.TABLE1)
    H = rh * (nrow + 2.7) + 0.13 * len(NOTES) + 0.2
    fig = plt.figure(figsize=(width, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, width); ax.set_ylim(0, H); ax.axis("off")
    y = H - 0.05
    ax.plot([0.03, xr], [y, y], color="k", lw=0.9)                                                      # top rule
    yd = y - rh * 0.6                                                                                   # block header
    ys = yd - rh * 1.0                                                                                  # column header
    ax.text(0.06, ys, "Method", fontsize=fs, va="center", ha="left")
    j = 0
    for _, disp, _, cols in DS:
        a, b = j, j + len(cols) - 1
        ax.text((xs[a] + xs[b] + cw) / 2, yd, disp, fontsize=fs + 0.3, ha="center", va="center", fontweight="bold")
        ax.plot([xs[a] + 0.03, xs[b] + cw - 0.03], [yd - rh * 0.45] * 2, color="k", lw=0.45)          # cmidrule under the block
        for i, c in enumerate(cols):
            ax.text(xs[j + i] + cw / 2, ys, c[1], fontsize=fs - 0.5, ha="center", va="center")
        j += len(cols)
    y = ys - rh * 0.55
    ax.plot([0.03, xr], [y, y], color="k", lw=0.5)                                                      # mid rule
    y -= rh * 0.12
    under = []
    for m in L.TABLE1:
        if m == "V3-T0-D1":
            y -= rh * 0.08
            ax.plot([0.03, xr], [y, y], color="k", lw=0.35)
            y -= rh * 0.12
        yc = y - rh * 0.5
        y -= rh
        anyc = any((m, ds) in cells for ds, *_ in DS)
        ax.text(0.06, yc, NAMES[m], fontsize=fs, va="center", ha="left", color="k" if anyc else "#9A9A9A", fontweight="bold" if m == "V3-T0-D1" else "normal")
        j = 0
        for ds, _, _, cols in DS:
            for _, _, k in cols:
                xc = xs[j] + cw / 2
                j += 1
                if (m, ds) not in cells:
                    ax.text(xc, yc, "–", fontsize=fs, ha="center", va="center", color="#9A9A9A")
                    continue
                best, second = rk[(ds, k)]
                t = ax.text(xc, yc, f"{cells[(m, ds)][k]:.3f}", fontsize=fs, ha="center", va="center", fontweight="bold" if m in best else "normal")
                if m in second:
                    under.append(t)
    y -= rh * 0.1
    ax.plot([0.03, xr], [y, y], color="k", lw=0.9)                                                      # bottom rule
    fig.canvas.draw()
    inv = ax.transData.inverted()
    for t in under:
        bb = t.get_window_extent(fig.canvas.get_renderer())
        (a, b_), (c, _) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y0)])
        ax.plot([a, c], [b_ - 0.008, b_ - 0.008], color="k", lw=0.5)
    y -= 0.04
    for n in NOTES:
        y -= 0.13
        ax.text(0.03, y, n, fontsize=fs - 1.6, va="center", ha="left", color="#333333")
    return fig


def tex(cells):
    rk = ranks(cells)
    n_out, n_in = len(DS[0][3]), len(DS[1][3])
    i0 = 2 + n_out + 1                                                                      # column 1 = Method; +1: empty spacer column between the blocks
    tot = 1 + n_out + 1 + n_in
    L_ = [r"% Table 1 (paper layout v3: outdoor Macarons++ + indoor MP3D, symmetric 6 + 6 columns), generated by experiments/cvpr_results/fig/scripts/make_table1_v3.py -- do not edit by hand",
          r"% needs \usepackage{booktabs} and \usepackage{xcolor} (grey cells)", r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
          r"\begin{tabular}{@{}l" + "c" * n_out + "@{\\hspace{6pt}}c@{\\hspace{6pt}}" + "c" * n_in + "@{}}", r"\toprule",
          rf" & \multicolumn{{{n_out}}}{{c}}{{\textbf{{{DS[0][2]}}}}} & & \multicolumn{{{n_in}}}{{c}}{{\textbf{{{DS[1][2]}}}}} \\",
          rf"\cmidrule(lr){{2-{1 + n_out}}} \cmidrule(lr){{{i0}-{i0 + n_in - 1}}}",
          "Method & " + " & ".join(c[1] for c in DS[0][3]) + " & & " + " & ".join(c[1] for c in DS[1][3]) + r" \\", r"\midrule"]
    for m in L.TABLE1:
        if m == "V3-T0-D1":
            L_.append(r"\midrule")
        anyc = any((m, ds) in cells for ds, *_ in DS)
        row = [(r"\textbf{Ours}" if m == "V3-T0-D1" else NAMES[m]) if anyc else r"\textcolor{gray}{" + NAMES[m] + "}"]
        for bi, (ds, _, _, cols) in enumerate(DS):
            if bi:
                row.append("")
            for _, _, k in cols:
                if (m, ds) not in cells:
                    row.append(r"\textcolor{gray}{--}")
                    continue
                v = f"{cells[(m, ds)][k]:.3f}"
                best, second = rk[(ds, k)]
                row.append(r"\textbf{" + v + "}" if m in best else (r"\underline{" + v + "}" if m in second else v))
        assert len(row) == tot
        L_.append(" & ".join(row) + r" \\")
    L_ += [r"\bottomrule", r"\end{tabular}",
           r"\caption{Active reconstruction. \textbf{Outdoor}: Macarons++ (MAGICIAN benchmark), 14 scenes $\times$ 5 official start poses, 100 steps, official coverage, "
           r"scene-equal means. \textbf{Indoor}: MP3D, 22 validation levels $\times$ 2 start poses, 150 steps, level-scale surface coverage, level-equal means. "
           r"Final@$T$: coverage after $T$ steps. All metrics: higher is better. Budgets and evaluators differ between the two blocks, so values are not comparable across blocks. "
           r"Bold: best; underline: second best. $^{\dagger}$Adapted under the same frozen protocol. --: not evaluated yet.}", r"\label{tab:main}", r"\end{table*}"]
    return "\n".join(L_) + "\n"


def paired_rows():
    """Ours - baseline paired differences, both datasets, from the generated paired CSVs (outdoor unit = scene, indoor unit = level)."""
    rows = []
    for r in rd(os.path.join(OUT, "table1_paired_ours_minus_baseline.csv")):
        if r["method_a"] == "V3-T0-D1" and r["group"] == "All-14":
            rows.append([DS_LONG["out"], L.METHODS[r["method_b"]]["display"], "Final@100" if r["metric"] == "Final" else r["metric"], f"{float(r['mean_diff']):+.4f}", f"{float(r['ci95_lo']):+.4f}",
                         f"{float(r['ci95_hi']):+.4f}", "scene", r["n_scenes"], r["scene_wins"], r["scene_losses"]])
    inv = {v: k for k, v in IN_ID.items()}
    for r in rd(os.path.join(EXP7, "mp3d150_paired.csv")):
        if r["split"] != "ALL-22" or r["A"] != "OURS" or r["B"] not in inv:
            continue
        for _, lab, k in DS[1][3]:
            rows.append([DS_LONG["in"], L.METHODS[inv[r["B"]]]["display"], lab, f"{float(r['d_' + k]):+.4f}", f"{float(r['ci_lo_' + k]):+.4f}", f"{float(r['ci_hi_' + k]):+.4f}",
                         "level", r["levels"], r["wins_" + k], ""])
    return rows


def readme(cells, status):
    def st(m, ds):
        s, d, e, u = status[(m, ds)]
        return f"{s} {d}/{e}" if s == "COMPLETE" else s
    hdr = ["方法"] + [f"室外 {c[1]}" for c in DS[0][3]] + [f"室内 {c[1]}" for c in DS[1][3]]
    md = ["# Table 1（v3：Outdoor · 100 steps + Indoor · 150 steps，左右对称各 6 列）", "",
          "由 `scripts/make_table1_v3.py` 生成，勿手改。数值全部读自生成的 CSV（室外 `table1_all14_full.csv`，室内 `fig/experiments/mp3d_uav/results/mp3d150_summary.csv` 的 ALL-22），没有任何手填或论文报告值。", "",
          "## 当前论文用 Table 1", "", "`table1_v3.{pdf,png,tex,csv}`（`table*`，双栏宽）。版式（2026-11-11 用户选定）：两块各 6 列 AUC@20 / AUC@50 / AUC@T / Cov@20 / Cov@50 / Final@T，室外 T = 100，室内 T = 150。"
          "`table1_v2.*` / `table1.*` 是只含室外的旧版本，保留不删。", "",
          "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for m in L.TABLE1:
        r = [L.METHODS[m]["display"]]
        for ds, _, _, cols in DS:
            r += [f"{cells[(m, ds)][k]:.3f}" if (m, ds) in cells else "—" for _, _, k in cols]
        md.append("| " + " | ".join(r) + " |")
    md += ["", "## 每个单元块的状态", "", "| 方法 | Macarons++ 室外（episode） | MP3D 室内（episode） |", "|---|---|---|"]
    md += [f"| {L.METHODS[m]['display']} | {st(m, 'out')} | {st(m, 'in')} |" for m in L.TABLE1]
    md += ["", "## 口径", "",
           "- **Macarons++（室外，MAGICIAN benchmark）**：14 场景 × 5 官方起点 × 100 步，MAGICIAN 官方覆盖，场景等权；Final = Cov@100。",
           "- **MP3D（室内，EXP7 MP3D-150）**：22 个 val 楼层 × 2 起点 × 150 步，T0.12 相机网格，楼层尺度表面覆盖 C_obs（固定 30 万 GT 点），先层内两起点平均再层间等权；Final = Cov@150。"
           "150 步是本研究自定的短预算，不是 MAGICIAN 论文 MP3D 的 5,000 步设置。",
           "- 两块的预算、相机网格、评价器都不同，**不能跨块比较**。粗体 / 下划线按每一列在已有数值内排名（四舍五入到 3 位后比较）。",
           "- † adapted：在同一冻结模拟器 / 起点 / 合法动作 / 评价器下由我们的运行器运行，不是原作者的测试脚本。",
           "- 灰色 “–”：该方法在该数据集上还没跑（SCONE、FisherRF 两块都没有；MACARONS 室内没有）。补跑后重跑本脚本即可自动填入。",
           "- 室内 ALL-22 含 VALSEL-10（6 个房屋曾用于 V3-T0 训练时的验证监控，checkpoint 固定 40K、未据此挑选）；完全留出的 HO-12 等划分见 `fig/experiments/mp3d_uav/results/mp3d150_summary.csv`。",
           "- 室内 MAGICIAN 用官方权重 `trained_macarons.pth`，未在 MP3D 上训练；Ours（V3-T0）用 61 个 MP3D train 房屋训练。",
           "- 规划深度消融（室内 V3-T0 + H0 一步 DistP1）不放主表；室外对应消融见 Table 3（`fig/table3`）。两者的一步打分不同（室内 DistP1，室外 value_cov 均值）。", "",
           "## 文件", "",
           "| 文件 | 内容 |", "|---|---|",
           "| `table1_v3.pdf` / `.png` | 渲染好的表（matplotlib，STIX 字体，矢量） |",
           "| `table1_v3.tex` | booktabs `table*`，需要 `booktabs` + `xcolor` |",
           "| `table1_v3.csv` | 宽表（3 位小数）+ 每块状态 |",
           "| `table1_v3_long.csv` | 长表（全精度）：方法 × 数据集 × 指标 |",
           "| `table1_v3_paired.csv` | Ours − 基线 配对差 + 95% CI（室外按场景、室内按楼层 bootstrap 10,000 次，seed 0）；室外现成文件只有 AUC@20/50/100、Cov@20、Final@100 五项（缺 Cov@50） |", "",
           "室内另有 AUC@100、Cov@100 等更多列，在 `fig/experiments/mp3d_uav/results/mp3d150_summary.csv`，主表为保持对称不放。", "",
           "重新生成：`/bsuscratch/jiahuizhang/envs/seen2scene/bin/python experiments/cvpr_results/fig/scripts/make_table1_v3.py`（CPU，几秒；已加入 `scripts/run_all.sh`）。"]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    cells, status = load()
    RD.save(draw(cells), os.path.join(OUT, "table1_v3"))
    open(os.path.join(OUT, "table1_v3.tex"), "w").write(tex(cells))
    head = ["Method", "status_outdoor_Macarons++", "status_indoor_MP3D"] + [f"Outdoor {c[1]}" for c in DS[0][3]] + [f"Indoor {c[1]}" for c in DS[1][3]]
    rows = []
    for m in L.TABLE1:
        r = [L.METHODS[m]["display"]] + [f"{status[(m, ds)][0]} {status[(m, ds)][1]}/{status[(m, ds)][2]}" for ds, *_ in DS]
        for ds, _, _, cols in DS:
            r += [f"{cells[(m, ds)][k]:.3f}" if (m, ds) in cells else "" for _, _, k in cols]
        rows.append(r)
    L.write_csv(os.path.join(OUT, "table1_v3.csv"), head, rows)
    long = []
    for m in L.TABLE1:
        for ds, _, _, cols in DS:
            s = status[(m, ds)]
            for _, lab, k in cols:
                long.append([m, L.METHODS[m]["display"], DS_LONG[ds], s[0], f"{s[1]}/{s[2]}", lab, repr(cells[(m, ds)][k]) if (m, ds) in cells else ""])
    L.write_csv(os.path.join(OUT, "table1_v3_long.csv"), ["method_id", "method", "dataset", "status", "episodes", "metric", "value"], long)
    L.write_csv(os.path.join(OUT, "table1_v3_paired.csv"),
                ["dataset", "baseline", "metric", "ours_minus_baseline", "ci95_lo", "ci95_hi", "bootstrap_unit", "n_units", "ours_wins", "ours_losses"], paired_rows())
    open(os.path.join(OUT, "README.md"), "w").write(readme(cells, status))
    print("table1_v3 written:", sorted(f"{m}/{ds}" for m, ds in cells))
