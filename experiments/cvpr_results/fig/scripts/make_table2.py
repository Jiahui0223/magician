"""CVPR Table 2 -- computational efficiency, outdoor Macarons++ All-14 (user decisions 2026-11-11: All-14, outdoor only, show where we
lose as well; replaces the former T0-held-out Table 2). CPU; every number is read from the EXP8-R2 analysis outputs
(experiments/cvpr_results/fig/experiments/efficiency/exp8_r2/tables/*, written by r2_analyze.py from exclusive-GPU replays) and from the EXP8
parameter count (efficiency/tables/model_params.json); nothing is typed by hand.

Layout (transposed, one row per quantity, so that wins AND losses are visible): Metric | MAGICIAN | Ours | Better (ratio).
  A. End-to-end, per exploration step: plan latency median / P95 and online cycle (identical states: both planners replay our 14
     trajectories, t = 10..99), coverage gain per compute-minute and compute to 80 % coverage (each method's own 14 episodes).
  B. Where the time goes: fixed per-step cost, candidate views scored per step, single-view costs (micro-benchmark, batch 1,
     12 real states, median of state medians).
  C. Resources: peak GPU memory, parameters used at inference.
Outputs: fig/table2/table2.{pdf,png,tex,csv}, fig/table2/table2_values.json, fig/table2/README.md."""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cvpr_lib as L  # noqa: E402
import render as RD  # noqa: E402

plt = RD.plt
EFF = os.path.join(L.CV, "fig", "experiments", "efficiency")
T = os.path.join(EFF, "exp8_r2", "tables")
OUT = os.path.join(L.FIG, "table2")


def rd(name, env="out"):
    return [r for r in csv.DictReader(open(os.path.join(T, name))) if r.get("env", env) == env]


def values():
    lat = {r["set"]: r for r in rd("D_latency_by_set.csv")}
    P, Q = lat["P"], lat["Q"]
    assert int(P["units_done"]) == int(Q["units_done"]) == 14, "outdoor replays incomplete"
    ec = {r["method"]: r for r in rd("E_cov_summary.csv")}
    thr = json.load(open(os.path.join(T, "F_main_threshold.json")))["out"]
    tt = {r["method"]: r for r in rd("F_time_to_target_summary.csv") if abs(float(r["threshold"]) - thr) < 1e-9}
    mic = {(r["method"], r["item"]): r for r in rd("C_micro_summary.csv")}
    hr = {r["field"]: float(r["mean"]) for r in rd("H_rayscout_components.csv")}
    hm = {r["field"]: float(r["mean"]) for r in rd("H_magician_components.csv")}
    par = json.load(open(os.path.join(EFF, "tables", "model_params.json")))
    pj = json.load(open(os.path.join(T, "D_paired_same_state.json")))["out"]
    f = float
    v = {
        "plan_med": (f(Q["decision_median_s"]), f(P["decision_median_s"])),
        "plan_p95": (f(Q["decision_p95_s"]), f(P["decision_p95_s"])),
        "cycle_med": (f(Q["cycle_median_s"]), f(P["cycle_median_s"])),
        "ecov": (f(ec["MAGICIAN"]["E_cov_pp_per_min_mean"]), f(ec["RAYSCOUT"]["E_cov_pp_per_min_mean"])),
        "ttt": (f(tt["MAGICIAN"]["time_median_s_censored_at_budget"]), f(tt["RAYSCOUT"]["time_median_s_censored_at_budget"])),
        "fixed": (hm["occupancy"] + hm["novelty"], hr["geometry"] + hr["geoanchor_refresh"]),
        "views": (hm["evaluated_views"], f(P["evaluated_views_per_step_mean"])),
        "gain_only": (f(mic[("MAGICIAN", "gain_only_prebuilt")]["median_of_state_medians_ms"]),
                      f(mic[("RAYSCOUT", "gain_only_k4")]["median_of_state_medians_ms"]), f(mic[("RAYSCOUT", "gain_only_k1")]["median_of_state_medians_ms"])),
        "full_view": (f(mic[("MAGICIAN", "candidate_full")]["median_of_state_medians_ms"]),
                      f(mic[("RAYSCOUT", "pred_gain_k4")]["median_of_state_medians_ms"]), f(mic[("RAYSCOUT", "pred_gain_k1")]["median_of_state_medians_ms"])),
        "mem": (f(Q["peak_mem_gb_median"]), f(P["peak_mem_gb_median"]), f(Q["peak_mem_gb_max"]), f(P["peak_mem_gb_max"])),
        "params": (par["MAGICIAN"]["children"]["scone"] / 1e6, par["RAYSCOUT_V3-T0"]["used_at_inference"] / 1e6),
    }
    side = {"threshold": thr, "ecov_ci": {m: (f(ec[m]["ci95_lo"]), f(ec[m]["ci95_hi"])) for m in ("MAGICIAN", "RAYSCOUT")},
            "ecov_paired": ec["RAYSCOUT − MAGICIAN (paired units)"], "ttt_success": {m: f(tt[m]["success_rate"]) for m in ("MAGICIAN", "RAYSCOUT")},
            "paired_states": pj, "n_states": int(P["n_decisions"]), "micro_states": int(mic[("RAYSCOUT", "pred_gain_k4")]["n_states"]),
            "mag_beam_s": hm["beam"], "mag_occ_s": hm["occupancy"], "mag_hist_s": hm["novelty"], "ours_l1_s": hr["l1_generation_total"], "ours_policy_s": hr["policy"]}
    ttp = [r for r in rd("F_time_to_target_summary.csv") if abs(float(r["threshold"]) - thr) < 1e-9 and r["method"].startswith("paired")]
    side["ttt_paired"] = ttp[0] if ttp else None
    return v, side


# (key, section, label, lower_is_better or None, fmt)
ROWS = [("plan_med", "A", "Plan latency, median (s)", True, "{:.2f}"), ("plan_p95", "A", "Plan latency, P95 (s)", True, "{:.2f}"),
        ("cycle_med", "A", "Online cycle, median (s)", True, "{:.2f}"), ("ecov", "A", "Coverage gain per compute-min (pp)", False, "{:.1f}"),
        ("ttt", "A", "Compute to 80% coverage (s)", True, "{:.0f}"),
        ("fixed", "B", "Fixed cost per step (s)", True, "{:.2f}"), ("views", "B", "Candidate views scored per step", None, "{:.0f}"),
        ("gain_only", "B", "Gain only, one view (ms)", True, "{:.1f}"), ("full_view", "B", "Prediction + gain, one view (ms)", True, "{:.1f}"),
        ("mem", "C", "Peak GPU memory, median (max) (GB)", True, "{:.1f}"), ("params", "C", "Parameters at inference (M)", True, "{:.2f}")]
SECT = {"A": "End-to-end, per exploration step", "B": "Where the time goes", "C": "Resources"}


def cells(v):
    out = []
    for key, sec, lab, low, fmt in ROWS:
        x = v[key]
        if key == "mem":
            mg, ou = f"{x[0]:.1f} ({x[2]:.1f})", f"{x[1]:.1f} ({x[3]:.1f})"
        elif key in ("gain_only", "full_view"):
            mg, ou = fmt.format(x[0]), f"{fmt.format(x[1])} (K=1: {fmt.format(x[2])})"
        elif key == "views":
            mg, ou = fmt.format(x[0]), f"{x[1]:.1f} (×K=4)"
        else:
            mg, ou = fmt.format(x[0]), fmt.format(x[1])
        if low is None:
            better, win = f"Ours scores {x[0] / x[1]:.1f}× fewer", None
        else:
            a, b = x[0], x[1]
            ours_wins = (b < a) if low else (b > a)
            r = (a / b) if ours_wins == low else (b / a)
            r = max(a, b) / min(a, b)
            win = "Ours" if ours_wins else "MAGICIAN"
            better = f"{win} {r:.1f}×"
        out.append((key, sec, lab + (" ↓" if low else (" ↑" if low is False else "")), mg, ou, better, win))
    return out


def draw(cl, side, width=6.0, fs=8.0):
    rh = 0.175
    nsec = 3
    H = rh * (len(cl) + nsec + 2.2) + 0.13 * 5 + 0.25
    fig = plt.figure(figsize=(width, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, width); ax.set_ylim(0, H); ax.axis("off")
    cw = [2.55, 0.95, 1.25, 1.15]
    x0 = [0.05 + sum(cw[:j]) for j in range(4)]
    xr = x0[-1] + cw[-1]
    y = H - 0.05
    ax.plot([0.05, xr], [y, y], color="k", lw=0.9)
    y -= rh * 0.62
    for j, h in enumerate(["", "MAGICIAN", "Ours", "Better"]):
        ax.text(x0[j] + (0.04 if j == 0 else cw[j] / 2), y, h, fontsize=fs, ha="left" if j == 0 else "center", va="center", fontweight="bold" if h else "normal")
    y -= rh * 0.55
    ax.plot([0.05, xr], [y, y], color="k", lw=0.5)
    cur = None
    for key, sec, lab, mg, ou, better, win in cl:
        if sec != cur:
            cur = sec
            y -= rh * 0.62
            ax.text(x0[0] + 0.04, y, SECT[sec], fontsize=fs - 0.3, ha="left", va="center", style="italic", color="#333333")
            y -= rh * 0.38
        y -= rh * 0.5
        ax.text(x0[0] + 0.04, y, lab, fontsize=fs, ha="left", va="center")
        ax.text(x0[1] + cw[1] / 2, y, mg, fontsize=fs, ha="center", va="center", fontweight="bold" if win == "MAGICIAN" else "normal")
        ax.text(x0[2] + cw[2] / 2, y, ou, fontsize=fs, ha="center", va="center", fontweight="bold" if win == "Ours" else "normal")
        ax.text(x0[3] + cw[3] / 2, y, better, fontsize=fs - 0.5, ha="center", va="center", color="#B03A00" if win == "MAGICIAN" else ("#000000" if win else "#555555"))
        y -= rh * 0.5
    y -= rh * 0.1
    ax.plot([0.05, xr], [y, y], color="k", lw=0.9)
    p = side["paired_states"]
    notes = [f"Macarons++ All-14, one dedicated NVIDIA L40S per method. Plan / cycle: identical real states ({side['n_states']} decisions; "
             f"Ours faster on {p['ours_faster_states']}/{p['n_states']}, all 14 scenes).",
             "Gain / compute: each method's own 14 episodes, 60(C_T - C_0) / sum of online cycles. Single-view rows: batch 1,",
             f"{side['micro_states']} real states, median; MAGICIAN gain only = rendering + gain reduction with a pre-built camera.",
             "Bold = better value; red = MAGICIAN better. Excludes rendering of observations, coverage evaluation and motion.",
             "Paper-reported MAGICIAN 0.002 s per candidate (GPU and timing method not specified) is not directly comparable."]
    for n in notes:
        y -= 0.13
        ax.text(0.05, y, n, fontsize=fs - 2.0, ha="left", va="center", color="#333333")
    return fig


def tex(cl, side):
    esc = lambda s: s.replace("%", r"\%").replace("↓", r"$\downarrow$").replace("↑", r"$\uparrow$").replace("×", r"$\times$")  # noqa: E731
    Lx = [r"% Table 2 (computational efficiency, Macarons++ All-14), generated by experiments/cvpr_results/fig/scripts/make_table2.py -- do not edit by hand",
          r"% needs \usepackage{booktabs} and \usepackage{xcolor}", r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
          r"\begin{tabular}{@{}lccc@{}}", r"\toprule", r" & MAGICIAN & Ours & Better \\", r"\midrule"]
    cur = None
    for key, sec, lab, mg, ou, better, win in cl:
        if sec != cur:
            if cur is not None:
                Lx.append(r"\midrule")
            cur = sec
            Lx.append(r"\multicolumn{4}{@{}l}{\textit{" + SECT[sec] + r"}} \\")
        m_ = r"\textbf{" + esc(mg) + "}" if win == "MAGICIAN" else esc(mg)
        o_ = r"\textbf{" + esc(ou) + "}" if win == "Ours" else esc(ou)
        b_ = r"\textcolor{red!60!black}{" + esc(better) + "}" if win == "MAGICIAN" else esc(better)
        Lx.append(f"{esc(lab)} & {m_} & {o_} & {b_} \\\\")
    p = side["paired_states"]
    Lx += [r"\bottomrule", r"\end{tabular}",
           r"\caption{Computational efficiency on Macarons++ (14 scenes), one dedicated NVIDIA L40S per method. Plan latency: map state available "
           r"$\rightarrow$ next action on identical real planning states (both planners replay our trajectories; Ours is faster on "
           + f"{p['ours_faster_states']} of {p['n_states']}" + r" states and on all 14 scenes); online cycle adds the map / representation update. Coverage "
           r"gain per compute-minute $=60\,(C_T-C_0)/\sum_t \mathrm{cycle}_t$ and compute to 80\% coverage are measured on each method's own episodes. "
           r"Single-view rows: batch size 1, " + str(side["micro_states"]) + r" real states, median. Ours scores far fewer views per step "
           r"(two-step search) than MAGICIAN's $10\times10$ beam, but each view is more expensive, and it needs more memory and parameters.}",
           r"\label{tab:efficiency}", r"\end{table}"]
    return "\n".join(Lx) + "\n"


def readme(v, cl, side):
    p, ecp, ttp = side["paired_states"], side["ecov_paired"], side["ttt_paired"]
    md = ["# Table 2：计算效率（Macarons++ All-14，室外）", "",
          "由 `scripts/make_table2.py` 生成，勿手改；数值全部读自 EXP8-R2 的分析输出（`efficiency/exp8_r2/tables/`，由 `r2_analyze.py` 从独占 GPU 重放计算）。"
          "2026-11-11 用户决定：只用 All-14、只展示室外、同时展示我们的劣势；原来的 T0 留出场景 Table 2 已删除（数字仍可由 `cvpr_lib` 从 manifest 重算）。", "",
          "**论文正文用紧凑版 `table2_v2.*`**（`scripts/make_table2_v2.py`）：3 行 × 5 列，前 3 列为每步的 Plan、Cycle、Views，后 2 列为单视角的 Gain only、Pred. + gain，"
          "我们赢和输的指标都在表内。下面这张详细版（`table2.*`）保留，供补充材料使用。", "",
          "| 指标 | MAGICIAN | Ours | 更好 |", "|---|---|---|---|"]
    cur = None
    for key, sec, lab, mg, ou, better, win in cl:
        if sec != cur:
            cur = sec
            md.append(f"| *{SECT[sec]}* | | | |")
        md.append(f"| {lab} | {mg} | {ou} | {better} |")
    md += ["", "## 口径", "",
           f"- **Plan / Cycle**：两种规划器重放同一批 14 条 Ours 轨迹（起点 0），在同一状态上比较，取 t = 10..99，共 {side['n_states']} 个决策。"
           f"Ours 在 {p['ours_faster_states']}/{p['n_states']} 个状态上更快；各状态耗时比（MAGICIAN / Ours）的中位数为 {p['state_ratio_median']:.2f}；"
           f"各场景比值 {p['per_unit_ratio_min']:.2f}–{p['per_unit_ratio_max']:.2f}，14/14 个场景 Ours 更快。",
           f"- **Coverage gain / compute-min**：每种方法用自己的 14 条 episode，按 60 × (C_T − C_0) / Σ 在线周期计算，再场景等权平均。"
           f"MAGICIAN {v['ecov'][0]:.1f} [{side['ecov_ci']['MAGICIAN'][0]:.1f}, {side['ecov_ci']['MAGICIAN'][1]:.1f}]，"
           f"Ours {v['ecov'][1]:.1f} [{side['ecov_ci']['RAYSCOUT'][0]:.1f}, {side['ecov_ci']['RAYSCOUT'][1]:.1f}]；"
           f"配对差 {float(ecp['E_cov_pp_per_min_mean']):+.1f} [{float(ecp['ci95_lo']):+.1f}, {float(ecp['ci95_hi']):+.1f}] pp/min（{ecp['note']}）。",
           f"- **Compute to 80%**：80% 由预先写定的规则选出——两方法成功率都 ≥ 80% 的最高阈值。实际成功率 MAGICIAN {side['ttt_success']['MAGICIAN']:.0%}、"
           f"Ours {side['ttt_success']['RAYSCOUT']:.0%}；数值为中位数累计在线计算时间"
           + (f"，逐场景配对差均值 {float(ttp['time_median_s_censored_at_budget']):+.0f} s，{ttp['time_median_s_reached_only']}，{ttp['main_threshold']}。" if ttp else "。"),
           f"- **Fixed cost per step**：MAGICIAN = 占用场（SCONE 前向 + Imagined Gaussians）{side['mag_occ_s']:.2f} s + 历史视角 novelty {side['mag_hist_s']:.2f} s；"
           f"Ours = 规划几何 + GeoAnchor 编码（每 10 步一次，已摊销）。MAGICIAN 的 beam 部分每步 {side['mag_beam_s']:.2f} s。"
           f"Ours 第一层生成 {side['ours_l1_s']:.2f} s；打分 + 第二层预测 + 合并 {side['ours_policy_s']:.2f} s。",
           "- **Candidate views per step**：MAGICIAN 为 beam 10 × 10 内的候选渲染次数；Ours 为第一层候选加第二层预测视角，每个视角含 K = 4 个样本。",
           "- **单视角两行**来自微基准：batch size 1，每项计时 100 次，CUDA 同步，取 12 个真实状态（4 个场景 × 早 / 中 / 晚）各自中位数的中位数。"
           "MAGICIAN 的 \"Gain only\" = 预建 gs 相机后的 Gaussian 渲染加官方增益归约，最接近论文所说的单候选计时；"
           "\"Prediction + gain\" = 一次 beam 扩展（加相机构建、可见性测试、novelty 更新）。"
           "Ours 的 \"Gain only\" = 已解码深度 → 点 → KD-tree novelty → 体素去重 → 加权（K = 4 个样本，括号内为 K = 1）；"
           "\"Prediction + gain\" = 射线与显式几何、潜变量采样与 Ray Encoder、Rectified Flow 10 步、深度解码、覆盖打分。",
           "- **显存 / 参数**：峰值显存取规划器进程的 `max_memory_allocated`，列出跨场景的中位数和最大值。参数只计推理时实际用到的模块："
           "MAGICIAN 为 SCONE 占用网络（GT 深度下不使用深度模块）；Ours 为 VAE、射线模块和 U-Net。", "",
           "## 现存问题 / 我们的劣势", "",
           f"1. **单视角更贵**：一次单视角预测 + 打分约 {v['full_view'][1]:.0f} ms，MAGICIAN 一次候选扩展约 {v['full_view'][0]:.1f} ms（约 {v['full_view'][1] / v['full_view'][0]:.0f} 倍）。"
           f"只算增益也更慢：{v['gain_only'][2]:.1f} ms（K = 1）/ {v['gain_only'][1]:.1f} ms（K = 4），MAGICIAN 为 {v['gain_only'][0]:.1f} ms。"
           "我们每步更快，是因为评估的视角少得多，而且是批量计算。论文只能写\"每步规划延迟更低\"，不能写\"评分更快\"。",
           f"2. **显存和参数更多**：峰值显存中位数 {v['mem'][1]:.1f} GB，MAGICIAN 为 {v['mem'][0]:.1f} GB；最大场景 dunnottar 上达 {v['mem'][3]:.1f} GB。"
           f"推理参数 {v['params'][1]:.1f} M，MAGICIAN 为 {v['params'][0]:.2f} M。",
           f"3. **离实时还很远**：每步约 {v['plan_med'][1]:.1f} s，只在服务器 GPU（L40S）上测过，没测机载设备，也没测其他 GPU。",
           "4. **batch size 1 时 GPU 没吃满**：单视角 K = 1 与 K = 4 几乎同样慢（Flow 采样约 100 ms，受延迟限制），说明还有工程优化空间，例如更少的 Euler 步、蒸馏。目前没有做。",
           "5. **MAGICIAN 计时的跨节点波动**：与旧 EXP8 重叠的 2 条 MAGICIAN 自身轨迹，R2 测得快 10–12%（节点 CPU 型号相同，推测与节点负载有关）；"
           "配对重放的波动在 ±1.5% 以内。偏差方向对 MAGICIAN 有利，所以对我们的结论是保守的。",
           "6. **本表只含室外**：MP3D 室内另有测量（`efficiency/exp8_r2`），室内的单步优势更小，而且室内规划器每 10 步重建一次区域地图，在线周期的均值和 P95 更高。", "",
           "## 重新生成", "",
           "`python experiments/cvpr_results/fig/experiments/efficiency/exp8_r2/scripts/r2_analyze.py && python experiments/cvpr_results/fig/scripts/make_table2.py`（seen2scene 环境，CPU）。"]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    v, side = values()
    cl = cells(v)
    os.makedirs(OUT, exist_ok=True)
    RD.save(draw(cl, side), os.path.join(OUT, "table2"))
    open(os.path.join(OUT, "table2.tex"), "w").write(tex(cl, side))
    L.write_csv(os.path.join(OUT, "table2.csv"), ["section", "metric", "MAGICIAN", "Ours", "better"], [[SECT[c[1]], c[2], c[3], c[4], c[5]] for c in cl])
    json.dump({"values": {k: list(x) for k, x in v.items()}, "side": {k: x for k, x in side.items() if k != "paired_states"},
               "paired_states": {k: x for k, x in side["paired_states"].items() if k != "per_unit"}}, open(os.path.join(OUT, "table2_values.json"), "w"), indent=1, default=str)
    open(os.path.join(OUT, "README.md"), "w").write(readme(v, cl, side))
    for c in cl:
        print(f"{c[2]:42s} {c[3]:>14s} {c[4]:>22s}   {c[5]}")
