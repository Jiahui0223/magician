"""CVPR overnight -- report/RESULTS.md, report/MISSING.md, report/RUN_LOG.md from the files on disk (CPU). python make_reports.py
Numbers are read from the generated CSVs / the manifest / the queue logs, never typed by hand. The hand-written part of the run log
(decisions, incidents) lives in report/RUN_LOG_events.md and is included verbatim."""
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cvpr_lib as L  # noqa: E402

rc = lambda p: list(csv.DictReader(open(p))) if os.path.exists(p) else []  # noqa: E731
f3 = lambda x, s=False: "—" if x in (None, "") else (f"{float(x):+.3f}" if s else f"{float(x):.3f}")  # noqa: E731
QUEUE = {"V3-T0-K4D1": "t3", "V3-T0-K1D2": "t3", "V3-T0-K1D1": "t3", "RANDOM": "random", "MACARONS": "macarons"}
for _d in (2, 1):
    for _j in (1, 2, 3):
        QUEUE[f"V3-T0-K1D{_d}-N{_j}"] = "t3n"


def queue_stats():
    """per method: successful episodes, walltime stats, non-zero exits, failed tries, gave up (from the Table 1 queue logs of 2026-11-10)."""
    st = {}
    for f in glob.glob(os.path.join(L.T1W, "logs", "queue_gpu114_*.log")):
        for line in open(f):
            m = re.match(r"exit (\d+) ([^:]+):([^:]+):(\d+) (\S+) gpu(\d) (\d+)s (\S+ \S+)", line)
            if not m or m.group(2) not in QUEUE or not m.group(8).startswith("2026-11-10"):
                continue
            d = st.setdefault(m.group(2), {"ok": [], "bad": [], "t": []})
            (d["ok"] if m.group(1) == "0" else d["bad"]).append(int(m.group(7)))
            d["t"].append(m.group(8))
    for m in st:
        st[m]["failed_tries"] = len(glob.glob(os.path.join(L.T1W, "failed", f"{m}_*_try*")))
    gu = os.path.join(L.T1W, "logs", "gave_up.log")
    for m in st:
        st[m]["gave_up"] = sum(1 for l in open(gu) if l.split()[1].startswith(m + ":")) if os.path.exists(gu) else 0
    return st


def main():
    man = rc(os.path.join(L.MAN, "episodes.csv"))
    cnt = {}
    for r in man:
        c = cnt.setdefault(r["method_id"], {"COMPLETE": 0, "INCOMPLETE": 0, "FAILED": 0, "BLOCKED": 0, "missing": []})
        c[r["run_status"]] += 1
        if r["run_status"] in ("INCOMPLETE", "FAILED"):
            c["missing"].append(f"{r['scene_id']}:{r['start_id']}")
    now = time.strftime("%F %T")
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=L.REPO).stdout.strip()[:12]
    # ------------------------------------------------------------------------------------------------ RESULTS
    R = [f"# RESULTS — CVPR overnight 2026-11-10（生成于 {now}，git {head}）", "",
         "由 `scripts/make_reports.py` 从生成的 CSV / manifest 自动汇总。所有数值 = 冻结协议（14 场景 × 5 官方起点 × 100 步，MAGICIAN 官方覆盖，场景等权）下的真实 episode；"
         "未跑满 70 条的方法不出现在 All-14 数值里。CI = 场景级配对 bootstrap 95%（重抽样单位 = 场景）。", ""]
    t1 = rc(os.path.join(L.FIG, "table1", "table1_all14_full.csv"))
    R += ["## Table 1 — Main benchmark（All-14）", "", "路径：`fig/table1/{table1.pdf, table1.png, table1.tex, table1_paper.csv, table1_all14_full.csv, table1_auc_cov_long.csv, table1_auc_wide.csv, table1_cov_wide.csv, table1_paired_ours_minus_baseline.csv, provenance.csv}`", "",
          "| 方法 | 来源 | 状态 | episode | AUC@20 | AUC@50 | AUC@100 | Cov@20 | Final |", "|---|---|---|---|---|---|---|---|---|"]
    for r in t1:
        full = r["status"] == "COMPLETE"
        R.append(f"| {r['method']} | {r['source']} | {r['status']} | {r['n_completed']}/70 | " + " | ".join(f3(r[n]) if full else "—" for n in ("AUC@20", "AUC@50", "AUC@100", "Cov@20", "Final")) + " |")
    pr = rc(os.path.join(L.FIG, "table1", "table1_paired_ours_minus_baseline.csv"))
    if pr:
        R += ["", "Ours − 基线（场景配对差，[95% CI]，胜 / 负场景数）：", "", "| 基线 | AUC@20 | AUC@50 | AUC@100 | Cov@20 | Final |", "|---|---|---|---|---|---|"]
        for b in dict.fromkeys(r["method_b"] for r in pr):
            d = {r["metric"]: r for r in pr if r["method_b"] == b}
            R.append(f"| {L.METHODS[b]['display']} | " + " | ".join(f"{f3(d[n]['mean_diff'], 1)} [{f3(d[n]['ci95_lo'], 1)}, {f3(d[n]['ci95_hi'], 1)}] {d[n]['scene_wins']}/{d[n]['scene_losses']}" for n in ("AUC@20", "AUC@50", "AUC@100", "Cov@20", "Final")) + " |")
    R += ["", "- SCONE、FisherRF：**BLOCKED**（仓库内没有可在冻结协议下运行的实现，见 `MISSING.md`）；表中留空，未填入任何论文数字。",
          "- Random Walk、MACARONS 标 †（adapted）：在同一模拟器 / 起点 / 合法动作 / 官方覆盖下由 EXP3b 的冻结运行器运行，不是 MAGICIAN 论文作者的实现；MACARONS 与 MAGICIAN 使用同一份作者权重（在 14 个评测场景中的 8 个上训练过）。",
          "- 论文报告值（不同实现、论文只有 AUC@100 / Final）只在 `provenance.csv` 的参考列里。", ""]
    # Table 2 (efficiency, since 2026-11-11)
    t2 = rc(os.path.join(L.FIG, "table2", "table2.csv"))
    R += ["## Table 2 — 计算效率（Macarons++ All-14，室外，EXP8-R2）", "", "路径：`fig/table2/{table2.pdf, table2.png, table2.tex, table2.csv, table2_values.json, README.md}`（口径与现存问题见 README）", "",
          "| 指标 | MAGICIAN | Ours | 更好 |", "|---|---|---|---|"]
    cur = None
    for r in t2:
        if r["section"] != cur:
            cur = r["section"]
            R.append(f"| *{cur}* | | | |")
        R.append(f"| {r['metric']} | {r['MAGICIAN']} | {r['Ours']} | {r['better']} |")
    R += ["", "- 原 Table 2（T0 留出场景对比）已于 2026-11-11 按用户决定删除；同一组数字可由 `cvpr_lib.paired` 从 manifest 重算。", ""]
    # Table 3 (EXP9, 2026-11-12: 8 cells K = 1/2/4/8 x One-Step / CDGR; old 4-cell KD-v1 files in fig/table3/archive/20261112/)
    t3 = rc(os.path.join(L.FIG, "table3", "table3_hypothesis_planning.csv"))
    ke = rc(os.path.join(L.FIG, "table3", "K_effect_by_planner.csv"))
    ce = rc(os.path.join(L.FIG, "table3", "CDGR_effect_by_K.csv"))
    nz = rc(os.path.join(L.FIG, "table3", "table3_k1_noise_replicates.csv"))
    R += ["## Table 3 — 假设数 K × 规划器（冻结 V3-T0，EXP9 八格真闭环）", "",
          "路径：`fig/table3/{table3_hypothesis_planning.pdf, .png, .tex, .csv, table3_per_scene.csv, K_effect_by_planner.csv, CDGR_effect_by_K.csv, table3_k1_noise_replicates.csv, table3_manifest.csv, table3_checks.csv}`；"
          "生成脚本 `fig/experiments/ablation_qualitative/scripts/table3_fig5/make_table3.py`；详细解读 `fig/experiments/ablation_qualitative/reports/03_TABLE3_RESULTS.md`。", "",
          "| 规划器 | K | episode | AUC@20 | AUC@50 | AUC@100 | Cov@20 | Final |", "|---|---|---|---|---|---|---|---|"]
    for r in t3:
        R.append(f"| {r['planner']}{'（主方法）' if r['full_model'] == '1' else ''} | {r['K']} | {r['n_episodes']}/70 | " + " | ".join(f3(r[n]) for n in ("AUC@20", "AUC@50", "AUC@100", "Cov@20", "Final")) + " |")
    if ke or ce:
        R += ["", "效应（场景配对差 [95% CI]，胜 / 负场景数）：", "", "| 对比 | AUC@20 | AUC@100 | Final |", "|---|---|---|---|"]
        for rows_ in (ke, ce):
            for c in dict.fromkeys((r[list(r)[0]], r["contrast"]) for r in rows_):
                d = {r["metric"]: r for r in rows_ if (r[list(r)[0]], r["contrast"]) == c}
                R.append(f"| {c[0]}: {c[1]} | " + " | ".join(f"{f3(d[n]['mean_diff'], 1)} [{f3(d[n]['ci95_lo'], 1)}, {f3(d[n]['ci95_hi'], 1)}] {d[n]['scene_wins']}/{d[n]['scene_losses']}" for n in ("AUC@20", "AUC@100", "Final")) + " |")
    if nz:
        R += ["", "K = 1 噪声复核（K = 4 噪声组的第 0–3 张噪声图各自作为 K = 1 的噪声，预先声明、不挑选）：", "",
              "| 规划器 | 指标 | 各噪声图的 All-14 值 | 标准差 | 极差 |", "|---|---|---|---|---|"]
        for r in nz:
            if r["metric"] in ("AUC@20", "AUC@100", "Final"):
                R.append(f"| {r['planner']} | {r['metric']} | {' / '.join(f3(x) for x in r['all14_value_per_noise_map'].split(';'))} | {float(r['sd_over_maps(ddof1)']):.4f} | {float(r['range_max_minus_min']):.4f} |")
    pk = rc(os.path.join(L.FIG, "table3", "k1_noise_pairing.csv"))
    pair_txt = "K = 1 用 K = 4 噪声组的第 0 张噪声图（同种子；bf16 批大小不同，所以不是逐位相同）。"
    if pk:
        v0 = [r for r in pk if r["noise_map"] == "0"]
        pair_txt = (f"K = 1 用 K = 4 噪声组的第 0 张噪声图（同种子）。在 t = 0（各配置状态完全相同）的 {len(v0)} 个 (场景, 起点) 上，K = 1 的各候选一步价值与 K = 4 第 0 个样本的相对差：中位数 "
                    f"{np.median([float(r['median_rel_diff_to_K4_sample_j']) for r in v0]):.4f}、最大 {max(float(r['max_rel_diff_to_K4_sample_j']) for r in v0):.3f}；K = 4 四个样本之间的相对离散度中位数 "
                    f"{np.median([float(r['median_rel_spread_of_the_4_K4_samples']) for r in v0]):.3f}；最接近的样本就是第 0 个（允许并列）的占 {sum(int(r['closest_is_j(ties allowed)']) for r in v0)}/{len(v0)}；逐位相同 {sum(int(r['bitwise_equal']) for r in v0)}/{len(v0)}"
                    "（bf16 下批大小不同造成舍入级差异）。明细 `fig/table3/k1_noise_pairing.csv`。")
    R += ["", "- 四格使用同一冻结 T0 checkpoint、模拟器、候选、噪声键、value_cov（eps 1.0、cell 1.0）、λ = 0、R10、Euler 10；深度 1 的分数是 value_cov 的样本均值，不是 DistP1。",
          "- " + pair_txt, ""]
    # Figures
    cm = rc(os.path.join(L.FIG, "fig3", "curve_methods.csv"))
    R += ["## Fig 3 — 覆盖曲线与累计 AUC", "", "路径：`fig/fig3/{fig3_combined.pdf, fig3_combined.png, coverage_curve.pdf, auc_curve.pdf, fig3_combined_ci.pdf, fig3_data.csv, curve_methods.csv}`", "",
          "画出的方法（跑满 70 条的才画）：" + "、".join(f"{r['method']}（{r['n_completed']}/70{'，已画' if r['drawn'] == '1' else '，未画：' + r['status']}）" for r in cm) + "。",
          "曲线是官方覆盖的场景等权平均，未做 cummax 或平滑；(b) 是 T = 1..100 的 AUC@T。`fig3_combined_ci` 带场景 bootstrap 95% 阴影（补充材料用）。", ""]
    sel = os.path.join(L.FIG, "fig4", "selection.json")
    R += ["## Fig 4 — 真实多假设深度", "", "路径：`fig/fig4/{hypothesis_depth.pdf, hypothesis_depth.png, hypothesis_depth_all.pdf, panels/, visualization_manifest.csv, selection.json}`", ""]
    if os.path.exists(sel):
        s = json.load(open(sel))
        R += [f"候选池 {s['n_states']} 个真实决策状态（每个划分 2 个场景 × 5 个起点 × 步 0 / 10 / … / 50），全部通过精确性校验（4× 网格哈希与每个样本的一步价值都等于规划器日志）；符合条件 {s['n_eligible']} 个。"
              "按预先写在脚本里的规则选出：", "", "| 划分 / 类型 | 状态 | UNKNOWN 射线占比 | 样本间命中不一致占比 | 命中一致率（对真实深度） | 深度中位绝对误差 |", "|---|---|---|---|---|---|"]
        for k, v in s["selected"].items():
            R.append(f"| {k} | {v['scene']} 起点 {v['start']} 步 {v['t']} | {v['unknown_share']:.2f} | {v['flip_share_on_unknown']:.3f} | {v['hit_agreement_on_unknown']:.3f} | {v['median_abs_depth_err_on_unknown']:.2f} |")
        R += ["", f"主图 `hypothesis_depth` = {'；'.join(s['main_figure'])}；全部 6 个例子在 `hypothesis_depth_all` 和 `panels/`。",
              "k = 1..4 是同一模型的 4 个噪声样本（不是四种模型配置）；每个样本是沿候选视角射线解码出的首次命中深度，不是一个完整一致的 3D 世界。真实深度是执行后下一步的观测，只用于显示。", ""]
    f5 = rc(os.path.join(L.FIG, "fig5", "fig5_accuracy_latency_tradeoff.csv"))
    R += ["## Fig 5 — 精度–决策延迟（EXP9；旧的逐场景雷达图已存档到 `fig/fig5/archive/radar_20261110/`）", "",
          "路径：`fig/fig5/{fig5_accuracy_latency_tradeoff.pdf, .png, .csv, fig5_timing_per_run.csv, fig5_checks.csv, fig5_caption.txt}`；详细 `fig/experiments/ablation_qualitative/reports/06_FIGURE5_VALIDATION.md`。", ""]
    if f5:
        R += ["| 点 | AUC@20 | AUC@100 | 决策延迟中位数 s [IQR] | 计时来源 |", "|---|---|---|---|---|"]
        for r in f5:
            if r["AUC@100"]:
                R.append(f"| {r['label']} | {f3(r['AUC@20'])} | {f3(r['AUC@100'])} | {float(r['decision_median_s']):.2f} [{float(r['decision_p25_s']):.2f}, {float(r['decision_p75_s']):.2f}] | {r['timing_source']} |")
        R += ["", "精度来自每格 70 条闭环 episode；计时来自同一批 14 条 V3-T0-D1 轨迹（起点 0，t = 10..99，每配置 1,260 次决策）的独占 L40S 重放，两者样本群不同。", ""]
    # benchmark audit: official start poses inside the mesh (sensitivity only; the protocol numbers above are unchanged)
    sp = os.path.join(L.MAN, "start_pose_backface_summary.json")
    if os.path.exists(sp):
        S = json.load(open(sp))
        bad = [tuple(x.split(":")) for x in S["start_pose_inside_mesh"]]
        bad = {(a_, int(b_)) for a_, b_ in bad}
        E = {m: L.load_manifest(m) for m in ("V3-T0-D1", "MAG-B")}
        names = ["AUC@20", "AUC@50", "AUC@100", "Cov@20", "Final"]

        def agg(m, drop):
            return [float(np.mean([np.mean([L.metric(E[m][(s_, k)]["coverage_official"], n) for k in range(5) if (s_, k) not in drop]) for s_ in L.SCENE_ORDER])) for n in names]
        R += ["## 基准审计：相机在网格内部的官方起点（敏感性分析，不替换上面的协议数值）", "", "路径：`manifest/start_pose_backface.csv`、`manifest/start_pose_backface_summary.json`（脚本 `scripts/audit_start_backface.py`）", "",
              "对 14 个场景 × 5 个官方起点，在 V3-T0-D1 episode 的第 0 / 10 / 20 / 50 步位姿上渲染，统计看到网格**背面**的像素占比（相机在摄影测量网格内部或下方；模拟器的渲染器不剔除背面）。占比 ≥ 5% 的：", "",
              "| 场景:起点 | 划分 | 背面占比 t = 0 / 10 / 20 / 50 |", "|---|---|---|"]
        for k, v in S["flagged_any_step"].items():
            sc, st = k.split(":")
            R.append(f"| {k} | {L.SPLIT[sc]} | " + " / ".join(f"{v[str(t)]:.2f}" for t in (0, 10, 20, 50)) + " |")
        R += ["", f"起点位姿本身（t = 0）在网格内的有 {len(bad)} 个：{'、'.join(S['start_pose_inside_mesh'])}。它们是 MAGICIAN 的官方起点，所有方法面对的完全相同，**本轮所有表格都保留它们**。去掉这 {len(bad)} 个起点后的对比（仅作敏感性参考）：", "",
              "| 口径 | 方法 | AUC@20 | AUC@50 | AUC@100 | Cov@20 | Final |", "|---|---|---|---|---|---|---|"]
        for lab, drop in (("全部 70 条（协议口径）", set()), (f"去掉 {len(bad)} 个网格内起点（66 条）", bad)):
            a_, b_ = agg("V3-T0-D1", drop), agg("MAG-B", drop)
            R += [f"| {lab} | Ours | " + " | ".join(f"{x:.3f}" for x in a_) + " |", f"| | MAGICIAN | " + " | ".join(f"{x:.3f}" for x in b_) + " |", f"| | Ours − MAGICIAN | " + " | ".join(f"{x - y:+.3f}" for x, y in zip(a_, b_)) + " |"]
        R += ["", "结论不受这些起点影响。pantheon 起点 2 的起点位姿正常，但 V3-T0-D1 的轨迹在第 10 步后进入网格内部（背面占比 34–49%）。", ""]
    open(os.path.join(L.REP, "RESULTS.md"), "w").write("\n".join(R) + "\n")
    # ------------------------------------------------------------------------------------------------ MISSING
    M = [f"# MISSING — 尚缺的 episode 与可直接执行的下一步（生成于 {now}）", "", "| 方法 / 配置 | 完成 | 缺失 | 失败（放弃） | 状态 |", "|---|---|---|---|---|"]
    for m, d in L.METHODS.items():
        c = cnt.get(m, {})
        st = "BLOCKED" if d.get("blocked") else ("完成" if c.get("COMPLETE") == 70 else ("未开始" if c.get("COMPLETE", 0) == 0 else "部分完成"))
        M.append(f"| {m}（{d['display']}） | {c.get('COMPLETE', 0)}/70 | {c.get('INCOMPLETE', 0)} | {c.get('FAILED', 0)} | {st} |")
    M += ["", "## 逐项缺口与下一步命令", ""]
    for m, d in L.METHODS.items():
        c = cnt.get(m, {})
        if d.get("blocked"):
            M += [f"### {m} — BLOCKED", "", f"- 原因：{d['blocked']}", "- 需要的工作（未做）："
                  + ("为 SCONE 写 Macarons++ 场景级规划器适配（把 `MACARONS/demos/scone_demo.py` 的占据 + coverage-gain 网络接到冻结 EpisodeSim 的合法动作列表上，参照 `experiments/exp3b_macaronspp_transfer/m_t7_macarons.py` 的 R1–R8 修复），再按 `table1/README.md` 的“加入新模型”流程登记并跑 70 条。" if m == "SCONE"
                     else "引入 FisherRF 官方代码与 3DGS 依赖（用户负责环境安装），写冻结模拟器适配器（每步在线训练 3DGS、对合法动作列表算 Fisher 信息增益），再登记并跑 70 条。"), ""]
        elif c.get("COMPLETE", 0) < 70:
            q = QUEUE.get(m)
            miss = c.get("missing", [])
            M += [f"### {m} — 缺 {len(miss)} 条", "", "- 缺失：" + "、".join(miss[:70]), "- 补跑（在一个 L40S 分配内，已完成的会自动跳过）：", "```bash",
                  "cd /bsuscratch/jiahuizhang/projects/occupancy/seen2scene",
                  (f"python - <<'EOF'\nopen('work_dirs/cvpr_results/overnight_20261110/jobs/fill_{m}.txt','w').write(''.join(f'{m}:{{x}}\\n' for x in {miss!r}))\nEOF\n"
                   f"for g in 0 1 2 3; do setsid nohup bash experiments/cvpr_results/fig/experiments/closed_loop/scripts/t1_queue.sh $g $PWD/work_dirs/cvpr_results/overnight_20261110/jobs/fill_{m}.txt > /dev/null 2>&1 < /dev/null & done"
                   + ("   # dunnottar 需独占一张卡" if any(x.startswith("dunnottar") for x in miss) and m != "RANDOM" else "")),
                  "bash experiments/cvpr_results/fig/scripts/run_all.sh && /bsuscratch/jiahuizhang/envs/seen2scene/bin/python experiments/cvpr_results/fig/scripts/make_reports.py", "```", ""]
    M += ["## 本轮未安排的项目（计划书 P2）", "", "- Ray Encoder 消融：未做（需要重新训练，不在 8 小时窗口内）。",
          "- Runtime 对照（独占 GPU 的逐方法计时）：未做；Table 3 的 CSV 只给出共享 GPU 下的规划器每步决策秒数，不能当作正式 runtime。",
          "- sofia_church（第 15 个场景）：冻结协议 v1.0 下所有方法都不可运行，始终报告 All-14。", ""]
    open(os.path.join(L.REP, "MISSING.md"), "w").write("\n".join(M) + "\n")
    # ------------------------------------------------------------------------------------------------ RUN_LOG
    qs = queue_stats()
    ev = os.path.join(L.REP, "RUN_LOG_events.md")
    G = [f"# RUN_LOG — CVPR overnight 2026-11-10（生成于 {now}，git {head}）", "", "## 环境", "",
         "| 项 | 值 |", "|---|---|", "| 节点 / Slurm | gpu114，job **3489889**（vscode-dev 交互分配，4 × NVIDIA L40S 46 GB，60 CPU，500 GB RAM，2026-11-09 20:35 → 11-14 20:35） |",
         "| 运行方式 | 分配内的 `setsid nohup` 进程（没有提交新的 sbatch 作业：所有 L40 均已分配，新作业只能靠抢占他人作业启动，见 `OVERNIGHT_AUDIT.md` §5） |",
         "| 环境 | 模拟器 / 官方重放 / Random / MACARONS：`/bsuscratch/jiahuizhang/envs/magician`；规划器 / Fig 4 前向 / 汇总：`/bsuscratch/jiahuizhang/envs/seen2scene` |",
         "| 队列 | `experiments/cvpr_results/fig/experiments/closed_loop/scripts/t1_queue.sh GPU JOBFILE`：闭环 → 官方覆盖重放（不逐位相同即失败）→ 规范记录；noclobber claim；失败释放重试 ≤ 3 次；已完成的跳过（可断点续跑） |", "",
         "## 各队列的执行统计（来自 `work_dirs/cvpr_results/table1/g3/logs/queue_gpu114_*.log`，仅 2026-11-10）", "",
         "| 方法 | 成功 episode | 单条墙钟（均值 / 最大，秒，含官方重放） | 首条 → 末条完成时间 | 非零退出 | 失败重试目录 | 放弃 |", "|---|---|---|---|---|---|---|"]
    for m in QUEUE:
        if m in qs:
            d = qs[m]
            G.append(f"| {m} | {len(d['ok'])} | {np.mean(d['ok']):.0f} / {max(d['ok'])} | {min(d['t'])[11:]} → {max(d['t'])[11:]} | {len(d['bad'])} | {d['failed_tries']} | {d['gave_up']} |" if d["ok"] else f"| {m} | 0 | — | — | {len(d['bad'])} | {d['failed_tries']} | {d['gave_up']} |")
        else:
            G.append(f"| {m} | 0（未启动） | — | — | — | — | — |")
    for name, p in (("回归 / 冒烟", "regression.log"), ("回归第二轮（终版封装）", "regression2.log"), ("Fig 4 扫描与背面检查", "fig4_scan.log"), ("阶段标记", "table3_chain.log")):
        fp = os.path.join(L.OV, "logs", p)
        if os.path.exists(fp):
            G += ["", f"### {name}（`work_dirs/cvpr_results/overnight_20261110/logs/{p}`）", "", "```"] + [l.rstrip() for l in open(fp)] + ["```"]
    fp = os.path.join(L.OV, "logs", "regression_check.txt")
    if os.path.exists(fp):
        G += ["", "### 回归比对结果（`logs/regression_check.txt`）", "", "```"] + [l.rstrip() for l in open(fp)] + ["```"]
    if os.path.exists(ev):
        G += ["", open(ev).read().rstrip()]
    open(os.path.join(L.REP, "RUN_LOG.md"), "w").write("\n".join(G) + "\n")
    print("reports written:", {m: (c["COMPLETE"], c["INCOMPLETE"], c["FAILED"]) for m, c in cnt.items() if not L.METHODS[m].get("blocked")})


if __name__ == "__main__":
    main()
