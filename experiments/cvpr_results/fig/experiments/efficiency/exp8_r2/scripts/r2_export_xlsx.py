"""EXP8-R2: gather every analysis table of tables/ into ONE Excel workbook + one key-number CSV (user request 2026-11-12).
Read-only on tables/ and fig/table2/table2_values.json; nothing is recomputed except the ratio column of the key-number sheet.
Run with an env that has openpyxl (legoocc):  /bsuscratch/jiahuizhang/envs/legoocc/bin/python r2_export_xlsx.py
Outputs: ../EXP8_R2_ALL_TABLES.xlsx, ../EXP8_R2_KEY_NUMBERS.csv"""
import csv
import datetime
import json
import os

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
R2 = os.path.dirname(HERE)
T = os.path.join(R2, "tables")
FIG2 = os.path.join(R2, "..", "..", "..", "table2", "table2_values.json")
OUT_X = os.path.join(R2, "EXP8_R2_ALL_TABLES.xlsx")
OUT_C = os.path.join(R2, "EXP8_R2_KEY_NUMBERS.csv")

FONT = Font(name="Arial", size=10)
BOLD = Font(name="Arial", size=10, bold=True)
TITLE = Font(name="Arial", size=13, bold=True)
HEAD_FILL = PatternFill("solid", fgColor="D9D9D9")
SEC_FILL = PatternFill("solid", fgColor="F2F2F2")
THIN = Side(style="thin", color="BFBFBF")

SHEETS = [  # (sheet, source file, one-line description)
    ("02_D_latency_by_set", "D_latency_by_set.csv", "Plan / Cycle 汇总：每个集合（P、Q、M）合并全部决策后的中位数、P95、均值、显存"),
    ("03_D_latency_by_run", "D_latency_by_run.csv", "Plan / Cycle 逐轨迹：每条重放的中位数、P95、确定性核对、显存、视角数"),
    ("04_D_paired_per_scene", "D_paired_same_state.json", "同一状态配对：逐场景的耗时比（MAGICIAN / Ours）中位数"),
    ("05_H_magician_components", "H_magician_components.csv", "MAGICIAN 每步各部分耗时（占用场、novelty、beam）和视角数，均值与中位数"),
    ("06_H_ours_components", "H_rayscout_components.csv", "Ours 每步各部分耗时（地图、GeoAnchor、第一层、打分、第二层等）和视角数"),
    ("07_C_micro_summary", "C_micro_summary.csv", "单视角微基准汇总（12 个状态各自中位数的中位数）：Gain only、Prediction + gain 等"),
    ("08_C_micro_stages_summary", "C_micro_stages_summary.csv", "Ours 单视角 Prediction + gain 的分阶段耗时（K = 1 / 4）"),
    ("09_C_micro_per_state", "C_micro_per_state.csv", "单视角微基准逐状态明细（每项 100 次计时）"),
    ("10_C_micro_stages_per_state", "C_micro_stages_per_state.csv", "Ours 分阶段耗时逐状态明细"),
    ("11_E_cov_summary", "E_cov_summary.csv", "每计算分钟的覆盖增益（pp/min）汇总与配对差"),
    ("12_E_cov_per_episode", "E_cov_per_episode.csv", "每计算分钟覆盖增益逐 episode"),
    ("13_F_ttt_summary", "F_time_to_target_summary.csv", "到达覆盖阈值所需计算时间汇总（各阈值，含成功率）"),
    ("14_F_ttt_per_episode", "F_time_to_target_per_episode.csv", "到达阈值逐 episode（步数、累计计算时间、是否截断）"),
    ("15_R_repro_vs_exp8", "R_repro_vs_exp8.csv", "复现性：同一轨迹 R2 与旧 EXP8 的中位数对比"),
    ("16_JSON_misc", "r2_overview.json, F_main_threshold.json, G_truncation.json, D_paired_same_state.json", "其余 JSON 中的标量（运行数、阈值、截断、配对统计）"),
]


def style_header(ws, row, ncol):
    for c in range(1, ncol + 1):
        cell = ws.cell(row=row, column=c)
        cell.font, cell.fill = BOLD, HEAD_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        cell.border = Border(bottom=THIN)


def autosize(ws, maxw=60, minw=8):
    for col in ws.columns:
        w = max((len(str(c.value)) if c.value is not None else 0) for c in col)
        ws.column_dimensions[get_column_letter(col[0].column)].width = max(minw, min(maxw, w + 2))


def num(v):
    if isinstance(v, str):
        try:
            f = float(v)
            return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f
        except ValueError:
            return v
    return v


def write_df(ws, df, note):
    ws.cell(row=1, column=1, value=note).font = BOLD
    cols = list(df.columns)
    for j, c in enumerate(cols, 1):
        ws.cell(row=2, column=j, value=c)
    style_header(ws, 2, len(cols))
    for i, rec in enumerate(df.itertuples(index=False), 3):
        for j, v in enumerate(rec, 1):
            if isinstance(v, float) and pd.isna(v):
                v = None
            cell = ws.cell(row=i, column=j, value=v)
            cell.font = FONT
            if isinstance(v, float):
                cell.number_format = "0.000"
    ws.freeze_panes = "A3"
    ws.auto_filter.ref = f"A2:{get_column_letter(len(cols))}{max(2, len(df) + 2)}"
    autosize(ws)


def flatten(d, pre=""):
    out = []
    for k, v in d.items():
        p = f"{pre}.{k}" if pre else str(k)
        if isinstance(v, dict):
            out += flatten(v, p)
        elif isinstance(v, list):
            out.append((p, ", ".join(str(x) for x in v) if v else "(empty)"))
        else:
            out.append((p, v))
    return out


def key_rows():
    V = json.load(open(FIG2))
    v, s, p = V["values"], V["side"], V["paired_states"]
    r = lambda a, b: a / b  # noqa: E731
    rows = [
        # section, metric, unit, direction, MAGICIAN, Ours, Ours K=1, ratio text, definition, source
        ("Per step (end to end)", "Plan latency, median", "s", "lower", v["plan_med"][0], v["plan_med"][1], None,
         f"Ours {r(v['plan_med'][0], v['plan_med'][1]):.2f}x faster",
         "从地图状态可用到选出动作。Ours = decision_s − p1_s（GeoAnchor 摊销、第一层候选、RayForge K=4 × 10 步、解码、value_cov、CDGR 第二层与并集、选择）；MAGICIAN = occ_s + novelty_s + beam_s。1,260 个决策 = 14 场景 × 起点 0 × t = 10..99，两方法同一批状态，独占 L40S",
         "02_D_latency_by_set：env=out，set=P（Ours）/ Q（MAGICIAN），decision_median_s"),
        ("Per step (end to end)", "Plan latency, P95", "s", "lower", v["plan_p95"][0], v["plan_p95"][1], None,
         f"Ours {r(v['plan_p95'][0], v['plan_p95'][1]):.2f}x faster", "同上，1,260 个决策的第 95 百分位",
         "02_D_latency_by_set：decision_p95_s"),
        ("Per step (end to end)", "Online cycle, median", "s", "lower", v["cycle_med"][0], v["cycle_med"][1], None,
         f"Ours {r(v['cycle_med'][0], v['cycle_med'][1]):.2f}x faster",
         "整个在线计算周期 decision_s。Ours：地图更新 + 表示更新 + 预测 + 规划 + 选择（含读取服务记录，对 Ours 不利）；MAGICIAN：observe + plan。不含渲染、GT 评价、运动、日志、模型加载",
         "02_D_latency_by_set：cycle_median_s"),
        ("Per step (end to end)", "Coverage gain per compute-min", "pp/min", "higher", v["ecov"][0], v["ecov"][1], None,
         f"Ours {r(v['ecov'][1], v['ecov'][0]):.2f}x; paired diff +{float(s['ecov_paired']['E_cov_pp_per_min_mean']):.1f} "
         f"[{float(s['ecov_paired']['ci95_lo']):.1f}, {float(s['ecov_paired']['ci95_hi']):.1f}], Ours higher 14/14",
         "每方法用自己的 14 条 episode：60 × (C_T − C_0) / Σ_t cycle_t（含 t = 0..9），×100 为 pp/min，场景等权；cycle 来自独占 GPU 重放（集合 P / M，决策与闭环逐位一致）",
         "11_E_cov_summary / 12_E_cov_per_episode"),
        ("Per step (end to end)", "Compute to 80% coverage, median", "s", "lower", v["ttt"][0], v["ttt"][1], None,
         f"Ours {r(v['ttt'][0], v['ttt'][1]):.2f}x faster; paired diff -90 s, CI [-122.8, -55.4] s, Ours faster 13/14",
         "阈值 0.80 = 两方法成功率都 ≥ 80% 的最高阈值（预先写定规则）；成功率 MAGICIAN 100%、Ours 100%；累计在线计算时间 Σ_{t<s} cycle_t 的中位数",
         "13_F_ttt_summary（threshold=0.8）/ 14_F_ttt_per_episode"),
        ("Where the time goes", "Fixed cost per step", "s", "lower", v["fixed"][0], v["fixed"][1], None,
         f"Ours {r(v['fixed'][0], v['fixed'][1]):.1f}x lower",
         f"MAGICIAN = 占用场（SCONE + Imagined Gaussians）{s['mag_occ_s']:.2f} s + 历史 novelty {s['mag_hist_s']:.2f} s；Ours = 规划几何 + GeoAnchor（每 10 步一次，摊销）。另：MAGICIAN beam {s['mag_beam_s']:.2f} s/步；Ours 第一层 {s['ours_l1_s']:.2f} s、打分 + 第二层 + 合并 {s['ours_policy_s']:.2f} s",
         "05_H_magician_components（occupancy + novelty，mean）/ 06_H_ours_components（geometry + geoanchor_refresh，mean）"),
        ("Where the time goes", "Candidate views per step", "views", "-", v["views"][0], v["views"][1], None,
         f"Ours scores {r(v['views'][0], v['views'][1]):.1f}x fewer views",
         "1,260 个决策的均值。MAGICIAN = beam 10 × 10 中实际扩展（渲染）的候选次数（日志字段 expanded；中位数 771.5）；Ours = 第一层合法候选 n_legal（均值 6.9）+ CDGR 第二层预测视角 l2_predicted_views，每个视角含 K = 4 个样本",
         "05_H_magician_components（evaluated_views）/ 02_D_latency_by_set（evaluated_views_per_step_mean）"),
        ("Per view (micro-benchmark)", "Gain only, one view", "ms", "lower", v["gain_only"][0], v["gain_only"][1], v["gain_only"][2],
         f"MAGICIAN {r(v['gain_only'][1], v['gain_only'][0]):.1f}x faster (K=4)",
         "batch 1，10 次预热 + 100 次计时，CUDA 同步；先取每个状态的中位数，再取 12 个状态（dunnottar / redeemer / alhambra / barts × 第 15 / 45 / 85 步）的中位数。Ours = 已解码深度 → 点 → 规划域掩码 → KD-tree novelty（eps 1.0）→ 体素去重（cell 1.0）→ 加权（value_cov）；MAGICIAN = gs 相机预建后的 Gaussian 渲染 + 官方增益归约（gain_only_prebuilt）",
         "07_C_micro_summary（env=out，item=gain_only_k4 / gain_only_k1 / gain_only_prebuilt）"),
        ("Per view (micro-benchmark)", "Prediction + gain, one view", "ms", "lower", v["full_view"][0], v["full_view"][1], v["full_view"][2],
         f"MAGICIAN {r(v['full_view'][1], v['full_view'][0]):.1f}x faster (K=4)",
         "同上测法。Ours = 射线与显式几何 + 潜变量采样 / Ray Encoder + Rectified Flow 10 步 + 深度解码 + 覆盖打分；MAGICIAN = 一次完整 beam 候选扩展（相机构建 + 渲染 + 可见性测试 + novelty 更新，candidate_full）。两方法增益算子不同，只报告各自实现的单候选延迟",
         "07_C_micro_summary（item=pred_gain_k4 / pred_gain_k1 / candidate_full）；分阶段见 08"),
        ("Resources", "Peak GPU memory, median", "GB", "lower", v["mem"][0], v["mem"][1], None,
         f"MAGICIAN {r(v['mem'][1], v['mem'][0]):.1f}x lower; max over runs MAGICIAN {v['mem'][2]:.1f} / Ours {v['mem'][3]:.1f} GB",
         "规划器进程 max_memory_allocated（MAGICIAN 为进程报告值），14 条轨迹的中位数；最大值在 dunnottar",
         "02_D_latency_by_set（peak_mem_gb_median / max）"),
        ("Resources", "Parameters at inference", "M", "lower", v["params"][0], v["params"][1], None,
         f"MAGICIAN {r(v['params'][1], v['params'][0]):.1f}x fewer",
         "只计推理时用到的模块：MAGICIAN = SCONE 占用网络（GT 深度下不用深度模块）；Ours = VAE + 射线模块 + U-Net",
         "efficiency/tables/model_params.json"),
    ]
    extra = ("Per step (end to end)", "States where Ours plans faster", "states", "higher", None, p["ours_faster_states"], None,
             f"{p['ours_faster_states']}/{p['n_states']}; median per-state ratio {p['state_ratio_median']:.2f}; per-scene ratio {p['per_unit_ratio_min']:.2f}–{p['per_unit_ratio_max']:.2f}; 14/14 scenes",
             "同一状态上 MAGICIAN 与 Ours 的 Plan 耗时比", "04_D_paired_per_scene / 16_JSON_misc")
    return rows[:3] + [extra] + rows[3:]


def main():
    wb = Workbook()
    rd = wb.active
    rd.title = "00_README"
    keys = key_rows()

    # ---------------- key numbers sheet + CSV
    ks = wb.create_sheet("01_Table2_key_numbers")
    hdr = ["Section", "Metric", "Unit", "Better if", "MAGICIAN", "Ours (K=4)", "Ours (K=1)", "Comparison", "Definition / timing boundary", "Source sheet / field"]
    ks.cell(row=1, column=1, value="Table 2 的全部数字（与 fig/table2/table2_values.json 逐值相同；Macarons++ 室外 All-14，起点 0）").font = BOLD
    for j, h in enumerate(hdr, 1):
        ks.cell(row=2, column=j, value=h)
    style_header(ks, 2, len(hdr))
    for i, row in enumerate(keys, 3):
        for j, val in enumerate(row, 1):
            c = ks.cell(row=i, column=j, value=val)
            c.font = FONT
            c.alignment = Alignment(wrap_text=j >= 8, vertical="top")
            if isinstance(val, float):
                c.number_format = "0.00" if abs(val) >= 0.1 else "0.000"
    for j, w in enumerate([22, 30, 8, 9, 11, 11, 11, 38, 90, 45], 1):
        ks.column_dimensions[get_column_letter(j)].width = w
    ks.freeze_panes = "C3"
    with open(OUT_C, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(keys)

    # ---------------- one sheet per source table
    index = []
    for name, src, desc in SHEETS:
        ws = wb.create_sheet(name)
        if name == "04_D_paired_per_scene":
            J = json.load(open(os.path.join(T, src)))
            recs = []
            for env, d in J.items():
                for unit, u in d.get("per_unit", {}).items():
                    recs.append({"env": env, "unit": unit, **u})
            df = pd.DataFrame(recs)
        elif name == "16_JSON_misc":
            recs = []
            for fn in ("r2_overview.json", "F_main_threshold.json", "G_truncation.json", "D_paired_same_state.json"):
                J = json.load(open(os.path.join(T, fn)))
                if fn == "D_paired_same_state.json":
                    J = {e: {k: x for k, x in d.items() if k != "per_unit"} for e, d in J.items()}
                recs += [{"source_file": fn, "key": k, "value": num(x) if isinstance(x, str) else x} for k, x in flatten(J)]
            df = pd.DataFrame(recs)
        else:
            df = pd.read_csv(os.path.join(T, src))
        write_df(ws, df, f"{desc}（来源：tables/{src}）")
        index.append((name, src, len(df), desc))

    # ---------------- README
    rd.column_dimensions["A"].width = 30
    rd.column_dimensions["B"].width = 44
    rd.column_dimensions["C"].width = 8
    rd.column_dimensions["D"].width = 100
    lines = [
        ("EXP8-R2 计算效率：全部分析表合集", TITLE),
        (f"生成：{datetime.date.today().isoformat()}，脚本 efficiency/exp8_r2/scripts/r2_export_xlsx.py；只读汇总 efficiency/exp8_r2/tables/ 下的文件，数值未改动。", FONT),
        ("论文 Table 2 只用室外（env = out）。室内（env = in）测量已暂停、不完整（P 2/22、Q 2/22、M 17/22），不用于论文。", BOLD),
        ("测量协议（写于汇总结果之前）：efficiency/exp8_r2/reports/BENCHMARK_PROTOCOL.md；表格口径：fig/table2/README.md。", FONT),
        ("", FONT),
        ("关键定义", TITLE),
        ("集合 P / Q / M：P = Ours 重放自己的 14 条轨迹（K4D2）；Q = MAGICIAN 重放同样 14 条 Ours 轨迹（同一状态配对）；M = MAGICIAN 重放自己的 14 条轨迹（用于每分钟覆盖增益和到达阈值时间）。P、M 逐步选出与闭环记录相同的动作。", FONT),
        ("1,260 decisions = 14 个场景 × 起点 0 × t = 10..99；P 与 Q 在同一批状态上计时；每次一个规划器进程独占一张 NVIDIA L40S。", FONT),
        ("12 states（只用于单视角两项）= dunnottar、redeemer、alhambra、barts（起点 0）× 第 15 / 45 / 85 步。", FONT),
        ("Plan：Ours = decision_s − p1_s；MAGICIAN = occ_s + novelty_s + beam_s。Cycle：两方法都取 decision_s。都不含仿真渲染、GT 覆盖评价、运动、日志、模型加载。", FONT),
        ("Views：MAGICIAN = beam 10 × 10 实际扩展的候选数（均值 698）；Ours = 第一层合法候选 + CDGR 第二层预测视角（均值 37.6，每个视角 K = 4 个样本）。", FONT),
        ("单视角：batch 1、10 次预热 + 100 次计时、CUDA 同步；先取每个状态的中位数，再取 12 个状态的中位数。", FONT),
        ("单位：*_s = 秒，*_ms = 毫秒，*_gb = GB，pp/min = 每计算分钟覆盖百分点。unit / traj 列为场景名（室外）或楼层名（室内）。", FONT),
        ("", FONT),
        ("工作表目录", TITLE),
    ]
    r = 1
    for text, font in lines:
        rd.cell(row=r, column=1, value=text).font = font
        r += 1
    for j, h in enumerate(["Sheet", "Source file (tables/)", "Rows", "Content"], 1):
        rd.cell(row=r, column=j, value=h)
    style_header(rd, r, 4)
    r += 1
    rd.cell(row=r, column=1, value="01_Table2_key_numbers").font = BOLD
    rd.cell(row=r, column=2, value="fig/table2/table2_values.json").font = FONT
    rd.cell(row=r, column=3, value=len(keys)).font = FONT
    rd.cell(row=r, column=4, value="Table 2 用到的每个数字，附定义、计时边界与来源工作表（同内容另存为 EXP8_R2_KEY_NUMBERS.csv）").font = FONT
    r += 1
    for name, src, n, desc in index:
        for j, val in enumerate([name, src, n, desc], 1):
            c = rd.cell(row=r, column=j, value=val)
            c.font = FONT
            c.alignment = Alignment(wrap_text=True, vertical="top")
        r += 1
    rd.cell(row=r + 1, column=1, value="未收入：TABLE2_FINAL_preview_out.*（旧预览，已被 fig/table2 取代）。").font = FONT
    wb.save(OUT_X)
    print("wrote", OUT_X, "and", OUT_C, "| sheets", len(wb.sheetnames))


if __name__ == "__main__":
    main()
