# supplementary/：补充材料用的表和实验（2026-11-18 建立）

| 子目录 | 内容 | 生成脚本 | 原位置 |
|---|---|---|---|
| `table_uav/` | UAVScenes 结果表（逐 tile、配对检验） | `scripts/make_table_uav.py` | `fig/table_uav/` |
| `table1_full_comparison/` | Table 1 的完整对比：全部方法、全部场景（All-14 / MP3D-150），含覆盖率曲线、配对 bootstrap、Cov@80 | `scripts/make_compare_full_v2.py` | `fig/compare_full_v2/` |
| `table1_1/` | 只看未见场景的 Table 1.1：72/72 逐格校验（论文版 Table 1 与记录一致）、Strict-3（去掉 Dev 场景）、逐场景数值 | `scripts/make_table1_1.py` | `fig/table1_1/` |

- 三个脚本的输出路径已改到这里。改完后重新生成，csv / tex 与搬家前逐字节相同，png 逐像素相同；README 只有路径文字不同。
- 以后新的补充实验也放在这里，每个子目录一个实验，并在本表加一行。
- 补充材料的总体规划（图表清单、GPU 实验候选、待决定事项）：`SUPP_PLAN.md`（2026-11-18 草案，待审阅）。
- 执行计划（任务顺序、耗时、每张图表依赖哪个任务）：`RUN_PLAN.md`（2026-11-19 v1，待审核；取代 SUPP_PLAN 的 §4 / §6）。
- 旧报告（如 `scone_baseline/FINAL_REPORT.md`、`exp6_v3/STATUS.md`）里仍写着原位置，按上表对照即可。
- 2026-11-19：A3（T0 + D-v2）完成，报告 `exp_a3_t0_dv2/FINAL_REPORT.md`；运行状态与事件记录见 `STATUS.md`。
- 2026-11-19：A1（采样种子 rep 1 / 2）完成，报告 `exp_a1_seed/FINAL_REPORT.md`。
- 2026-11-19：B3（St. Sofia，协议 v1.1，5 项补丁）完成，报告 `exp_b3_sofia/FINAL_REPORT.md`；A2 计时 20:30 开始。
- 2026-11-20：A2（time-to-80% 5 个起点）完成，报告 `exp_a2_time_to_target/FINAL_REPORT.md`；主文 Table 2 → `fig/table2/table2_v4.*`（v3 保留）。

## 补充材料图表目录（2026-11-20）

| 编号 | 位置 | 生成脚本 |
|---|---|---|
| Fig. S1 雷达图 | `fig_s1_radar/{A,B}_{zoom,per_axis}/` | `fig_s1_radar/make_fig_s1_radar.py` |
| Fig. S2 逐场景 / 逐层曲线 | `fig_s2_curves/` | `scripts/make_supp_figs_cpu.py` |
| Fig. S3 逐 episode 散点 | `fig_s3_scatter/` | 同上 |
| Fig. S4 轨迹对比 | `fig_s4_trajectories/`（`selection.csv` 为预先定好的选例） | `fig_s4_trajectories/render_compare.py` + `make_figs.py` |
| Fig. S5 覆盖随时间变化 | `fig_s5_time/` | 同上 |
| Fig. S6 更多多假设例子 | `fig_s6_hypotheses/`（`SELECTION_RULE.md` 先定） | `fig_s6_hypotheses/scripts/fig_s6.py` |
| Fig. S7 失败案例 | `fig_s7_failures/`（a 路径、b 曲线、c 起点在网格内） | `scripts/make_supp_figs_cpu.py`（b）+ `fig_s4_trajectories/make_figs.py`（a、c） |
| Fig. S8 种子稳健性 | `fig_s8_seeds/` | `scripts/make_supp_figs_cpu.py` |
| Fig. S9 覆盖率 vs 计算时间 | `fig_s9_compute/` | 同上 |
| Table S1–S10 | `tables_s/`（S4 = `table_uav/`） | `scripts/make_supp_tables.py`；S9 手写（每行注明出处） |
| 公式一节 | `formulas/METRICS.md`、`metrics_section.tex`（每条定义注明代码出处） | 手写 |

- 2026-11-20：新建 `fig/` 文件夹（补充材料定稿用的图）。`fig/fig1/` = 未见场景（Unseen-6）雷达图：AUC@20 / Coverage@20 / AUC@100 / Final 四张单图 + 一行预览，每张图一个统一的线性刻度，图上不标数字（`fig/fig1/make_fig1_radar.py`）。旧的 `fig_s1_radar/`（15 个场景、per-axis 刻度）保留作对照。
- 2026-11-20：补充材料 Fig. 1 定稿为 `fig/fig1/fig1_v1.{png,pdf}`（Unseen-6 雷达图：AUC@20 | AUC@100 | Final，每张图一个统一刻度）。
- 2026-11-20：补充材料 Fig. 1 定稿改为 `fig/fig1/fig1_v1.2`（环值透明背景）；Fig. 2 = `fig/fig2/fig2_v1.{png,pdf}`（只含未见场景：室外 Unseen-6 + 室内 HO-12 的覆盖曲线，一张图）。
- 2026-11-20：Fig. 2 改用 `fig/fig2/fig2_v2`（11.0 × 7.6 in，纵轴每 0.2 一格，密度同之前的 fig_s2_curves）；v1 是压缩版，保留。
- 2026-11-20：补充材料 Table 1 = `fig/table1/table1_v1.{tex,csv,png,pdf}`（Unseen-6 逐场景 AUC@20/50/100 + HO-12 逐楼层 AUC@20/50/100/150，平均行 = 主文 Table 1 v4）。Fig. 3（轨迹，平滑路径、无背景）渲染中。
- 2026-11-20：补充材料 Fig. 3 = `fig/fig3/fig3_v1.{png,pdf}`（6.875 × 8.95 in，10 个场景 × Ours / MAGICIAN；只画评估区域内的物体，路径用 teaser 同款 sweep 平滑；起点按 Cov@20 差值的中位数选，见 `fig/fig3/selection.csv`）；Table 1 当前版本 = `fig/table1/table1_v2`。
- 2026-11-20：Table 1 当前版本改为 `fig/table1/table1_v3`（按 AUC 时间点分大组，每组 5 个全称方法，斜排表头）。
- 2026-11-20：Table 1 v4 = 热力图版本（`fig/table1/table1_v4`，方案 A），v1–v3 是表格版本，都保留。
- 2026-11-20：Table 1 v5 = v2 版式 + 按时间点上色（@20 蓝、@50 绿、满预算琥珀；最好 = 深色 + 加粗），`fig/table1/table1_v5`。
- 2026-11-20：Table 1 维持 v5（用户：先这样）。Video 1 试做（Bridge s3、Barts s2；左 Ours、右 MAGICIAN；v1 跟随相机 + 地图逐步长出，v2 固定俯视 + 首次观测上色），脚本与输出在 `fig/video1/`。
- 2026-11-21：Table 1 改为 v6，只保留 AUC@20（`fig/table1/table1_v6`）：红 / 橙 / 黄底标前三名，最后一列为 Ours − 最强其他方法。Video 1 v1.1 = `fig/video1/video1_v1.1_{barts_s2,bridge_s3}.mp4`：只用 v1；室内跟随相机不再穿墙；真实规划时间；每段约 40 s。
- 2026-11-21：Table 1 v7（柔和蓝两档 + 粗体）和 v8（粗体 + 下划线）：只有 AUC@20，Ours 放最后，只标前两名。Video 1 v1.1 经用户认可，实现方法已存档，后期再扩展到其他场景。
- 2026-11-21：Table 1 当前版本 = v9（`fig/table1/table1_v9`）：v8 的细节修改，包括表头改为 Scene、分区标题简化、表下无文字、所有行等高、0.9 	extwidth。
- 2026-11-21：补充材料 Fig. 4 = K 消融逐 episode 散点（`fig/fig4/fig4_v1`，AUC@100；`fig4_v1_auc20`），Unseen-6 × 5 起点；均值与 Table 3 v4 一致。
- 2026-11-21：补充材料 Fig. 4 改为 v2：主文 Fig. 5 样式的精度–延迟图，范围是 Unseen-6，三格为 AUC@20 / AUC@100 / Final（`fig/fig4/fig4_v2`）。原 cvpr_results/fig/fig5 没有进正文。
- 2026-11-21：Fig. 3 改为 v2（`fig/fig3/fig3_v2`）：两行 × 三个例子（6 列），只用正文没出现过的 6 个场景，整页宽约 2.9 in 高。
- 2026-11-21：Fig. 3 改为 v3（标题只写场景名、去掉脚注、Liberty 视角转 30°）；Fig. 4 改为 v3（完整模型改用星形标记，图例上移，MAGICIAN 去掉 (beam)）。
- 2026-11-21：规划深度 1–5 与 GT 深度上限完成（`exp_d_depth_gt/FINAL_REPORT.md`），补充材料 Fig. 5 = `fig/fig5/fig5_v1`（指标对规划深度 + GT 参照）。
- 2026-11-21：Fig. 3 增加 v4（`fig/fig3/fig3_v4`）：每行两个例子 × 三行，6.875 × 6.48 in，可占一整页。
- 2026-11-21：Fig. 3 改为 v5（`fig/fig3/fig3_v5`）：只用 Unseen-6，起点按中位数规则，并排除正文已展示的起点；版式同 v4。
- 2026-11-22：Video 1 v3 = `fig/video1/video1_v3.mp4`：一个视频依次放 Barts s2、Manhattan Bridge s3、Neuschwanstein s0；顶部只有场景名，去掉全局时钟和右上角小字；底部说明拆成三段。
- 2026-11-22：Fig. 5 改为 v3（`fig/fig5/fig5_v3`）：去掉真实深度的绿色点，只保留规划深度 1–5。
- 2026-11-23：Fig. 3 v6：成功例 `fig/fig3/fig3_v6`（按结果挑选的 6 个例子，用对比视角）+ 失败例 `fig3_v6_failure`（Pantheon s0、Alhambra s3，单行）；失败原因诊断写在 fig3 README。
- 2026-11-23：Fig. 3 v7：成功例 `fig/fig3/fig3_v7`（Pantheon s2 换成 Neuschwanstein s1）+ 失败例 `fig3_v7_failure`（Colosseum s4 覆盖平台期，含可见性约束对照和覆盖曲线）。
- 2026-11-23：Fig. 3 失败例 v8（`fig3_v8_failure`）：删掉可见性约束一格，因为论文系统不使用它；失败原因改述为局限：只建模目标区域内部，框外遮挡物未被建模。
- 2026-11-23：Fig. 4 v4（一致性审计）：完整模型延迟改用正文 Table 2 的计时（3.37 s，EXP8-R2）；v2 / v3 是 EXP9 复测的 3.34 s。精度数值本来就与 Table 3 v4 / 论文一致。深度实验报告里的引用同步更正。
- 2026-11-23：Fig. 3 失败例 v9（`fig3_v9_failure`）：只保留两格轨迹，去掉覆盖曲线。
- 2026-11-23：Fig. 3 失败例 v10（`fig3_v10_failure`）：一行小图，左边 Colosseum s4，右边 MP3D QUCTc6BB5sX L0 S31（HO-12 中前期落后最多的一条；室内首次观测渲染为新做）。
- 2026-11-23：MP3D 行名统一为 "House k, floor j"（`scripts/supp_data.mp3d_names`，对照表 `mp3d_house_names.csv`）：Table 1 v10、Table S3（重新生成，其他表逐字节不变）、失败图 v10 的标题。扫描编码只在图注里出现一次。
- 2026-11-23：MP3D 命名改为 Fig. 2 的缩写（`supp_data.mp3d_label`，例如 `oLBMN L2 (Scene 1)`、`8194n L0 (Scene 2)`；对照表 `mp3d_floor_names.csv`）。涉及 Fig. 2 v3、逐场景表 v11（用户版式）、Table S3、失败图 v10 标题。当天的 "House k" 方案作废。
- 2026-11-23：失败图 v11（`fig/fig3/fig3_v11_failure`）：室内标题与表格使用同一命名函数（QUCTc L0）。
- 2026-11-23：Video 1 v4（v3 保留）：第三段由 Neuschwanstein s0（Ours Final 0.941 < MAGICIAN 0.944）换成 Eiffel Tower s4（按 `fig/video1/select_v4_segment.py` 预先写定的规则选出：AUC@20 0.510 vs 0.398，Final 0.946 vs 0.918，100 步 297 s vs 548 s）；先出 `fig/video1/video1_v4_part1.mp4`（只有这一段）；用户认可后合成 **Video 1 v5** = `fig/video1/video1_v5.mp4`（Barts s2 → Manhattan Bridge s3 → Eiffel Tower s4，其余同 v3）。
