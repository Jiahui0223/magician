# experiments/cvpr_results：Seen2Map（CVPR 2027）论文结果

| 目录 | 内容 |
|---|---|
| `fig/` | 论文的图和表（fig1–fig6、table1–table5）。每个子目录的 README 写明最终版和生成脚本。 |
| `fig/scripts/` | 共用的生成脚本和工具库，包括 `make_table*.py`、`make_fig3_v3.py`、`cvpr_lib.py`、`build_manifest.py` 等。 |
| `fig/experiments/` | 表格背后的实验：闭环跑分、室内基准、消融、计时、协议。见其 README。 |
| `supplementary/` | 补充材料：UAV 表、Table 1 完整对比、Table 1.1；以后的补充实验也放这里。 |
| `fisherrf_reproduction/`、`scone_baseline/` | 两个基线的复现。work_dirs 里当时的作业脚本写死了这两个路径，所以留在原处。 |

数据（episode 记录、渲染缓存）都在 `work_dirs/cvpr_results/`，这里只放代码、配置、报告和成品。

## 当前论文用的版本

| 图 / 表 | 最终版 | 生成脚本 |
|---|---|---|
| Fig. 1 teaser | `fig/fig1/layout/fig1_teaser_v6-1.*` | `fig/fig1/scripts/f1_compose_v53.py`（参数见 fig1 README） |
| Fig. 2 | `fig/fig2/fig2_v0_draft.png`（手绘草图） | – |
| Fig. 3 覆盖率曲线 | `fig/fig3/fig3_v3.*` | `fig/scripts/make_fig3_v3.py` |
| Fig. 4 多假设深度 | `fig/fig4/fig4_v8/`（备选 `fig4_v7_final/`） | `fig/experiments/ablation_qualitative/scripts/fig4/fig4_v8.py` |
| Fig. 5 精度–延迟 | `fig/fig5/fig5_accuracy_latency_tradeoff.*` | `fig/experiments/ablation_qualitative/scripts/table3_fig5/make_fig5.py` |
| Fig. 6 覆盖对比 | `fig/fig6/fig6_v5/` | `fig/experiments/ablation_qualitative/scripts/fig6_v5/f6v5_compose.py` |
| Table 1 主表（未见场景） | `fig/table1/table1_v4.*`（全部场景：`table1_v4_all.*`） | `fig/scripts/make_table1_v4.py` |
| Table 2 效率 | `fig/table2/table2_v3.*` | `fig/scripts/make_table2_v3.py` |
| Table 3 假设规划 | `fig/table3/table3_hypothesis_planning_v4.*` | `fig/experiments/ablation_qualitative/scripts/table3_fig5/make_table3_v2.py` |
| Table 4 条件消融 | `fig/table4/table4_v5.*` | `fig/experiments/ablation_qualitative/scripts/table4/make_table4_v5.py` |
| Table 5 多假设 | `fig/table5/table5_v4.*` | `fig/scripts/make_table5_v4.py` |

## 2026-11-18 整理

### 旧位置 → 新位置

| 旧位置 | 新位置 |
|---|---|
| `table1/`（闭环实验底座） | `fig/experiments/closed_loop/` |
| `exp7/` | `fig/experiments/mp3d_uav/` |
| `exp9_ablation_qualitative/` | `fig/experiments/ablation_qualitative/` |
| `efficiency/` | `fig/experiments/efficiency/` |
| `manifest/` | `fig/experiments/protocol/manifest/` |
| `protocol_audit/` | `fig/experiments/protocol/audit/` |
| `scripts/` | `fig/scripts/` |
| `fig/table_uav/` | `supplementary/table_uav/` |
| `fig/compare_full_v2/` | `supplementary/table1_full_comparison/` |
| `fig/table1_1/` | `supplementary/table1_1/` |

### 路径修改

代码、配置和文档里所有引用都已改成新路径。`work_dirs` 里历史运行日志记录的是当时的路径，未改。

### 旧版本

旧版本、候选、草稿都已移到 `work_dirs/archive/cvpr_results_cleanup_20261118/`，清单是 `MANIFEST.tsv`。

### 验证

整理后重新生成所有当前图表，与整理前逐字节（csv / tex）、逐像素（png）对比，详见 `fig/experiments/CLEANUP_2026-11-18.md`。
