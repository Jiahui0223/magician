# fig/experiments：论文表格背后的实验（2026-11-18 整理）

这里放跑实验的代码、配置、实验记录和审计文档。论文用的成品图表在上一级的 `fig/fig*`、`fig/table*`。实验数据（episode 记录、日志、渲染缓存）都在 `work_dirs/cvpr_results/`。

| 子目录 | 原位置 | 内容 | 供哪些图表使用 |
|---|---|---|---|
| `closed_loop/` | `cvpr_results/table1/` | **所有方法的闭环实验底座**，详见下文 | Table 1–5 的全部闭环数字 |
| `mp3d_uav/` | `cvpr_results/exp7/` | MP3D-150 室内基准和 UAVScenes 实验：清单、校验后的 episode 表、运行脚本、报告 | Table 1 室内列、UAV 表（`supplementary/table_uav`） |
| `ablation_qualitative/` | `cvpr_results/exp9_ablation_qualitative/` | 消融与定性图，详见下文 | Table 3、4，Fig. 4、5、6 |
| `efficiency/` | `cvpr_results/efficiency/` | EXP8 / EXP8-R2 计时，每种方法独占一张 L40S，原始计时在 `exp8_r2/` | Table 2、Fig. 5 |
| `protocol/` | `cvpr_results/manifest/`、`protocol_audit/` | 评测协议，详见下文 | 全部 |

**`closed_loop/` 的内容：**

- 模型登记表 `MODEL_REGISTRY.yaml`、场景登记表 `SCENE_REGISTRY.yaml`、冻结配置 `FROZEN_CONFIG.yaml`；
- 作业配置 `configs/`；
- 运行与排队脚本：`scripts/t1_queue.sh`、`run_t1.sh`；
- 导入与校验脚本：`import_episodes.py` 把 episode 写入 `work_dirs/cvpr_results/table1/episodes/`，`t1_out_cov.py` 回放官方覆盖率；
- 协议与审计文档 `PROTOCOL.md`、`*_AUDIT.md`、`TABLE1*.md`（Table 1 第一版的记录）。

**`ablation_qualitative/` 的内容：**

| 位置 | 内容 |
|---|---|
| `scripts/table3_fig5/` | Table 3 与 Fig. 5 的生成脚本 |
| `scripts/table3_k/`、`scripts/table3_k2/` | K 消融的闭环运行 |
| `scripts/table4/` | 条件消融的闭环运行与 Table 4 生成 |
| `scripts/fig4/` | Fig. 4 的选样、渲染与排版 |
| `scripts/fig6*/` | Fig. 6 各版本的掩码、渲染与排版，v5 为当前版 |
| `configs/`、`manifests/` | 运行配置与选样清单 |
| `reports/`、`STATUS.md` | 实验记录 |

**`protocol/` 的内容：**

- episode 清单与来源 `manifest/`，含 `episodes.csv`、`protocol.json`、`provenance.json`；
- 官方协议审计 `audit/`，含起点、评测函数、训练数据对比；
- 模型审计协议 `CVPR_V3_Model_Audit_Protocol.md`；
- 11-16 的表格汇总 `TABLES_SUMMARY_2026-11-16.md`。

整理记录（移动、路径修改、验证）见 `CLEANUP_2026-11-18.md`。
