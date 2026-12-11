# EXP9 Stage 0 — 资产审计（2026-11-11 19:50，只读）

审计在 CPU 上完成，没有清理、重命名或覆盖任何旧文件。真实项目根路径为 `/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/experiments/cvpr_results/`；`/bsuhome/jiahuizhang/scratch/...` 是同一目录的另一条路径，不是另一份副本。

逐项证据在三份分报告中：
- `audit_parts/A_table3_fig5.md`：Table 3 / Fig. 5，本人完成；
- `audit_parts/B_table4.md`：Table 4，agent 完成；
- `audit_parts/C_fig4_fig6.md`：Fig. 4 / Fig. 6，agent 完成。

资产逐行清单见 `manifests/asset_manifest.csv`。

## 复用矩阵

| 产物 | 来源（路径） | checkpoint / 模型 | 场景 / 协议 | 状态 | 决定与理由 |
|---|---|---|---|---|---|
| Table 3：One-Step K1 / K4，CDGR K1 | `table1/episodes/V3-T0-K1D1`、`V3-T0-K4D1`、`V3-T0-K1D2`（各 70 条） | V3-T0@40K（sha 7ed0ddd7…） | All-14 × 5 起点 × 100 步，官方覆盖；One-Step = 同一个 `value_cov`（KD-v1 depth1），**不是** H0 DistP1 | **REUSED_VERIFIED** | 冻结 manifest 中逐行有 sha、K、深度、噪声偏移；`validate.py` gate 4 PASS（2026-11-11 19:05） |
| Table 3：CDGR K4 | `table1/episodes/V3-T0-D1`（70 条） | 同上 | 同上 | **REUSED_VERIFIED** | 就是 Table 1 主行：0.420 / 0.633 / 0.763 / 0.646 / 0.911，复算一致 |
| Table 3：K1 噪声复现 N1–N3（两种深度） | `table1/episodes/V3-T0-K1D{1,2}-N{1,2,3}` | 同上 | 同上 | REUSED_VERIFIED | 放补充材料，用来说明 K=1 对噪声的敏感度 |
| Table 3：K2、K8（两种规划） | 不存在 | — | — | **缺失 → NEWLY_RUN（运行中）** | 新代码 kd9 只改了允许的 K 集合；两条回归 101/101 逐步一致；K8 在 dunnottar 上峰值 30.5 GB |
| 旧 `fig/table3/`（4 格 + 效应表） | `scripts/make_tables.py` table3() | 同上 | 同上 | 数据 REUSED；版式会被新表取代 | 新表叫 `table3_hypothesis_planning.*`；旧文件挪到 `archive/` |
| Fig. 5 计时：K4D2，14 条轨迹 | EXP8-R2 集合 P | 同上 | 独占 L40S，t = 10..99 | **REUSED_VERIFIED**（作对照） | 同一驱动；EXP9 在 gpu114 上又重测一遍做一致性检查 |
| Fig. 5 计时：R1–R4（2 条轨迹） | EXP8 E3 | 同上 | 独占 L40S | 只作参考 | 样本只有 2 条，与 R2 的 14 条不同 |
| Table 3 耗时列 | `table3_ablation.csv` | — | 共享 GPU | **INVALID for Fig. 5** | 共享 GPU 计时被污染 |
| MAGICIAN 计时 | EXP8-R2 集合 Q（与 P 同状态、同硬件） | 官方权重 | 同上 | REUSED_VERIFIED | Fig. 5 中的灰点；AUC 取 Table 1 All-14 |
| 旧 `fig/fig5/`（逐场景 AUC@20 雷达图 / 差值图） | `make_figures.py` fig5() | — | All-14 | 不是新 Fig. 5 | 编号冲突，整体挪到 `fig/fig5/archive/`，记录 SHA256 |
| Table 4：Full RayForge | = V3-T0-D1（70 条） | T0 | All-14 | **REUSED_VERIFIED** | 训练和评估都与 Table 1 主行相同 |
| Table 4：Explicit-only / Latent-only | 不存在（XA 是注意力变体，XB 是推理时干预或减半数据，都没有动条件分支） | — | — | **缺失 → 需要新训练（BLOCKED until GPU）** | 按 T0 配方重训：40K 步、4 卡、seed 0；子类实现，不改冻结核心；代码在写（CPU） |
| Fig. 4 户外：K=4 样本 + GT 下一步深度 + 候选位姿 | `work_dirs/cvpr_results/overnight_20261110/intermediates/fig4/*.npz`（180 个状态） | T0 + 冻结噪声键 | 6 场景 × 5 起点 × t = 0..50 | **REUSED_VERIFIED** | 180/180 状态通过 3 个精确性检查（grid hash；逐样本 `h_value_k` 等于规划器日志；下一步就是执行的候选） |
| Fig. 4 户外：partial 3D + 候选位姿面板 | 不存在 | — | — | **RECOMPUTE_FROM_RAW（CPU）** | 用 svc t0..t 的 `sample_points` 加视锥绘制 |
| 旧 `fig/fig4/panels/` 中 bannerman s1 t0、alhambra s2 t40 | 修正前遗留 | — | — | **INVALID** | 起点在网格内部 |
| Fig. 4 室内：每样本深度 | 不存在（`planner.jsonl` 只记 D1 分数） | — | — | **NEEDS_GPU_SINGLE_STATE** | 照 `d_in_planner` 链路做单状态回放（逐步核对 D1 分数），GT = svc t+1 的真实观测 |
| Fig. 6 户外：step-20 逐点已观测掩码 | svc（70 + 70 条齐全）+ GT 点（14 个场景的 start 0 齐全；8 个场景的 start 1–4 缺） | — | 官方 / mono 覆盖 | **RECOMPUTE_FROM_RAW（CPU，mono）** | 38/38 个 episode 的逐点 mono 重算与存储值 `coverage_mono[20]` 逐位相等；official 的逐点掩码（每格封顶）需要 GPU 重放 |
| Fig. 6 室内：C_obs 逐点掩码 | EXP7 svc + 每层 30 万 GT 点 | — | C_obs | **RECOMPUTE_FROM_RAW（CPU）** | 88/88 个 episode 重算与存储值逐位一致 |
| Fig. 6 渲染代码 | Fig. 2 `s2_stage1_map.py` 的渲染 / 轨迹 / 视锥部分；EXP5 `t11_viz` / `t12_viz` 顶视图 | — | — | 部分复用 | `s2` 的"已观测"定义不能原样用：没有 70 单位量程过滤，用的是全部像素而不是 10% 样本，统计的是屏幕像素而不是 GT 点 |
| Fig. 1 / 2 / 3，Table 1 / 2 | `fig/fig1`（不存在）、`fig/fig2`、`fig/fig3`、`fig/table1`、`fig/table2` | — | — | 不动 | 执行文件 §0.3 |

## 重要发现

1. **Table 3 现有 4 格可以直接复用**，只缺 K2 / K8 的 4 行，共 280 条闭环。19:30 已开跑，见 STATUS.md。
2. **Table 4 没有任何现成的消融**，两个变体都要从零训练：约 128 GPU 时训练，加约 15 GPU 时闭环。在已训练的 T0 上把条件通道置零只能算推理扰动诊断，不能填进 Table 4。
3. **Fig. 4 的 K=4 假设大多几乎一样。** 已知射线上，4 个样本在 180/180 个状态中都完全相同；差异只出现在 UNKNOWN 区域，合格状态中"命中与否不一致"的射线比例中位数只有 5.5%。画图时要按事先写定的规则选例，并在图注里如实写出这个统计，不能修图制造差异。
4. **Fig. 6 不能直接用 Fig. 2 的"已观测"掩码**，必须按评价器的定义（GT 点）重算。户外的 mono 定义可以在 CPU 上精确重算；official 定义有每格封顶，逐点掩码需要 GPU 重放。
5. **起点在网格内部的 4 个官方起点**（alhambra:2、bannerman:1、neuschwanstein:2/4），以及 pantheon s2 中后段的 RAYSCOUT 轨迹，都不进入定性图的候选池。
