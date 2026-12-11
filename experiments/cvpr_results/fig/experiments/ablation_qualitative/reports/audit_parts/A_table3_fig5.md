# A. Table 3（K × 规划）与 Figure 5（精度–延迟）资产审计

审计于 2026-11-11 19:30，只读。数字来自 `fig/table3/*.csv`、`manifest/episodes.csv`、`table1/MODEL_REGISTRY.yaml`、`efficiency/` 与 `efficiency/exp8_r2/`。

## A1. 现有 Table 3（KD-v1，2026-11-10 overnight）

| 配置 | 方法 ID | episode | AUC@20 / 50 / 100 / Cov@20 / Final | 状态 |
|---|---|---|---|---|
| One-Step Coverage，K=1 | V3-T0-K1D1 | 70/70 | 0.390 / 0.606 / 0.737 / 0.612 / 0.886 | **REUSED_VERIFIED** |
| One-Step Coverage，K=4 | V3-T0-K4D1 | 70/70 | 0.399 / 0.609 / 0.740 / 0.621 / 0.889 | **REUSED_VERIFIED** |
| CDGR，K=1 | V3-T0-K1D2 | 70/70 | 0.420 / 0.631 / 0.756 / 0.649 / 0.900 | **REUSED_VERIFIED** |
| CDGR，K=4 | V3-T0-D1（= Table 1 主行） | 70/70 | 0.420 / 0.633 / 0.763 / 0.646 / 0.911 | **REUSED_VERIFIED**，与 Table 1 同一组 episode |
| One-Step，K=2 / K=8 | — | 0/70 | — | **缺失 → NEWLY_RUN** |
| CDGR，K=2 / K=8 | — | 0/70 | — | **缺失 → NEWLY_RUN** |
| K=1 噪声复现（噪声图 1 / 2 / 3） | V3-T0-K1D{1,2}-N{1,2,3} | 各 70/70 | 见 `table3_k1_noise_replicates.csv` | REUSED_VERIFIED（补充材料：K=1 对噪声的敏感度） |

**协议核对（与 EXP9 §2 逐条对照）**
- **checkpoint：** 全部为 V3-T0 EMA@40K，sha256 7ed0ddd7…；`ablation_manifest.csv` 逐行记录，T0 无 cross-attention。
- **One-Step 的打分：** `kd_config.yaml` 中 policy depth1 = D-v1 `d_one_step`，即 K 个样本 `h_policy.value_cov` 之和的均值（λ = 0）。这与 CDGR 用的是同一个 novel-coverage 打分函数，同一个第一层候选集，**不是** H0 DistP1，也没有用 GT depth。✓
- **CDGR：** 冻结的 D-v1 policy d1，同一个 `d_config.yaml`（sha 与 Table 1 相同），对每个 k 先取两视角 union 再在 k 之间平均；只执行第一步，不构造虚拟 TSDF。✓
- **噪声是嵌套的：** 第 k 张噪声图 = seed_key(scene, start, rep, t_r, k)，同一状态下所有候选共用。K=1 用的就是 K=4 那组里的第 0 张。✓
- **重复性校验：**
  - overnight 做过回归：K4 深度 2 与 V3-T0-D1 liberty_s0 逐位一致；K4 深度 1 换 T1 权重后与 V3-H1 逐位一致（`work_dirs/cvpr_results/overnight_20261110/regression`）。
  - `validate.py` gate 4 全部 PASS（2026-11-11 19:05 重跑：27/27）。
- **场景与起点：** 14 个场景 × 5 个官方起点，100 步，MAGICIAN 官方覆盖，先场景内平均、再场景等权。和 Table 1 一致。✓
- **注意：** `table3_ablation.csv` 中 `planner_decision_s_per_step_shared_gpu` 是在共享 GPU 上测的，**不能**用作 Figure 5 的延迟（INVALID for Fig. 5）。

## A2. 新增 K=2 / K=8 的实现方式（只改允许的 K 集合）

- 冻结文件不改：`scripts/table3/kd_policy.py`、`kd_out_planner.py`、`sim_out_kd.py` 的 sha 都记录在 Table 3 manifest 中。
- 在 `fig/experiments/ablation_qualitative/scripts/table3_k/` 下复制出 kd9 版本，`diff` 只有三处：
  1. 允许的 K 集合由 {1, 4} 改为 {1, 2, 4, 8}；
  2. 因目录变深，相对路径多了一层；
  3. depth-1 配置直接指向冻结的 `table3/kd_config.yaml`。
- 嵌套噪声自动成立：K=2 用第 0、1 张；K=8 的前 4 张就是 K=4 的那 4 张。
- **上线前的两个闸门（19:24 已在 gpu115 上运行）：**
  1. kd9 K4/深度 2 重跑 liberty_s0，必须与 V3-T0-D1 的 100 步执行键逐步一致；kd9 K1/深度 1 必须与 V3-T0-K1D1 一致。
  2. K8 在 dunnottar 上跑 12 步，确认显存。K4 时规划器峰值已达 30.5 GB，K8 若超过 46 GB，要先验证分块方案与一次性计算的分数一致，才能启用。
- **规模：** 4 个配置 × 70 条 = 280 条闭环 episode，按 Table 1 流程处理：闭环 → 官方覆盖重放（逐位一致）→ 规范记录。用于 K 噪声敏感度的 K=2 复现是可选项，等主行完成后再定。

## A3. Figure 5 的计时资产

| 来源 | 内容 | 硬件 / 口径 | 状态 |
|---|---|---|---|
| EXP8 E3（`efficiency/tables/E3_scaling.*`） | R1–R4（K1D1 / K4D1 / K1D2 / K4D2）决策延迟中位数 0.31 / 0.56 / 0.98 / 2.78 s | 独占 L40S，**仅 2 条轨迹**（redeemer、eiffel） | 只作参考：样本与 R2 不同 |
| EXP8-R2 集合 P（`efficiency/exp8_r2/tables/D_latency_by_run.csv`） | K4D2 在 14 条 V3-T0-D1 轨迹上，决策延迟中位数 3.26 s | 独占 L40S，t = 10..99，1,260 个决策 | **REUSED_VERIFIED**（K4+CDGR 点） |
| EXP8-R2 集合 Q | MAGICIAN beam 在同样 14 条轨迹、同样状态上，中位数 5.98 s | 同上 | **REUSED_VERIFIED**（MAGICIAN 灰点；AUC 取 Table 1 All-14） |
| Table 3 的耗时列 | 共享 GPU | — | INVALID for Fig. 5 |

**Figure 5 的计时方案：** 其余 7 个配置（K1/2/8 × 两种规划，加 K4 One-Step）都在**同一批 14 条 V3-T0-D1 轨迹**上，用与 EXP8-R2 完全相同的驱动、独占 GPU、t = 10..99 重放。这样 8 个点的延迟来自同一组状态。AUC 来自 Table 3 的 70 条闭环 episode。两者的样本群不同（计时为 14 条代表性轨迹，精度为 70 条闭环），caption 中会写明。

## A4. 旧 `fig/fig5` 的编号冲突

- `fig/fig5/` 现在是旧的逐场景 AUC@20 雷达图和差值条形图（overnight Fig. 5），**不是** EXP9 要的 Accuracy–Latency Figure 5（执行文件 §8 已说明）。
- 处理方式：整体移入 `fig/fig5/archive/radar_20261110/` 并记录 SHA256，不删除；新 Figure 5 通过验证后才放到 `fig/fig5/`。
- `run_all.sh` 中的 `make_figures.py` 也会写 fig5，需要改为写到 archive 路径，否则会覆盖新图。待处理。
