# 规划深度消融 + GT 深度上限（2026-11-21，用户批准）

**目的：**
- 规划深度：回答"为什么是两步、更深是否更好"。
- GT 深度上限：在规划器不变的前提下，量化生成预测离完美预测还有多远。

**共同设置：** 论文模型 V3-T0，Unseen-6 × 5 个官方起点；官方覆盖率回放，输出 canonical 记录。

## 运行

| 模型 id | 内容 | 协议 |
|---|---|---|
| V3-T0-DEPTH3-B3 | 深度 3，每根保留 3 条 | 冻结 D-v1 `d_config.yaml` 策略 d2，`sim_out_d.py`，T0 权重 |
| V3-T0-DEPTH4-B3 | 深度 4，beam 3 | D-v1 策略 d4 |
| V3-T0-DEPTH5-B3 | 深度 5，beam 3 | `configs/pd_config.yaml`（PD-v1）= D-v1 原文加一条 d5 |
| （复用）V3-T0-K4D1 | 深度 1 = 正文 Table 4 One-Step K = 4 | KD-v1 depth1 |
| （复用）V3-T0-D1 | 深度 2 = Seen2Map | D-v1 d1 |
| V3-T0-D1-GTOFF | 回归：GT 旁路开、模型预测 → barts s0 必须与 Table 1 逐位一致 | DGT-v1 |
| V3-T0-D1-GT | 两步规划 + 真实深度 | DGT-v1，D-v1 d1 |
| V3-T0-DEPTH1-GT | 一步规划 + 真实深度 | DGT-v1，KD-v1 depth1 |

## GT 旁路（DGT-v1）

**模拟器一侧**（`scripts/sim_out_dgt.py`）：
- 每步对"合法候选 + 每个候选的全部网格邻居"渲染真实首次命中距离，原子写入 `gtside/<tag>/gt_t<t>.npz`。
- 渲染器是 Experiment C 的 `t11_labels.Renderer`（完整场景 OBJ × 10，64 × 114 打分射线，jitter 0）。

**规划器一侧**（`scripts/dgt_hook.py`，在 `d_policy.install` 之前包住 `v2_plan_core.score_state`）：
- 每个请求的视角必须在旁路文件中**唯一精确匹配**（1e-9），否则 STOP，不会退回模型。
- **on**：t\* 在射线 tmax 处截断（同 Experiment A / C 的 GTD 规则），K 份相同拷贝代替生成样本；其余（D 搜索、value_cov、并集、`m_score.choose`）不变。
- **off**：匹配后运行冻结的打分。

**门控：** GT 两组只在回归记录存在、且没有 `DGT_REGRESSION_FAIL` 时才会被认领（`supp_import.py` 写入 `bitwise_equal_table1`）。

## 执行

- **队列：** `scripts/supp_worker_v6.sh` / `supp_run_node_v6.sh`。gpu118 + gpu113（job 3555377），每卡 2 个 worker（MAXJ 2），CAPS（每进程 2 线程），按显存预留认领。
- **任务列表：** `jobs/all.txt`，151 条，顺序为回归 → 深度 5 → GT → 深度 4 → 深度 3。

## 预先定好的分析（跑完不改）

- **指标：** AUC@20 / AUC@100 / Final。
- **配对差：** 与深度 2（Seen2Map）比，场景 bootstrap 10,000 次，seed 0。
- **每步决策时间：** 取闭环规划器日志的中位数，因为这次是共享 GPU（每卡 2 个进程），所以只作相对比较，并注明。
- **图：** 补充材料 Fig. 4 加深度轴和 GT 上限参考线，另加一张小表。
