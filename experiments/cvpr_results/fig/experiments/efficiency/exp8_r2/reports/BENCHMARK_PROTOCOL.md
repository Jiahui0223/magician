# EXP8-R2 测量协议（2026-11-11 16:40 定稿，写于任何 R2 结果汇总之前）

本协议在 EXP8（`../report/BENCHMARK_PROTOCOL.md`）的基础上扩展。冻结对象不变：
- RAYSCOUT = V3-T0@40K（sha256 7ed0ddd7…）+ D1，K = 4，Euler 10 步，R10，两步 CDGR，bf16；
- MAGICIAN = 官方 e697009 核心，beam 10 × 10，fp32，官方权重 trained_macarons.pth。

没有修改任何 checkpoint、模型、候选动作、搜索宽深、覆盖评价器或规划策略。

## 1. 与 EXP8 的关系
- R2 **重新完整测量**室外 14 个场景（起点 0）和室内 22 个楼层（每层第一个起点）。旧 EXP8 的数据（室外 7 条、室内 8 条）**不并入** R2 统计，只用于复现性对照：同一轨迹新旧中位数相比。
- 驱动、规划器子进程、计时字段与 EXP8 完全相同。R2 只加了两个薄封装：`r2_replay_out.py` / `r2_replay_in.py`，用来从 canonical record 或 EXP7 manifest 解析源轨迹目录，以及新增的"按方法自己轨迹重放"。
- 硬件：每个作业独占 1 张 NVIDIA L40S，作业内顺序执行，同一时刻只有 1 个规划器进程。作业日志逐次记录节点负载，以及开跑前该 GPU 上的进程数（应为 0）。

## 2. 重放集合
| 集合 | 室外（Macarons++，100 步） | 室内（MP3D-150，150 步） | 用途 |
|---|---|---|---|
| P：RAYSCOUT 自己的轨迹 | OURS-K4D2，14 条 | OURS-PROF，22 条（带同步计时器，EXP8 测得开销 < 1%） | 配对延迟；RAYSCOUT 的 E_cov / 到达阈值时间 |
| Q：MAGICIAN 在 RAYSCOUT 轨迹上 | MAG-B，14 条 | MAG-B，22 条 | 配对延迟：同一观测序列、同一步 |
| M：MAGICIAN 自己的轨迹 | MAG-B，14 条 | MAG-B，22 条 | MAGICIAN 的 E_cov / 到达阈值时间 |

- **确定性核对：** P 与 M 必须逐步选出与闭环记录相同的动作（picks_equal = T/T），否则该条标为无效。Q 选出不同动作是预期的。
- **为什么 M 在室外"重放"不算估计：** 重放的是同一条真实 episode 的同一观测序列，决策逐位相同，只把 GPU 换成独占卡。因此逐步计算时间就是该 episode 自身计算量的直接测量，标记为 **Directly measured（独占 GPU 重放，决策与闭环逐位一致）**。闭环当时的逐步时间是在共享 GPU 上测的，不用。

## 3. 计时口径（与 EXP8 相同）
| 口径 | RAYSCOUT | MAGICIAN |
|---|---|---|
| 决策延迟（Plan） | 室外：`decision_s − p1_s`；室内：`decision_s − eff.map_update_s` | `occ_s + novelty_s + beam_s` |
| 在线计算周期（Online cycle，C4） | `decision_s`（地图更新 + 表示更新 + 预测 + 规划 + 选择） | `decision_s`（observe + plan） |

- 不含：仿真渲染、GT 覆盖评价、物理运动、日志与绘图、模型加载（boot）。
- 已知的不对称：RAYSCOUT 的 `decision_s` 含读取服务记录（npz）。MAGICIAN 的记录读取发生在 `step()` 之外，不计入。这对 RAYSCOUT 不利，在报告中用往返墙钟交叉核对。
- 统计窗口（延迟表）：室外 t = 10..99，室内 t = 10..149，与 EXP8 相同。每条轨迹决策数相同，所以合并中位数 / P95 本身就是场景等权；另报告"各场景中位数的均值"。
- 峰值显存：RAYSCOUT 取规划器进程 `max_memory_allocated`；MAGICIAN 取进程报告值。报告跨轨迹的中位数和范围。

## 4. 单候选微基准（C1 / C2）
- **状态：** 两方法使用同一批真实状态（都重放 RAYSCOUT 轨迹，微基准在该步真实决策之后运行，不改变决策；驱动核对 picks）。
- **室外 4 条：** 按冻结场景顺序每隔 4 个取 1 个，即 dunnottar、redeemer、alhambra、barts，起点 0。步 15 / 45 / 85，对应 early / middle / late。
- **室内 4 条：** 22 层按网格单元数排序，取第 0 / 7 / 14 / 21 位，即 EU6Fwq7SyZv_L0_S34、oLBMNvg9in8_L1_S36、QUCTc6BB5sX_L0_S31、Z6MFQCViBuw_L0_S6。步 20 / 75 / 140。
- **测量方法：** 每项先跑 10 次不计时预热，再计时 100 次；每次调用前后 `torch.cuda.synchronize()`；batch size 1；候选按 j = rep mod n 轮换。共享项（占用场、历史 novelty）测 10 次；批量吞吐测 20 次。
- **RAYSCOUT 测量项：**
  - `gain_only_k1`、`gain_only_k4`：已解码深度 → 点 → 规划域掩码 → KD-tree novelty 查询（eps 1.0）→ 体素去重（cell 1.0）→ 加权归约，即冻结的 `h_policy.value_cov`；
  - `kdtree_build`：每步共享；
  - `pred_gain_k4`、`pred_gain_k1`：单候选的射线 + 显式几何 + 潜变量采样 / Ray Encoder + Rectified Flow 10 步 + 深度解码 + 覆盖评分，附各阶段中位数；
  - `batched_all_legal_k4`：views/s。
- **MAGICIAN 测量项：**
  - `shared_occupancy`、`shared_history_nov`：共享初始化；
  - `gain_only_prebuilt`：gs 相机预建，只含 Gaussian 渲染 + 官方增益归约，对应论文最窄口径；
  - `gain_only`：再加相机构建；
  - `render_only`；
  - `candidate_full`：beam 内一次完整候选扩展，再加可见性测试和 novelty 更新。
- 两方法的"覆盖评分算子"定义不同，只报告各自实现下的单候选延迟，**不视为同一算子**。

## 5. Coverage Gain per Compute Minute（Task E）
- 每条 episode：`E_cov = 60 × (C_T − C_0) / Σ_{t=0}^{T−1} cycle_t`，单位为覆盖率 / 计算分钟；另以 ×100 给出 pp/min。
- C 取 canonical record：室外为官方覆盖 `coverage_official[0..100]`，室内为 `coverage[0..150]`。cycle_t 来自自身轨迹的独占 GPU 重放（集合 P / M），**含 t = 0..9**。
- 先逐 episode 计算，再按场景 / 楼层等权平均（每个场景 / 楼层 1 条 episode）。
- 95% CI：场景 / 楼层 bootstrap，10,000 次，seed 0；同时给出配对差的 CI。
- 敏感性：另报去掉 t = 0 的结果，因为首步含进程内首次 CUDA 调用开销。

## 6. Time to Target（Task F）
- **阈值集合（预先确定）：** {30, 40, 50, 70, 80, 90}%，两个环境相同。
- 第一次达到阈值的步 s 满足 C[s] ≥ 阈值；累计计算时间 = Σ_{t<s} cycle_t。未达到的 episode 记为 censored，步数和时间取预算上限，不丢弃。报告成功率。
- **主阈值规则（与哪个方法占优无关）：** 在重放集合中，两种方法成功率都 ≥ 80% 的最高阈值。室内、室外分别确定。若没有满足条件的阈值，Time to Target 移到补充材料，只报告成功率。
- **说明：** 写这条规则时，已知 Table 1 / EXP7 的平均 Final（室外两方法约 0.91，室内 0.70 对 0.54），也已知 EXP8 的室外阈值统计。规则据此写成"按两方法共同成功率选"，而不是按哪个阈值差距最大来选。
- 报告：每个阈值的步数中位数、累计计算时间中位数（censored 按上限计入）、成功率；配对差只在两方法都成功的场景上计算。

## 7. Coverage vs Compute（Task G，补充材料）
- 每条 episode 的点：(Σ_{t<s} cycle_t, C[s])，s = 0..T。按阶梯函数取值：每步完成时更新覆盖率，不在步之间插值。
- 截断：统一截到所有 episode（两方法、同一环境）总计算时间的最小值 τ_min，不外推到未运行的时间段。网格上取场景等权平均。
- 横轴是在线计算时间，**不是**无人机物理探索时间。

## 8. 标签
每个数字标注为以下之一：
- **Directly measured**；
- **Replay-based estimate**：固定状态计时外推到 episode，例如"步数 × 中位延迟"；
- **Incomplete**；
- **Not comparable**：如论文报告的 0.002 s 与我们的单候选测量，GPU 和口径都不同。
