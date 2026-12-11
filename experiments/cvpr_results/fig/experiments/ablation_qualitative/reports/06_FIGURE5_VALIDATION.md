# 06 — Figure 5：精度–决策延迟（K × 规划器）验证

生成于 2026-11-12 00:35（CPU）。图与数据由 `scripts/table3_fig5/make_fig5.py` 生成，所有数字来自 `fig/table3/table3_hypothesis_planning.csv`（精度）和独占 GPU 重放日志（延迟），没有估计值。

## 1. 产物

- `experiments/cvpr_results/fig/fig5/fig5_accuracy_latency_tradeoff.{pdf,png,csv}`：双面板 (a) AUC@20、(b) AUC@100 对决策延迟中位数（对数轴）。橙色 = Ours（实心圆 + 实线 = CDGR，空心菱形 + 虚线 = One-Step，标注 K），黑描边 = 完整模型（K = 4 + CDGR），灰方块 = MAGICIAN beam。横向误差线 = 决策延迟 IQR，纵向 = AUC 的场景 bootstrap 95% CI。
- 辅助：`fig5_timing_per_run.csv`（每条重放：主机、GPU、步数、picks、中位数 / IQR、峰值显存、开跑前 GPU 进程数、负载）、`fig5_vs_magician_paired.csv`（每格 − MAGICIAN 的场景配对差）、`fig5_checks.csv`、`fig5_caption.txt`。CSV 里另有 Pareto 标记（只按点估计，未画）。
- 旧版雷达图 Fig. 5（5 个文件）原样移到 `fig/fig5/archive/radar_20261110/`（`SHA256SUMS` + README）。`make_figures.py` 不再写 `fig/fig5`（雷达只在 `--legacy-radar DIR` 时写到指定目录）；`run_all.sh` 改为调用 `make_table3.py` / `make_fig5.py`。

## 2. 测量协议

| 项 | 内容 |
|---|---|
| 精度（y） | Table 3 每格 All-14：14 场景 × 5 官方起点 × 100 步 = 70 条闭环 episode，场景等权；CI = 场景 bootstrap（10,000 次，seed 0）。MAGICIAN = Table 1 MAG-B All-14（同 70 个起点，同一 CI 方法） |
| 延迟（x） | 同一批 14 条 V3-T0-D1 轨迹（每场景起点 0）的独占 GPU 重放，EXP8-R2 驱动（`table3_k/r9_replay_out.py` → `efficiency/scripts/eff_replay.py`），窗口 t = 10..99，每配置 14 × 90 = 1,260 次决策 |
| 决策延迟定义 | 与 EXP8 / EXP8-R2 相同：Ours = 规划器 `decision_s − p1_s`（从地图状态可用到选出动作：几何、GeoAnchor 刷新、第一层生成、One-Step / CDGR 打分、选择）；MAGICIAN = `occ_s + novelty_s + beam_s`。用冻结的 `eff_analyze.load_run` 读取 |
| 统计量 | 点 = 1,260 次决策的合并中位数（每条轨迹决策数相同，所以合并即场景等权）；误差线 = 合并 IQR（第 25–75 百分位） |
| 硬件 | Ours 8 个配置：gpu114，NVIDIA L40S，每进程独占一张卡（GPU0：K1D1/K2D1/K4D1/K8D1；GPU1：K1D2/K2D2/K4D2；GPU2：K8D2），每个 worker 绑 12 核，112 次重放开跑前该卡上 GPU 进程数均为 0。MAGICIAN（EXP8-R2 集合 Q）：gpu117，L40S，同样 14 条轨迹、同样 t = 10..99 |
| 样本群 | **计时 14 条轨迹 ≠ 精度 70 条闭环**，图注写明 |

**重放跟随 K4D2 轨迹**：所有配置都在 K4D2（= Table 1 主行）的同一观测序列上重放，只测计算时间；除 K4D2 外，规划器自己的选择在部分步与记录不同，这是预期的，不影响计时口径。picks_equal_recorded（14 条合计，含 t = 0..9）：K1D1 955/1400、K2D1 1012、K4D1 1064、K8D1 1043、K1D2 1133、K2D2 1219、**K4D2 1400/1400**、K8D2 1262；MAGICIAN 集合 Q 416/1400（同理，由设计决定）。

## 3. 数值（`fig5_accuracy_latency_tradeoff.csv`）

| 点 | AUC@20 | AUC@100 | 决策延迟中位数 s [IQR] | P95 s | 第一层生成中位数 s | 打分 / 策略中位数 s |
|---|---|---|---|---|---|---|
| One-Step K=1 | 0.390 | 0.737 | 0.506 [0.367, 0.661] | 1.41 | 0.185 | 0.135 |
| One-Step K=2 | 0.393 | 0.741 | 0.560 [0.424, 0.715] | 1.46 | 0.212 | 0.159 |
| One-Step K=4 | 0.399 | 0.740 | 0.781 [0.646, 0.928] | 1.66 | 0.383 | 0.211 |
| One-Step K=8 | 0.401 | 0.745 | 1.330 [1.155, 1.525] | 2.14 | 0.828 | 0.308 |
| CDGR K=1 | 0.420 | 0.756 | 1.281 [1.103, 1.534] | 2.30 | 0.184 | 0.922 |
| CDGR K=2 | 0.419 | 0.765 | 1.812 [1.547, 2.158] | 2.95 | 0.212 | 1.432 |
| **CDGR K=4（完整模型）** | 0.420 | 0.763 | 3.230 [2.715, 3.784] | 4.67 | 0.387 | 2.654 |
| CDGR K=8 | 0.416 | 0.760 | 5.900 [5.017, 6.768] | 8.10 | 0.831 | 4.800 |
| MAGICIAN（beam 10×10） | 0.307 | 0.711 | 5.978 [5.158, 6.579] | 7.11 | — | — |

- 同一 K 下 CDGR / One-Step 的延迟比：2.53（K=1）、3.24（K=2）、4.17（K=4）、4.43（K=8）。增加的部分几乎全在第二层打分（K=4：策略 0.211 → 2.654 s），第一层生成两者相同。
- K 的代价：One-Step K=1 → 8 为 2.63 倍，CDGR K=1 → 8 为 4.60 倍；CDGR K=4 / K=2 = 1.80 倍，K=8 / K=4 = 1.81 倍。
- 与 MAGICIAN（同一批状态）的延迟比（MAGICIAN / Ours）：One-Step 11.8 / 10.7 / 7.7 / 4.5 倍（K = 1/2/4/8），CDGR 4.7 / 3.3 / 1.85 / 1.01 倍。K = 8 CDGR 与 MAGICIAN 的中位延迟几乎相同（5.90 vs 5.98 s）。
- 精度对 MAGICIAN（场景配对，`fig5_vs_magician_paired.csv`）：8 个配置的 AUC@20 差都显著为正（+0.083 到 +0.113，13/14 场景）；AUC@100 在 4 个 CDGR 配置和 One-Step K=8 显著为正（+0.034 到 +0.055），One-Step K=1/2/4 的 CI 含 0；Final 8 个配置都不显著（−0.020 到 +0.004）。K=4 CDGR 的值与 Table 1 配对表逐位一致（AUC@20 +0.113 [+0.073, +0.155]）。

## 4. 核对（F5 关卡）

| 检查 | 结果 |
|---|---|
| 8 个配置各 14 条重放 × 100 步，窗口 1,260 次决策，NVIDIA L40S，开跑前 GPU 进程 0 | PASS（8/8） |
| K4D2 重测逐步复现记录的动作 | PASS，1400/1400 |
| MAGICIAN = EXP8-R2 集合 Q（同 14 条 V3-T0-D1 轨迹、1,260 次决策、L40S） | PASS |
| 画出的 AUC@20 / AUC@100 = Table 3 CSV = manifest 重算 | PASS，最大差 0.0 |
| MAGICIAN AUC = Table 1 All-14（70 条） | PASS，最大差 0.0 |
| validate gate 6：8 个延迟 = 从规划器日志独立重读 `decision_s − p1_s` 的合并中位数 | PASS，最大差 0.0，每配置 1,260 次 |
| validate gate 6：两个存档目录 `sha256sum -c` | PASS |
| **K4D2 重测 vs EXP8-R2 集合 P（一致性）** | EXP9 3.230 s vs R2 3.259 s，差 **−0.030 s（−0.9 %）**；逐轨迹中位数差均值 −0.016 s，范围 [−0.035, +0.017] s（gpu114 vs gpu116，同型号卡） |

`validate.py` 总计 **PASS 34 / FAIL 0 / PENDING 0**（gate 7：重跑后 74 个输出逐字节一致）。

## 5. 可比性与局限

- **样本群不同**：x 来自 14 条轨迹的同一批状态，y 来自 70 条闭环 episode；不是同一组 episode。另外非 K4D2 配置的计时状态来自 K4D2 的轨迹，而不是它们各自闭环中访问的状态。
- **节点并发**：计时期间 gpu114 上同时有 3 个计时进程（GPU0–2，各绑 12 核）和 GPU3 上的 Table 3 闭环 worker；开跑前 1 分钟负载 2.4–13.0。K4D2 与 R2（另一节点）只差 −0.9 %，说明影响小，但不为零。
- **MAGICIAN 跨节点**：集合 Q 在 gpu117 测（R2，2026-11-11），Ours 在 gpu114；同型号 L40S、同驱动脚本、同窗口。
- **已知不对称（沿用 EXP8）**：Ours 的 `decision_s` 含读取服务记录（npz），MAGICIAN 不含，对 Ours 不利。
- **纵向误差线是单个均值的 CI**（含场景间差异，约 ±0.05），会让点看起来都重叠；配置之间的配对差要窄得多（Table 3 效应表），图注已说明。
- EXP8 E3 的旧数（R1–R4：0.31 / 0.56 / 0.98 / 2.78 s）只覆盖 2 条轨迹，不并入本图。

## 6. 解读（只陈述数据支持的部分）

- CDGR 每档 K 都比 One-Step 更准（Table 3 配对效应显著），代价是 2.5–4.4 倍的决策延迟；规划器选择决定了曲线的“高度”。
- K 主要决定延迟：K 从 1 到 8，CDGR 延迟 1.28 → 5.90 s，而 AUC@20 / AUC@100 没有可分辨的变化。按点估计，AUC@20 的 Pareto 点是 One-Step K=1/2/4、CDGR K=1/4；AUC@100 的是 One-Step K=1/2、CDGR K=1/2；完整模型（K=4 CDGR）在 AUC@100 上被 K=2 CDGR 支配（0.765 vs 0.763，差不显著）。因此 **数据不支持“K=4 是精度–延迟最优点”**；能支持的说法是：CDGR 在 1.3–3.2 s 的决策延迟下取得 0.756–0.765 的 AUC@100，所有 CDGR 配置都比 MAGICIAN 更快或相当（K=8 与 MAGICIAN 相当），且 AUC@20 / AUC@100 显著更高；Final 与 MAGICIAN 无显著差。

## 7. 图注（英文，`fig5_caption.txt`）

Accuracy-latency trade-off of the hypothesis count K and the planner (Macarons++). y: All-14 AUC@20 (a) and AUC@100 (b) of the Table 3 cells, each from 70 closed-loop episodes (14 scenes x 5 official starts), with 95% scene-bootstrap CIs. x: median decision latency (map state available -> selected action) measured by exclusive-GPU replays (one NVIDIA L40S, one planner process) of the same 14 trajectories (Ours K=4 + CDGR, start 0 of every scene, steps 10-99, 1,260 decisions per configuration), with the interquartile range as horizontal bars; the timing states are identical for every configuration but are not the 70 episodes behind the accuracy values. MAGICIAN (beam 10x10, grey) is timed on the same 14 trajectories and states (EXP8-R2); its accuracy is its Table 1 All-14 value. Vertical bars are CIs of each mean; paired differences between configurations (same scenes and starts) are much tighter and are reported with Table 3.

## 8. 本次修改的共享脚本（改前副本：`manifests/backup_20261112_t3f5/`，含 SHA256SUMS）

- `scripts/cvpr_lib.py`：METHODS 新增 V3-T0-K{2,8}D{1,2}（table1 = 0）。
- `scripts/build_manifest.py`：K = 2/8 的噪声键说明（K = 1/4 行不变；重建后原 1,050 行逐字节相同）。
- `scripts/make_tables.py`：不再调用 `table3()`（旧 4 格版本已存档）。
- `scripts/make_figures.py`：雷达图不再写 `fig/fig5`（`--legacy-radar DIR` 才写）。
- `scripts/run_all.sh`：加入 `make_table3.py`、`make_fig5.py`，并设 `CUDA_VISIBLE_DEVICES=""`。
- `scripts/validate.py`：gate 4 扩到 8 格（含 kd 文件哈希、Table 3 CSV、K4 = Table 1）；gate 6 由雷达图改为 Fig. 5（AUC = Table 3、延迟独立重读、存档 sha 校验）；gate 7 跳过 archive 目录并重跑新脚本。
- `scripts/make_reports.py`：RESULTS.md 的 Table 3 / Fig 5 小节改读新文件。
