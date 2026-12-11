# Seen2Map 补充材料规划（2026-11-18 草案，待用户审阅）

本文件只是规划，没有生成任何新图表，也没有启动 GPU。每个 GPU 实验都要先写任务书、经你确认后再跑；一次只批一项（实验流程规则）。

---

## 0. 版本核对（任务 1）

**结论：论文用的是 V3 里的 V3-T0 + D1（论文名 Seen2Map）。** 不是 V3-T1（带交叉注意力，只作对照行），也不是 V3.1（只用室外数据训练的对照）。

| 项 | 核对结果 |
|---|---|
| 网络权重 | `work_dirs/exp6_v3/task0_vae/checkpoints/final.pt`（= `work_dirs/checkpoints/exp6_v3/T0_vae/v3t0_ema40000.pt`），EMA@40K，23,539,622 参数，`xattn.enabled = false`，MP3D + Train-6 混合训练。2026-11-18 重新计算 sha256 = `7ed0ddd7…45ab6`，与注册表一致 |
| 规划器 | D1 = CDGR（规划深度 2，λ = 0，K = 4，Euler 10 步，R10，D100 输入 / S10 打分）。`d_policy` sha `c8418279…`，配置 D-v1 sha `e53c230d…`（episode 的 `planner_hello` 中读出） |
| Macarons++ 室外 | `V3-T0-D1` 70/70 条 episode 记录都带 T0 sha，14 个场景齐全 |
| MP3D-150 室内 | `OURS` 44/44 条记录都带 T0 sha（`mp3d_queue.sh` 的 `CK` = T0 final.pt） |
| UAVScenes | `OURS` 80/80 条原始 episode 都带 T0 sha |
| 主文图表 | Table 1 v4 / 1.1、Table 2 v3、Table 3 v4、Table 5 v4、Fig. 1 V6-1、Fig. 3 v3、Fig. 4 v8、Fig. 5、Fig. 6 v5 的 Ours 都是 `V3-T0-D1`（或用同一权重的 K/深度变体） |

**需要注意的 4 点（不是错误，但写论文时要处理）：**

1. **Table 4 的 "Both" 行用的是 LR1 配置。** 闭环三列来自 `V3-T0-D1-LR1`（同一 T0 权重 + D1，但潜变量每步重编码），数值 0.440 / 0.786 / 0.927；Table 1 Ours（R10）是 0.432 / 0.783 / 0.930。这是你 11-16 选定的"对齐"定义，`fig/table4/README_v4.md` 已记录，备选 `table4_v4_r10.tex`。正文 caption 必须写明。另外，预测列的固定状态取自 `V3-DV2-KSV`（T1 + D-v2）的闭环轨迹，只当作状态来源。
2. **Fig. 5 仍用 All-14。** `make_fig5.py` 读的是旧 All-14 的 Table 3 数据，而 Table 1 / 3 / 5 已改为 Unseen-6，所以 Fig. 5 上 Ours 的 AUC@100 是 0.763，Table 3 v4 是 0.783，两者对不上。建议在 Unseen-6 上重画 Fig. 5（只需 CPU，K = 8 的 70 条 episode 已包含 Unseen-6），需要你同意。
3. **两份旧文档仍把 T1 写成主系统**：`experiments/exp6_v3/CVPR_MODEL_AUDIT.md`（11-05）和根目录 `V3_T1_D1_MODEL_ARCHITECTURE.md`。写方法部分请以 `V3_T0_D1_MODEL_ARCHITECTURE.md` 为准，不要写交叉注意力。
4. **Fig. 6 v5 含训练场景。** Pisa、Redeemer 是训练场景，MP3D Scene 2 是 VALSEL。caption 要说明（README 已写）。

---

## 1. 主文图表现状（完整检查）

| 项 | 最终版 | 评测单元 | 状态 / 注意 |
|---|---|---|---|
| Fig. 1 teaser | `fig/fig1/layout/fig1_teaser_v6-1.*` | Alhambra s1、Colosseum s0、Pantheon s1、Eiffel s2 + 城堡（Neuschwanstein s3） | 定稿候选 |
| Fig. 2 方法图 | `fig/fig2/fig2_v0_draft.png` | – | 手绘草图，未定稿 |
| Fig. 3 覆盖曲线 | `fig/fig3/fig3_v3.*` | Unseen-6 | 已定 |
| Fig. 4 多假设深度 | `fig/fig4/fig4_v8/`（备选 v7_final） | Colosseum + MP3D（v7 另含 Neuschwanstein） | 已定 |
| Fig. 5 精度–延迟 | `fig/fig5/fig5_accuracy_latency_tradeoff.*` | **All-14**（与其他表不一致，见 §0 第 2 点） | 建议重画 |
| Fig. 6 第 20 步覆盖 | `fig/fig6/fig6_v5/` | 5 个室外 + 2 个 MP3D | caption 要说明含训练场景 |
| Table 1 主表 | `fig/table1/table1_v4.*` | Unseen-6 + HO-12 | 室内 MACARONS 一格为 "–" |
| Table 2 效率 | `fig/table2/table2_v3.*` | Unseen-6 | time-to-80% 只用了每个场景起点 0 的一条 episode |
| Table 3 K × 规划 | `fig/table3/table3_hypothesis_planning_v4.*` | Unseen-6 | 已定 |
| Table 4 条件消融 | `fig/table4/table4_v5.*` | Unseen-6 | 见 §0 第 1 点 |
| Table 5 多假设 | `fig/table5/table5_v4.*` | Unseen-6 | 已定 |

主文以外必须由补充材料交代的事实：
- Unseen-6 上 Final 对 MAGICIAN 不显著（+0.029 [−0.001, +0.068]）；Train-6 上 Final 略低（−0.005，显著）。
- MAGICIAN 复现：AUC −0.010（不显著），Final −0.015（显著）。
- FisherRF 未能复现（0.367 vs 论文 0.541）；SCONE 是零样本（0.520 vs 论文 0.535）。
- 官方起点中 4 个在网格内部：alhambra s2、bannerman s1、neuschwanstein s2/s4。

---

## 2. 补充材料的核心思路

补充材料回答审稿人最可能问的 5 个问题，每个问题配图表：

| # | 审稿人的问题 | 回答方式 |
|---|---|---|
| Q1 | 提升是普遍的，还是少数场景带出来的？ | 逐场景雷达图、逐场景表、逐场景曲线、全部单元（含见过的场景）的结果 |
| Q2 | 换数据集还成立吗？ | MP3D 全部 22 层、UAVScenes（6 块）；可选：UAV 上补 MACARONS / SCONE，St. Sofia（第 15 个场景） |
| Q3 | 什么时候失败，为什么？ | 逐 episode 胜负分布 + 失败机制（Colosseum 平台期、Bannerman、Final 打平、起点在网格内） |
| Q4 | 比较公平吗？能复现吗？ | 协议、指标公式（覆盖率、AUC、Energy score、CRPS 等）、基线适配与论文数值对照、统计方法、基准审计、超参数 |
| Q5 | 各模块的作用和代价是什么？ | 扩展消融、效率细节、轨迹和多假设的定性图 |

**章节结构：**
- A 方法细节
- B 基准与协议
- C 指标公式
- D 基线适配与复现
- E 完整结果与其他数据集
- F 扩展消融
- G 效率
- H 失败案例与局限
- I 定性结果

---

## 3. 图表清单

状态：✅ 已有，只需整理；🖥 只需 CPU 新画；🎨 需要少量 GPU 渲染（几 GPU-h）；🔥 需要 GPU 闭环实验（见 §4）。

### 3.1 图

| 编号 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| **Fig. S1** | **逐场景雷达图（Macarons++ 14 个场景）**，见 §3.3 | Table 1 的 episode 记录 | 🖥（复用 `make_figures.py --legacy-radar`） |
| Fig. S2 | 逐场景覆盖曲线小图阵：室外 14 个、MP3D 22 层（或按 HO / VALSEL 分组）、UAV 6 块 | 现有 episode 记录 | 🖥 |
| Fig. S3 | 逐 episode 胜负散点图（Ours vs MAGICIAN；AUC@100 与 Final；室外 70、室内 44、UAV 60 条），按划分着色，也是失败案例一节的入口 | 现有记录 | 🖥 |
| Fig. S4 | **相机轨迹对比**（Ours vs MAGICIAN）：同一起点、同一视角，路径按步数渐变着色，表面按首次看见的步数着色。Unseen-6 每个场景 1 个起点，按预先定好的规则选（例如 Ours − MAG 的 AUC@100 取中位数的那个起点，不挑最好的）；另加 MP3D 2 层俯视图、UAV 2 块（已有 `traj_*`） | 现有记录 + Fig. 1 渲染工具 | 🎨 |
| Fig. S5 | 覆盖随时间的变化（t = 5 / 10 / 20 / 50 / 100），2 个场景，Ours vs MAGICIAN，即 Fig. 6 的时间扩展 | Fig. 6 掩码工具 | 🎨 |
| Fig. S6 | 更多多假设深度预测（Fig. 4 风格），覆盖 Unseen-6 / MP3D / UAV，按规则选典型例（分歧中位数）和失败例（虚假表面） | 现有服务记录 + Fig. 4 工具 | 🎨 |
| Fig. S7 | 失败案例：(a) Colosseum 平台期（轨迹 + 曲线 + "穿透"虚假价值示意）；(b) D-v2 修复后的曲线（需要实验 A3）；(c) 起点在网格内（背面渲染）；(d) Bannerman、Alhambra s3、Pantheon s0；(e) 室内最差的 HO 层 | E 实验分析 + 现有记录 | 🖥 + 🎨（b 需 🔥） |
| Fig. S8 | 效率分解（各模块耗时、显存） | EXP8-R2 的 E1 图 | ✅ |
| Fig. S9 | 多假设变体的完整时间曲线（Table 5 的配套曲线，三段面板） | 现有 | ✅ |
| Fig. S10 | 潜变量上下文分析（`fig_latent_context_B`） | 现有 | ✅ |

### 3.2 表

| 编号 | 内容 | 状态 |
|---|---|---|
| Table S1 | 全部单元的主表（All-14 / ALL-22），即 `table1_v4_all.*`（与你的论文 Table 1 72/72 一致） | ✅ |
| Table S2 | Macarons++ 逐场景表（14 个场景 × 6 种方法 × AUC@20 / AUC@100 / Final），仿 MAGICIAN 论文 Tab. 6/7，标注训练 / 未见 | 🖥 |
| Table S3 | MP3D-150 逐层表（22 层 × 方法），分 HO / VALSEL | 🖥 |
| Table S4 | UAVScenes 表 + 逐块表（现有）；跑了 B1 后补 MACARONS / SCONE | ✅（B1 为 🔥） |
| Table S5 | 见过 / 未见拆分：Unseen-6、Strict-3、MAG-seen-8、Train-6、All-14；HO-12、VALSEL-10 | ✅（table1_1） |
| Table S6 | 基线复现对照：论文报告值 vs 我们的重新评测（Random、SCONE、MACARONS、FisherRF、MAGICIAN） | 🖥（数字都已有） |
| Table S7 | 扩展消融（Unseen-6 主列、All-14 副列）：K × 规划（含 K = 8）、交叉注意力（T1 vs T0）、确定性头 D0 与平均（实验 G）、按分歧探索 U2（实验 U）、潜变量刷新 R10 vs LR1；跑了 A3 后加 D-v2 | 🖥（A3 为 🔥） |
| Table S8 | 效率细节：All-14 版本、单视角延迟、显存；跑了 A2 后 time-to-80% 用 5 个起点 | ✅ / 🔥（A2） |
| Table S9 | 超参数与实现细节：网络结构、训练数据与步数、推理设置、规划器 | 🖥（文字整理） |
| Table S10 | 采样种子稳健性：Ours rep0 / rep1 / rep2 | 🔥（A1） |

### 3.3 Fig. S1 雷达图的设计（需要你选）

旧版（`work_dirs/archive/cvpr_results_cleanup_20261118/files/fig/fig5/archive/radar_20261110/`）只有一个面板：14 个场景的 AUC@20，3 种方法（MACARONS / MAGICIAN / Ours），统一 0–1 刻度，场景名按 Train / Dev / Test 着色。

新版建议：
- **方法：** Ours、MAGICIAN、MACARONS、SCONE 四条线。FisherRF 和 Random 只放在 Table S2：线太多看不清，而且 FisherRF ≈ Random。
- **场景顺序：** 按"所有方法都未见（Unseen-6）| 只有 MAGICIAN 见过（Colosseum、Pantheon）| 两者都训练过（Train-6）"分三段排列，让未见场景连成一段弧，名称加粗。
- **刻度：** Final 在 0.85–0.99 之间，0–1 刻度下几条线几乎重合。有两个选项：
  - **选项 A：** 三个面板 AUC@20 / AUC@100 / Final，都用 0–1 刻度，Final 面板会显得"几乎一样"，这本身也是事实。
  - **选项 B：** 两个面板 AUC@20 / AUC@100（0–1 刻度），Final 只放在 Table S2。
- **可选的第二张图：** 用同一指标（AUC@100）画三个数据集的雷达：Macarons++ 14 个场景 | MP3D 11 个房屋 | UAV 6 块。
- Colosseum 和 Bannerman 上 Ours 会明显低于 MAGICIAN，雷达图会如实显示。这正好和失败案例一节呼应。

---

## 4. GPU 实验候选（按优先级分层）

**资源：**
- gpu114（作业 3517076）上 4 张 L40S 目前空闲，到 2026-11-19 21:04 截止，剩约 22 小时。
- 配额最多 8 张，还能再申请 4 张：gpu113 / gpu117 各有 3 张空闲；提交前用 `--test-only` 确认不会抢占别人。

**单条耗时（历史记录）：**

| 方法 / 设置 | 每条中位耗时 |
|---|---|
| Ours 室外 | 16 min（每卡 3 进程） |
| MAGICIAN 室外 | 30 min |
| D-v2 | 12 min |
| MP3D，Ours | 24 min（最长 2.9 h） |
| MP3D，MAGICIAN | 29 min（最长 5.7 h） |

### A 层：推荐马上跑

冻结代码，只换种子、权重或做计时，工程量很小，能在 gpu114 窗口内完成。

| 编号 | 实验 | 做什么 | 回答什么 | 规模与预算 | 预先定好的判读规则 |
|---|---|---|---|---|---|
| **A1** | 采样种子重复 | V3-T0 + D1 不变，只把噪声种子 rep 从 0 换成 1 和 2；All-14 × 5 起点 × 2 个重复 = 140 条（Unseen-6 是子集）。先跑 1 条冒烟：rep 0 要逐位复现已有记录，rep 1 要不同 | 主结果是不是碰巧抽到了好的噪声 | 约 36 进程小时，4 卡每卡 3 进程，约 3–4 h | 照实报告三次重复的均值 ± 标准差，以及每次重复的 Ours − MAG（CI）。主表不改 |
| **A2** | Table 2 time-to-80% 补全 5 个起点 | 按 R2 冻结计时协议，在 Unseen-6 的起点 1–4 上对 Ours 和 MAGICIAN 各做独占计时重放，共 48 条 | 主文 Table 2 目前只用了每个场景 1 条 episode（局限） | 约 7 GPU-h，必须独占 GPU，4 卡约 2 h，排在最前 | 报告 30 条配对的 time-to-80%；不改阈值（仍是 80%） |
| **A3** | 失败修复演示：T0 + D-v2 | 冻结的 E3 代码（`e3_sim.py --dv2 full`），只把 T1 权重换成 T0；All-14 × 5 = 70 条 | Colosseum 平台期是规划器 novelty 的问题，加可见性约束就能消除；用论文模型证明 | 约 14 进程小时，约 1.5 h | 主行仍是 D1，不论结果如何。报告 Colosseum、Unseen-6、All-14 三组；只作为补充材料中的失败分析和一行消融 |

**排程：** A2（独占，约 2 h）→ A1 + A3 共用 GPU（约 50 进程小时，12 个槽位，约 4–5 h）。Dunnottar 单独一张卡。其间可在同一批 GPU 上做 🎨 渲染（A2 期间不行）。

### B 层：推荐，需要少量工程和冒烟（1–2 天）

| 编号 | 实验 | 内容 | 预算 | 风险 |
|---|---|---|---|---|
| B1 | UAV 补齐基线 | 把冻结的 MACARONS / SCONE 室外运行器接到 UAV hooks 上；6 块 × 10 起点 × 2 种方法 = 120 条（FisherRF 可选，再加 60 条） | 约 40–80 进程小时（MACARONS 每进程约 23 GB，每卡 2 个），约 5–10 h | 中：适配器要冒烟。没有论文数值可对照 |
| B2 | MACARONS 室内（填 Table 1 唯一的 "–"） | 参照 SCONE 室内适配器写 MP3D 版 MACARONS 运行器；44 条 | 约 20–25 进程小时 | 中：属于主表内容；没有论文数值可校验。也可以保留 "–" 加脚注 |
| B3 | St. Sofia（Macarons++ 第 15 个场景，所有方法都没见过） | 协议 v1.1：修 loader 的 `torch.tensor()`，补场景窗口；先回归验证 14 个场景结果不变；再跑 6 种方法 × 5 起点 | 约 15 进程小时，工程约半天 | 中：协议改动要回归。该场景在注册表里标为室内（教堂内部）。只进补充材料（All-15 / Unseen-7），不改主表 |

### C 层：可选，昂贵或高风险（A/B 完成后，你确认需要再做）

| 编号 | 实验 | 预算 | 说明 |
|---|---|---|---|
| C1 | 第二个训练种子（V3-T0 seed 1，40K） | 训练约 50–60 GPU-h（4 卡约 15 h）+ 114 条评测 | 回答"训练种子方差"。结果变差也要报告 |
| C2 | 室内长预算 MP3D-300（HO-12，Ours vs MAGICIAN） | 可能超过 100 GPU-h（MAGICIAN 单条可能超过 10 h） | 回答"MAGICIAN 多走几步能不能追上" |
| C3 | 深度噪声鲁棒性 | 约 50–60 进程小时 | 需要先审噪声模型的设计 |
| C4 | V3.1 + D1（训练数据消融，同一规划器） | 约 18 进程小时 | 风险：G3 里 V3.1 在 MP3D 上比 T0 高 +0.024 AUC，可能削弱"混合训练"的说法 |
| C5 | V2（B2 权重）+ D1（网络贡献） | 需要 V2 规划器适配 | 对应 CVPR 模型审计的 BLOCKER 1 |

---

## 5. 只需 CPU 的工作（批准后即可做，不占 GPU）

1. Fig. S1 雷达图（等你选版式）。
2. Table S2 / S3 逐场景表，Fig. S2 逐场景曲线，Fig. S3 胜负散点图。
3. Table S6 基线复现对照，Table S7 扩展消融（现有数据部分），Table S9 超参数。
4. 指标公式一节（C 节）：覆盖率 C_t、AUC@T = trapz(C[0..T]) / T、Cov@T、Final、室内 C_obs、UAV 评价器归一化，以及 Energy score、CRPS、Brier、Hit F1、深度误差、场景配对 bootstrap。Energy score 用公平版本：

   ES = (1/K) Σ_k ‖x_k − y‖ − 1/(2K(K−1)) Σ_{k≠k'} ‖x_k − x_k'‖

   具体实现细节（射线集合、无命中编码、量程截断）在写作时逐项与 G2 协议（sha `83dd7436`）核对。
5. 主文一致性修正：在 Unseen-6 上重画 Fig. 5（见 §0 第 2 点）。

---

## 6. 需要你决定的事

1. 你说的 "Microsoft 365" 我理解为 **Macarons++**：之前的雷达图画的就是 Macarons++ 14 个场景的 AUC@20。如果你指的是 MP3D，请告诉我。
2. Fig. S1 版式：选项 A（3 个面板，含 Final）还是选项 B（AUC@20 / AUC@100）；要不要三数据集雷达作为第二张图。
3. 批准哪些 GPU 实验。建议今晚先批 A2 → A1 → A3，每项先写任务书再跑。
4. B 层里 B1 / B2 / B3 选哪些；C 层是否考虑。
5. 是否同意在 Unseen-6 上重画 Fig. 5（只需 CPU）。
