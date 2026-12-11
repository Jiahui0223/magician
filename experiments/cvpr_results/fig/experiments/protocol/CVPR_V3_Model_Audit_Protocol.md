# CVPR V3 Model & Pipeline Audit — 审计任务书

**项目**：seen2scene / Active 3D Mapping & Next-Best-View (NBV)

**用途**：交给能读取完整代码仓库、配置、checkpoint 和实验日志的代码 AI 执行，产出论文写作前的**唯一总报告**。这份文件是审计协议，不是已经完成的代码审计。

**审计对象**：以 **V3-T1@40K + D1** 为冻结主系统；同时梳理 V3-T0、H0/H1/H2/H3、Y50K、YBEST-H3、YD 和必要的 V2/B0/B2/E2、V4/V5 比较。若仓库的正式 model ID 与这里的简称不同，以代码与官方 manifest 为准，在报告列映射表。

**产出**：在仓库中写 **`experiments/exp6_v3/CVPR_MODEL_AUDIT.md`**（若该位置不存在，可创建同名独立目录并说明）。只写这一份主报告，长表及 Mermaid 图内嵌；不要为每个 Task 生成分散的 FINAL_REPORT。无需训练新模型、重跑长时间闭环或更改任何历史记录。

## 0. 已知上下文——必须核实，不可照搬为代码事实

- 近期 Table 1 的主系统采用 V3-T1@40K + D1；D1 是 **depth=2、风险权重 λ=0 的规划策略**，不是独立新训练的神经网络。H3 通常为 depth=2、λ=0.25。V3-T1 40K 为混合域从零训练的 VAE + Cross-Attention 系列；Y50K 是后续继续训练权重。
- 最新 Experiment E 报告：All-14，D1 ≈ (AUC@20 0.425，AUC@100 0.765，Final 0.910)，YBEST-H3 ≈ (0.427，0.770，0.911)；两者差异的场景级 CI 包含零。YD (Y50K+D1) ≈ (0.424，0.768，0.912)。正式输出必须从官方结果表二次核对，不因四舍五入制造冲突。
- 历史训练对照报告记录 V3-T0/T1 40K 从零混合训练、D100 输入、约 23.54M/23.73M 参数、FM + reconstruction + KL；V2/B2 训练路径和输入密度不同，不能直接把系统提升当作纯网络消融。
- 历史实现记录：64×114 条射线，流变量 x=(b,y) padding 到 64×128，推理 K=4、10 Euler steps；候选数、训练扰动、TSDF 表示、具体评分实现需通过代码逐一核实。
- 官方评估使用 All-14（Train-6、Dev-5、Test-3，每场景 5 个起点，共 70 episodes）及官方 MAGICIAN 覆盖口径；`sofia_church` 尚未纳入完整 All-15。不同历史评估（MP3D Indoor 150 步、Macarons++ Outdoor 100 步）的域、场景和起点不可混写。
- Experiment E 的低平台失败涉及已观测表面后的“幻影新增”，但因果闭环验证未完成；D-v2 可见性修正是 **后续新变体**，不能写成冻结 D1 的已实现组件。

所有上述事实必须由代码、实际配置、checkpoint manifest、官方评估日志确认；不一致时明确列出，不要悄悄纠正历史结果。

## 1. 审计原则

1. **只读优先**：不修改源码、训练权重、原有表格、历史实验或配置；仅新增本审计报告。静态代码检索、检查点元数据读取、只读数据抽样为主。若进行 smoke test，限定为极小规模、可复现，且记录命令、时长与样本。
2. **逐条可溯源**：每个论文相关事实标 `【代码】路径:行号`、`【配置】路径:key`、`【日志】路径`、`【实测】命令+输出`、`【推导】公式` 或 `【未知】`。旧报告可作为线索而不是最终证明。
3. **区分 4 个层级**：神经网络架构 / 训练配方 / 推理采样 / 决策规划器。命名 `V3-T1`、`D1`、`H3`、`YBEST` 不得混用。
4. **追踪一条完整实例**：从一条训练数据到 loss.backward，再从闭环状态到候选视角选择、环境真实观测和 coverage 更新；给出 shape、坐标系、单位、mask、训练/评估差异。
5. **不做价值宣传**：没有隔离的变量，不得归因为网络创新；没有验证的因果解释标为假设；GT 绝不可在线参与 NBV 评分（GT 可用于仿真观测、训练标签、离线 oracle/评估）。

## 2. 执行阶段与检查问题

### Phase A — 版本锁定与系统入口
- `git status`、branch、commit、未提交改动；实际训练代码 commit；训练 config、checkpoint/EMA SHA256、step 与加载路径；正式 Table 1 `model_id -> weights + scorer/planner + config` 映射。
- 画出主入口关系：data-prep、dataset loader、`train`、`model.forward`、`inference`、`score`、`planner`、`evaluate`、official Table 1 aggregate。
- 给出每个关键函数的真实文件、行号和调用者。没有找到即写 `NOT_FOUND`，不猜路径。

### Phase B — 数据与监督信号
- 分别列 MP3D、Macarons++（以及实际参与的其他数据）：原始文件、轨迹/视角数、Train/Val/Dev/Test 划分、S-c/VALSEL 地位、是否按场景隔离、重复起点、采样策略、训练 view 数是否按 DDP rank 分片。
- 解释从 RGB/depth/pose/intrinsics/mesh/point cloud 到规划器 P1 partial TSDF 的过程：世界/相机坐标系、尺度、TSDF voxel size、截断、EMPTY/BAND/UNKNOWN 编码和未观测 mask；Indoor 局部重建与 Outdoor 全局固定地图。
- 重点核实 D100 vs S10：训练构图密度、在线输入构图密度、用于 DistP1 的 scoring `band_dil` 密度；避免把 D100 输入等同于 D100 评分。
- 追踪训练标签 `t* -> b/y -> lmask`（如实际代码如此）：首个命中、不可见段、无效射线、深度量纲、UNKNOWN 射线监督范围、GT 的唯一合法用途。写出一个真实样本及 tensor shape、dtype、值域。
- 检查数据泄漏：是否存在训练/测试场景交叉、验证集选择 checkpoint、测试集反复调参、候选视角使用未来 GT 深度、融合真实不可见表面等问题。将“训练集场景评估”“用于选模的场景”“未见场景”分开表述。

### Phase C — V3 神经网络架构（论文 Method 核心）
- 以 V3-T1@40K 的实例化配置为准，遍历完整 `model.forward`。给出每个 module 的类名、输入输出张量 shape/坐标语义/参数量、可训练状态：3D TSDF encoder、VAE encoder/decoder、`μ/logvar/z`、reparameterization、ray/pose encoding、Cross-Attention、Flow backbone、prediction head。
- 区分 V3-T0 与 T1：具体新增的 Cross-Attention 在哪里、Q/K/V 来自何处、token 化、空间尺寸、位置编码、是否在所有层调用，参数量差异。
- 解释从 partial 3D geometry + candidate camera pose 到每条 ray 的深度/占用预测的准确路径。不能用“VAE 生成完整 3D 场景”这类大而不实的描述替代实际实现。
- 解答 VAE 究竟重建什么、输出什么（F0/F1 是什么、是否仍存在、是否冻结、KL 所依赖的分布是什么）；Cross-Attention 的 query 是 candidate ray 还是 voxel token；Flow 预测的是噪声/速度还是最终深度；采样概率性来自哪里。
- 写出从**真实代码**提炼的 3–5 条公式：TSDF 或 geometry feature、VAE 重参数化、全部 loss 和 mask/normalizer、flow objective、最终评分。若公式不适用，写清缘由。
- 列出真实参数量、GPU memory 和一次 forward 输出示例。

### Phase D — 训练与 checkpoint
- 训练单位：state/view/ray，batch 组成，室内/室外比例，训练样本重用与 DDP 分片，是否早期 `t<=20` 加权，是否有 stale state augmentation 和 ray jitter。
- Loss 明细：FM、reconstruction、KL 的精确定义、权重/退火、监督 mask、有效射线归一化、loss 最终求和；是否只对 `UNKNOWN`、有 GT 标签的 ray 反传。
- optimizer、scheduler、warmup、batch size、step、EMA、AMP/bf16、grad clip、seed、恢复中断策略、选模标准；40K 和 Y50K 权重谱系，EMA 与 raw ckpt 的真实推理选择。
- checkpoint 的完整性：保存了哪些模块和 optimizer 状态；加载时是否 `strict=False`；哪些缺失/意外 key，是否存在运行时默认覆盖配置。

### Phase E — 在线推理与 NBV 规划
- 按真正执行顺序画出：当前 partial P1 → 合法候选 pose → 对候选编码与特征查询 → K 次生成与 Euler 解算 → first-hit depth/其他几何输出 → 投影到世界/TSDF → predicted novelty/DistP1 → H0/H3/D1 评分与短视界搜索 → 选中 pose → 从模拟器获得真实深度 → 更新 partial P1 → 下一个时间步。
- 对一个真实候选输出示例，给 shape、采样次数、速度/memory；精确核对 K=4 是否是候选数量还是 Monte Carlo 采样次数，不混淆符号。
- 逐行解释 H0/H1/H2/H3/D1：贪心评分、组合 coverage、风险惩罚、depth=2、beam/branching、路径可行性、重复覆盖扣除；写出主系统的评分函数。
- 说明 D1 的区别**仅在规划器**；Y50K 的区别**仅在神经网络权重**。列出 H3 λ=0.25、D1 λ=0 的可验证配置。
- 检查 planner 的缓存、随机数、并行候选排序、tie breaking、计算量与历史资源记录。在线不能访问 GT/oracle。

### Phase F — 评估、公平性与论文表格
- 两种覆盖：训练的几何预测指标 vs 官方 MAGICIAN 的 surface coverage；定义覆盖分母、可见性、累积、是否非降、step=0 含义。
- AUC@20 / AUC@50 / AUC@100、Cov@20、Final 的精确公式，若 MP3D Indoor 150 步与 Macarons++ Outdoor 100 步分别如何计算。确认分场景等权 vs 分 episode 等权、起点数、统计 bootstrap 的层级。
- 建立论文表的**权重 × 规划器 × 评估域 × horizon** 明细：V3-T1+H0/H3/D1、Y50K+H0/D1/H3、V3-T0、B0/B2/E2、MAGICIAN、V4/V5。区分 complete、partial、pending；不把 Dev/Train/Test 混为 blind test。
- 核对官方 Table 1 的 70/70、70 条原始 episode、run manifest、代码版本、checkpoint 哈希、输出CSV、聚合脚本、置信区间。不得从其他报告手动替换官方数字。
- 方法归因：V3-T1 vs T0 隔离 Cross-Attention；V3 vs V2/B2 有训练域、density、budget、标签等混杂，不能称作纯网络结构改进。H0 vs D1 才可以评估规划策略；D1 vs YD 隔离权重；D1 vs YBEST-H3 不是单因子比较。
- 注明局限：目前仅一个训练 seed、All-14 非 All-15、Test-3 不保证盲测、平台/遮挡问题尚无修复后闭环、额外规划计算成本。

### Phase G — 最小验证（不训练）
尽量运行现成只读 smoke/regression；没有就报告缺失而非新建大量代码：
1. 取 1 条训练样本，打印 shape/mask/label、摄像机转换和输入密度统计；
2. 取 1 个冻结 checkpoint 的候选 view，展示完整 forward/sample 输出和相应评分（不能使用 GT）；
3. 关闭改进项后 H0/D1 既有回归校验，与官方存档 hash/轨迹尽量复现；
4. 官方 coverage 聚合抽查 1 条 episode，从原始覆盖曲线独立算出 AUC/Final；
5. 静态与运行时搜索 GT/oracle 入口，确保仅训练/仿真观测/离线评估允许。
若 GPU 忙或成本较高，不启动新的 GPU 作业，先完成静态审计并将验证标 `NOT_RUN`。

## 3. 最终只生成一份 `CVPR_MODEL_AUDIT.md`

推荐以下章节：

1. **Executive Summary（<= 1 页）**：实际主系统定义、主要贡献（有证据）、5 个最重要发现、关键论文风险。
2. **Version & Evidence Manifest**：Git、配置、checkpoint、SHA、实验 ID、Table 1 行映射及状态。
3. **End-to-End Pipeline**：一幅 Mermaid（train 和 online inference 并排）、附一个真实数据实例。
4. **Datasets & Preprocessing**：域/场景/样本数/分割/地图构建、D100 vs S10、标签合法性。
5. **Model Architecture**：模块图、每层/阶段表、shape 与参数量、V3-T0/T1 差异。
6. **Mathematical Formulation & Losses**：代码对应的公式、mask、归一化、VAE/Flow/XAttn 的准确作用。
7. **Training & Checkpoints**：训练 recipe、选模、恢复、权重谱系。
8. **Inference & Planning**：采样步骤、H0/H3/D1、算力开销与与 GT 隔离。
9. **Evaluation Protocol & Results Provenance**：AUC/Final 定义、14 场景/70 episode、室内室外口径、正式对照表、CI。
10. **Contribution / Ablation Matrix**：每项 claim 对应哪个真正单变量实验、哪些对比仍被混杂、哪些 claim 不成立。
11. **Failure Modes & Limitations**：平台、遮挡、训练和评估局限；D-v2 尚未闭环。
12. **Paper-Ready Material**：一段中文方法摘要、一段英文方法摘要、Figure 2 绘图规格、Method 小节标题、主表/消融表/补充材料建议；*只依据代码证据*。
13. **Open Questions / Next Actions**：按 `BLOCKER / IMPORTANT / OPTIONAL` 分级；只有真正缺少的证据才建议新实验。
14. **Appendix: Evidence Index**：关键代码路径:行号、最小验证命令/输出/记录、所有事实来源。

每章先写结论再写证据，避免只有长篇流水账；关键问题缺失时用 `UNKNOWN`，不要用常识补齐。所有表格写清场景、run、权重、planner、horizon、统计单位和 data provenance。

## 4. 审计通过标准（Acceptance Criteria）

- [ ] 可以用文字准确复述**一条训练样本**从原始输入到全部 loss 的路径，含 shape/mask/坐标。
- [ ] 可以用文字准确复述**一次在线 NBV 决策**，含所有网络输出、采样、评分、地图更新以及不使用未来 GT 的证据。
- [ ] 可以区分 V3-T1 40K 网络、Y50K 网络、H0/H3/D1 规划器，以及其 Table 1 行映射。
- [ ] 可以据此绘制一张**不含虚构模块**的 CVPR Method Figure。
- [ ] 每条主要数学公式对应具体代码实现，每个关键 claim 对应可信实验。
- [ ] 数据、训练域和评估 split、density、checkpoint selection、All-14 指标来源无歧义。
- [ ] 只生成一份结构完整的 `.md`，并明确 `BLOCKER / IMPORTANT / OPTIONAL`；没有对原始代码和历史实验做不必要修改。

## 5. 直接交给代码 AI 的指令（可复制）

> 请对当前 seen2scene 仓库开展一次只读的、面向 CVPR 论文写作的 V3 端到端模型审计。重点是 `V3-T1@40K + D1`，同时对照 V3-T0、H0/H3、Y50K/YBEST-H3/YD、B0/B2/E2 和必要的 V4/V5。这里的 D1 是深度 2、lambda=0 的规划器，不是新训练的神经网络。请严格执行本文件 Phase A–G，最后仅生成 `experiments/exp6_v3/CVPR_MODEL_AUDIT.md` 一份报告，按本文件 14 节结构组织。主要目标是核实从数据集、partial TSDF、标签、网络/VAE/XAttn/Flow、loss、训练、checkpoint、推理采样、NBV 规划、官方 coverage/AUC 到 Table 1 的完整链路，列清每一个关键函数、配置、张量形状、坐标系、公式、split、参数量和模型权重关系。不要训练、不重跑长闭环、不修改历史模型或结果。代码与历史报告不一致时以实际执行代码/配置/checkpoint/log 为准，列出冲突。所有关键事实带 `路径:行号`，未知项写 UNKNOWN。特别检查 GT 泄漏、D100/S10 密度失配、评估场景划分和 V3 vs V2 训练混杂。最后提供有代码依据的论文贡献归因表、架构图 Mermaid 草案、中英文 Method 摘要、论文风险清单和真正需要补的实验，不要夸大离线结果为闭环提升。
