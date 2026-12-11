# EXP9 状态板（消融与定性图）

## 资源（2026-11-11 19:25 起）
| 资源 | 内容 |
|---|---|
| gpu115，作业 3497835 `exp9_gpu115` | 4 × L40S，52 CPU，400 GB，5 天（用户要求整节点申请；60 CPU 会抢占 3 个 osg01 作业，因此改为 52）。每卡一个队列 worker，可以 ssh + setsid 直接启动任务 |
| gpu114，vscode-dev 3489889 | 4 × L40S。每卡一个队列 worker（taskset 12 核），也可以 setsid 直接启动 |
| 已取消 | EXP8-R2 的单卡作业 3496417 / 3496418 / 3496440 / 3497226，取消前队列为空 |

## 任务
| 编号 | 内容 | 状态 |
|---|---|---|
| S0 | 资产审计：A（Table 3 / Fig 5）、B（Table 4）、C（Fig 4 / Fig 6） | ✅ `reports/00_ASSET_AUDIT.md`、`01_GAP_ANALYSIS.md`、`manifests/asset_manifest.csv`；Fig 6 按冻结规则选例 → `manifests/fig6_case_selection.csv` |
| T3-reg1 | kd9 K1 / 一步 liberty_s0 与 V3-T0-K1D1 对比 | ✅ 执行键 101/101，覆盖率差 0.0 |
| T3-reg2 | kd9 K4 / CDGR liberty_s0 与 V3-T0-D1 对比 | ✅ 执行键 101/101，覆盖率差 0.0 |
| T3-smoke | K8 / 一步、K8 / CDGR 在 dunnottar 上跑 12 步 | ✅ 峰值显存都是 30.5 GB（与 K4 相同），无需分块 |
| T3-run | K2D1 / K2D2 / K8D1 / K8D2，各 70 条闭环（共 280 条） | ✅ 2026-11-11 23:45 全部完成，无失败；2026-11-12 重建 manifest：280 条全部 COMPLETE（官方覆盖重放逐位一致），原 1,050 行逐字节不变。日志 `work_dirs/cvpr_results/exp9_ablation_qualitative/logs/t9_chain.log` |
| F5-time | 8 个配置在 14 条 V3-T0-D1 轨迹上做独占计时重放（K4D2 也重测，与 R2 对照） | ✅ 8 × 14 条，每配置 1,260 次决策（t = 10..99），L40S，开跑前 GPU 进程 0；K4D2 picks 1400/1400，重测 3.230 s vs R2 3.259 s（−0.9 %）。日志 `.../timing/logs/` |
| T3-table | Table 3 汇总（8 格，K = 1/2/4/8 × One-Step / CDGR） | ✅ 2026-11-12 00:30 `fig/table3/table3_hypothesis_planning.{csv,tex,pdf,png}` + per-scene / K 效应 / CDGR 效应 / K = 1 噪声复核 / manifest / checks；旧 4 格版存档 `fig/table3/archive/20261112/`（SHA256SUMS）。K4 CDGR = Table 1（0.420 / 0.633 / 0.763 / 0.646 / 0.911）。CDGR − One-Step 每档 K 的 AUC@20 / AUC@100 都显著为正（+0.015 – +0.029）；K 相对 K = 4 的差多数不显著。报告 `reports/03_TABLE3_RESULTS.md` |
| F5 | Figure 5 精度–决策延迟（双面板 AUC@20 / AUC@100） | ✅ 2026-11-12 00:30 `fig/fig5/fig5_accuracy_latency_tradeoff.{pdf,png,csv}`；旧雷达图存档 `fig/fig5/archive/radar_20261110/`（SHA256SUMS）；`make_figures.py` 不再写 fig5，`run_all.sh` 改调 `make_table3.py` / `make_fig5.py`。延迟中位数：One-Step 0.51 / 0.56 / 0.78 / 1.33 s，CDGR 1.28 / 1.81 / 3.23 / 5.90 s（K = 1/2/4/8），MAGICIAN 5.98 s。`validate.py` 34/34 PASS。报告 `reports/06_FIGURE5_VALIDATION.md` |
| T4-code | 子类 + 训练包装 + 规划器 hook（`scripts/table4/`，不改冻结核心） | ✅ CPU 检查 67/67（`reports/table4_code_check.md`） |
| T4-smoke | S1 过拟合冒烟（两个臂）、S3 新闭环入口用 T0 权重回归 liberty_s0、S4 两个臂各 3 步闭环 | ✅ 21:44 全部通过：S1 loss 下降 0.81 / 0.83，梯度与初值核对都通过；S3 执行键 101/101、覆盖率差 0；S4 两个臂的规划器分别构建为 V3ModelT4（输入 14 / 67 通道）。原计划： gpu114 GPU0 计时结束后自动运行（`scripts/table4/t4_smoke_chain.sh`，日志 `work_dirs/.../table4/smoke_chain_gpu114_g0.log`）；为此 GPU0 设了跳过标记 `logs/SKIP_gpu114_g0`，不再自动加入闭环 |
| T4-train | 两个臂各 40K 步 × 4 卡 | ✅ Explicit-only 15:05 结束（EMA 40000，sha 24f4b38d…）；Latent-only 15:42 结束（EMA 40000，sha 9d4cb70c…）；都未早停。40K 验证（越低越好）：fm 0.095 / 0.135（T0 0.090），brier 0.091 / 0.115（T0 0.079），ES 7.42 / 11.53 vox（T0 6.37） |
| T4-loop | 两个臂各 70 条闭环（All-14 × 5 起点，D1，与 V3-T0-D1 相同流程） | ✅ Explicit-only gpu115 15:11–17:00，Latent-only gpu114 15:44–17:41；140/140 完成，无失败，official replay 全部逐位一致；规划器 stderr 的 T4_MODEL 行 70/70 确认 cond 开关和输入通道（14 / 67）。日志 `work_dirs/.../logs/t4_chain.log` |
| T4-table | Table 4 汇总（Full RayForge / Latent-only / Explicit-only） | ✅ 17:50 `fig/table4/table4_ray_conditioning.{csv,tex,pdf,png}` + effects / per-scene / 训练验证 / manifest / checks（7/7 PASS）。All-14 AUC@20 / 50 / 100 / Cov@20 / Final：Full 0.420 / 0.633 / 0.763 / 0.646 / 0.911；Explicit-only 0.420 / 0.633 / 0.757 / 0.646 / 0.897；Latent-only 0.384 / 0.601 / 0.737 / 0.607 / 0.895。Latent-only − Full 五项都满足解读规则（AUC@100 −0.027，13/14 场景输）；Explicit-only − Full 只有 Final −0.014 满足（主要来自 colosseum、neuschwanstein）。报告 `reports/04_TABLE4_RESULTS.md` |
| T4v2 | Table 4 V2：Brier / fair-ES / oracle regret（固定状态：户外 Dev-5 495 + Train 260 + 室内 90），加闭环 AUC@100 / Final | ✅ 19:16 完成，845 个状态 × 3 个模型，检查 8/8 PASS。`fig/table4/table4_v2.{csv,tex,pdf,png}` + `table4_v2_effects.csv` / `table4_v2_fixed_states.csv` / `table4_v2_checks.csv`。Dev-5 上 Brier / ES / Regret：Latent only 0.173 / 12.6 / 0.327，Explicit only 0.077 / 6.14 / 0.228，Full 0.076 / 5.95 / 0.225。Latent − Full 三项都显著；Explicit − Full 只有 ES +3.3% 显著（按轨迹 CI）。报告见 §7.1 |
| F6 | Step-20 观测覆盖 | ✅ v3 彩色版素材已交付给用户自行排版：`fig/fig6/fig6_v3_sources/`（主图草稿、全部单面板含第 1 列候选、Cov@20 表、校验图、README、SHA256）；v1 在 `fig/fig6/archive/v1_20261111/` |
| F4 | 多假设图 | ✅ v3（RGB 相机视图 + GT + 4 个假设，4 行：Redeemer / Bannerman / TbHJ L2 / oLBMN L2）素材已交付给用户自行排版：`fig/fig4/fig4_v3_sources/`（带边界线和不带边界线的面板、高分辨率面板、原始 RGB、色尺、数组、README、SHA256） |
| T3K2 | Table 3 的 K = 2 噪声图复核：V3-T0-K2D1-N2 / V3-T0-K2D2-N2（噪声图 2、3），各 70 条闭环；规则在运行前确定：K = 2 行 = 噪声图 {0,1} 与 {2,3} 两次运行的逐场景均值 | 🔄 Unseen-6 ✅（15:47，60/60，official replay 全部逐位一致，配对检查 30/30 + 30/30）；其余 8 个场景运行中（预计 16:30–16:45）。2026-11-16 15:21 启动（gpu_queue 8 个任务：gpu115 4 卡 + gpu114 4 个临时 worker g114x，每卡 3 个 t1_queue worker；Unseen-6 先跑，dunnottar 单独占卡）。代码 `scripts/table3_k2/`（kd9b = kd9 副本，只多允许 K = 2 + 偏移 2）；冒烟：偏移 0 的 K2D2 liberty_s0 10 步与存档逐位一致（执行键 11/11、覆盖率、每步 h_value_k / d 分数），偏移 2 的 t = 0 样本 0/1 最接近 K4 样本 2/3，握手 noise_maps [2,3]。改动前副本 `manifests/backup_20261116_t3k2/`。汇总 `bash scripts/table3_k2/t3k2_collect.sh` |

## 事件
- 19:17：暂停 EXP8-R2 室内部分（见 `efficiency/exp8_r2/STATUS.md`）。
- 19:23：gpu115 四卡作业 3497835 启动，未抢占任何作业。gpu114 起 4 个队列 worker。
- 19:24–19:28：kd9 回归与 K8 冒烟测试（队列任务 exp9_a1..a4，日志在 `work_dirs/cvpr_results/gpu_queue/logs/`）。
- 19:30：登记 V3-T0-K{2,8}D{1,2}（`table1/MODEL_REGISTRY.yaml` 只新增条目），在 `t1_queue.sh` 中新增一个 case。改动前的副本和 SHA256 在 `manifests/backup_20261111/`。
- 19:30：两条回归均通过；启动 280 条闭环和 Figure 5 计时（进程用 setsid 启动：gpu115 在作业 3497835 内，gpu114 在 vscode-dev 内）。
- 20:00：Table 4 代码完成（CPU 67/67）；gpu114 GPU0 的计时结束后先跑 T4 冒烟。Fig 6 按冻结规则选例：pantheon、colosseum、redeemer（户外 start 0），QUCTc6BB5sX_L0、TbHJrupSAjP_L2（室内 HO-12）。
- 20:05：K8D2 14/70，共享 GPU 下每条约 29 分钟，无失败。dunnottar 只有一个 worker，是瓶颈。gpu114 GPU2 计时结束后改为 1 个 dunnottar 独占 worker（`t9_dun_helper.sh`，跳过标记 SKIP_gpu114_g2）。
- 21:28：Fig 4 户外草稿完成。同意加严的排除来源（逐状态背面检查）；图注用实测统计（不一致射线中位数 4.4%）。批准室内 GPU 回放（gpu114 GPU0，冒烟之后）。
- 21:45：T4 冒烟全部通过；两个节点已挂好训练等待脚本。Fig 4 v2（彩色左列；选例改为最大值 + 第 90 百分位）和 Fig 6 v2（彩色）由 agent 在 gpu115 GPU1 上渲染。
- 22:28：Table 3 进度 K8D2 69/70、K2D2 20/70、K8D1 5/70、K2D1 5/70，无失败。Fig 4 室内回放已完成 10/12 层（每层约 3.5 分钟）。gpu114 GPU2 计时结束，已改为 1 个 dunnottar 专用 worker。
- 22:55：用户决定自己排版 Fig 4 / Fig 6 的最终版。两张图的原始素材已分别导出到 `fig/fig4/fig4_v3_sources/` 和 `fig/fig6/fig6_v3_sources/`。
- 23:45：Table 3 的 280 条闭环全部完成（K2/K8 × 一步 / CDGR，各 70/70），无失败；Fig 5 的 8 个配置计时也已结束。
- 23:47 / 23:51：Table 4 两个臂的 S2 冒烟通过，40K 正式训练自动开始，8 张卡全部用于训练；之后的定性图工作只用 CPU。
- 00:15：用户确定 Fig 4 最终用 3 行（setA Bannerman、setB Colosseum、setB QUCT L1）。另要求更多户外候选、分歧更大的案例：在现有 180 个状态池内按整幅分歧比例重新排序（规则见 01_GAP_ANALYSIS），只用 CPU 出候选表。Table 3 / Fig 5 汇总已开始（CPU）。
- 00:30（11-12）：Table 3 / Fig 5 汇总完成（CPU）。重建 manifest（新增 K2/K8 共 280 条 COMPLETE）；Table 3 八格、Fig 5 双面板写入 `fig/table3`、`fig/fig5`，旧版存档带 SHA256SUMS；共享脚本（cvpr_lib / build_manifest / make_tables / make_figures / run_all / validate / make_reports）改前副本在 `manifests/backup_20261112_t3f5/`。validate 34/34 PASS。结论：CDGR 在每档 K 都显著优于 One-Step；K 的效应小且多数不显著，数据不支持“K = 4 最优”。
- 15:05：Table 4 Explicit-only 训练结束（rc 0）。15:10 发布 final.pt（EMA 40000，sha 24f4b38d…）；登记 `V3-T0-EXPLICIT-ONLY-D1`，`t1_queue.sh` 新增两个 case。改动前的副本与 SHA256 在 `manifests/backup_20261112_t4/`。15:11 在 gpu115 启动 70 条闭环。
- 15:12：在 gpu114 挂上 Latent-only 训练后续链：训练结束 → 选模 → 登记 → 闭环。
- 15:42–15:44：Latent-only 训练结束（rc 0）。后续链自动完成：选模（EMA 40000）→ 登记 `V3-T0-LATENT-ONLY-D1`（yaml 校验通过）→ 在 gpu114 启动闭环。
- 17:00 / 17:41：Table 4 两个臂的闭环先后结束（Explicit-only gpu115，Latent-only gpu114），各 70/70，无失败。
- 17:50：重建 manifest（新增 2 × 70 条 COMPLETE，原 1,470 行逐字节不变；改动前副本在 `manifests/backup_20261112_t4table/`）；`cvpr_lib.METHODS` 增加两个 table4 条目。Table 4 写入 `fig/table4/`，报告 `reports/04_TABLE4_RESULTS.md`。8 张 GPU 已空闲。
- 18:40：用户批准 Table 4 V2（Brier / fair-ES / oracle regret，保留 AUC@100 和 Final）。18:50 回归通过：R1 D-v2 与 F 行逐位一致，R2 D1 与 T1 闭环日志逐位一致，室内与 eval_fixed 逐位一致。之后在 8 张卡上启动固定状态评估。
- 19:16：Table 4 V2 的固定状态评估全部完成（63 条轨迹，无报错），已汇总成表，16 个 worker 正常退出，8 张卡空闲。
- 15:21（11-16）：T3K2 启动：登记 `V3-T0-K2D{1,2}-N2`（cvpr_lib.METHODS、MODEL_REGISTRY.yaml 只新增条目，t1_queue.sh 新增一个 case，build_manifest.py 只对 K ≠ 1 且偏移 ≠ 0 的行写噪声键说明）；140 条闭环进 gpu_queue（任务 t3k2_*）。gpu115 作业 19:23 到期，18:45 起该节点不再开新回合。
- 15:47（11-16）：T3K2 Unseen-6 完成（2 × 30 条，无失败）。manifest 只新增两个 id 的行（原 1,610 行不变；改动前副本在 `manifests/backup_20261116_t3k2/`）。Table 3 v4（Unseen-6，K = 1 = 噪声图 0-3 四次均值，K = 2 = {0,1} 与 {2,3} 两次均值）写入 `fig/table3/table3_hypothesis_planning_v4.*`、`table3_v4_effects.csv`、`table3_v4_k2_replicates.csv`。Unseen-6 AUC@20 / AUC@100 / Final：One-Step K2 图 {0,1} 0.395 / 0.765 / 0.914，图 {2,3} 0.396 / 0.750 / 0.903，均值 0.395 / 0.757 / 0.909（K4 0.401 / 0.756 / 0.901）；CDGR K2 图 {0,1} 0.433 / 0.784 / 0.922，图 {2,3} 0.430 / 0.780 / 0.929，均值 0.431 / 0.782 / 0.926（K4 0.432 / 0.783 / 0.930）。K2 均值 − K4 的 95 % CI 全部含 0。All-14 待其余场景完成后由 `scripts/table3_k2/t3k2_collect.sh` 生成。
- 16:10（11-16）：**T4-U6 启动**（用户批准用 8 张卡补跑 Table 4 预测列，覆盖全部 6 个未见场景）。
  - 冻结配置 `configs/table4_u6_fixed_set.json`（sha c584213b…）：V3-DV2-KSV 的 Table 1 闭环，6 个场景 × 5 个起点 × t = 0, 5, …, 95。
  - eiffel / sestino 的起点 0/2/4 复用 Experiment F 的 oracle 和 F 行（18 个文件，sha 已核对）。
  - 包装脚本 `scripts/table4/u6/`。工作目录 `work_dirs/.../table4/fixed_u6/`，表 4 组为 u6_lr1。
  - 阶段：oracle 24 条（gpu114 + gpu115 共 8 张卡）→ 背面检查 30 条 → F 行 24 条 → 3 个臂的预测评估 30 条。
  - 回归测试：conf_eiffel_s0（t ≤ 10）经新包装脚本重跑，须与 F 行、lr1 行逐位一致。
  - gpu115 的作业 19:23 到期，18:45 后不在该节点开新任务。
- 17:03（11-16）：**T4-U6 完成**。各阶段全部退出码为 0：oracle 24、背面检查 30、F 行 16 个 worker、预测评估 16 个 worker；8 张卡已空闲。
  - 回归 PASS：conf_eiffel_s0 在 t ≤ 10 上与 F 行、lr1 行逐位一致；新生成的 480 个状态回放与闭环日志逐位一致。
  - 有效状态 391/600（排除相机在模型内部的状态），三个变体指标都有定义的 363 个。
  - **Table 4 v5**（`fig/table4/table4_v5.*`，README_v5）：

    | 变体 | Hit F1 (%) | 深度误差 (%) | AUC@20 | AUC@100 | Final |
    |---|---|---|---|---|---|
    | 只用 latent | 51.5 | 19.0 | 0.408 | 0.763 | 0.907 |
    | 只用几何 | 68.6 | 12.7 | 0.430 | 0.780 | 0.913 |
    | 两者都用 | 72.0 | 12.2 | 0.440 | 0.786 | 0.927 |

  - 两者都用 − 只用几何：F1 +3.4，6/6 个场景，显著。
