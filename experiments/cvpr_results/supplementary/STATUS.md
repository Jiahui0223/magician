# 补充材料实验状态看板（RUN_PLAN v1，用户 2026-11-19 批准）

批准范围：
- 连续跑 A1 + A3 → B3（含协议 v1.1 的 4 项改动）→ A2 + A2-ext；
- 预先定好：主文 Table 2 换成 5 个起点的版本，不论结果如何；
- 主文 Fig. 5 不重画；
- 不跑 B1、B2 和 C 层。

| 编号 | 任务 | 资源 | 状态 | 时间 | 结果 / 备注 |
|---|---|---|---|---|---|
| S0 | 修复冻结文件 | – | ✅ | 11-19 16:31 | 见下方事件记录 |
| S1 | A1 冒烟：rep 0 的 barts s0 与 Table 1 逐位一致 | 队列第一条 | ✅ | 16:32–16:50 | BITWISE_OK：101 个动作 + 官方覆盖曲线逐位一致；规划器 hello 的权重 sha、D-v1 策略 / 配置 sha 也与 Table 1 一致 |
| S2 | A3：T0 + D-v2，All-14 × 5 = 70 条 | gpu114 + gpu118 | ✅ | 16:32–18:20 | 70 / 70。Colosseum Final 0.720 → 0.867（平台期消失，5 个起点 0.86–0.87）；Unseen-6 AUC@100 +0.006 [+0.001, +0.012]；All-14 AUC@100 +0.010（CI 含 0）。主行仍是 D1。`exp_a3_t0_dv2/FINAL_REPORT.md` |
| S3 | A1：rep 1 / 2，All-14 × 5 × 2 = 140 条 | gpu114 + gpu118 | ✅ | 至 19:50 | 140 / 140。Unseen-6 三 rep 均值 AUC@20 0.428±0.006、AUC@100 0.785±0.002、Final 0.929±0.002；每个 rep 相对 MAGICIAN 的 AUC@20 / AUC@100 都显著（6/0）。`exp_a1_seed/FINAL_REPORT.md` |
| S4 | B3：St. Sofia，协议 v1.1 工程 + 回归 | CPU + 1 卡 | ✅ | 16:35–20:00 | 5 项补丁（含 19:52 发现的位姿表）全部回归通过：em2 相等、加载哈希逐位、barts s0 整条 episode 逐位、位姿表 3 场景逐位 + St. Sofia 2938 行 0 不一致 |
| S5 | B3 正式运行，45 条 | gpu118 + gpu114 | ✅ | 19:39–20:28 | 45 / 45。St. Sofia：Ours 0.513 / 0.854 / 0.995 vs MAG 0.433 / 0.742 / 0.888（SCONE 的 AUC@20 0.549 最高）；Unseen-7 Ours−MAG Final +0.041 [+0.008, +0.079]；s0 起点在网格内（背面 0.314），不用于画图。`exp_b3_sofia/FINAL_REPORT.md` |
| S6 | A2 + A2-ext：140 条独占计时重放 | gpu118 | ✅ | 11-19 20:30 – 11-20 01:36 | 140 / 140 有效。Unseen-6 达到 80% 的时间 287 → 122 s（2.35×），配对更快 25/27；All-14 241 → 129 s（1.87×）；起点 0 与 R2 相差 ≤ 0.3%（中位）。主文 Table 2 换成 v4。`exp_a2_time_to_target/FINAL_REPORT.md` |
| S7 | 图表生成与渲染 | CPU + gpu118 | ✅ | 11-20 | 表 S1–S10 全部完成（S4 = table_uav，S9 带出处）；公式一节完成；图 S1–S9 全部完成（S4 的 MP3D 两行跳过：现有脚本只支持 Fig. 6 清单和第 20 步，需要新写掩码代码）。渲染都是每卡 1 个进程、每进程 2 线程，结束后 GPU 无遗留进程 |
| S8 | Video 1 试做：Bridge s3 + Barts s2（Fig. 3 预定顺序的前两个场景）× Ours / MAGICIAN × v1（跟随相机、地图逐步长出）/ v2（固定俯视、表面按首次观测上色） | gpu118 GPU 0–3，每卡 1 进程、2 线程 | ✅ | 11-20 20:15–21:45 | 4 段视频：`fig/video1/video1_{v1,v2}_{bridge_s3,barts_s2}.mp4`（1920×1080，30 fps；v1 39 s 约 45 MB，v2 30 s 2.5–5 MB）+ 缩略图。v1 跟随相机试过 3 版（贴身 → 后上方 → 距离随观测深度自适应）。渲染每卡 1 进程、2 线程，GPU 已空。等用户看效果再决定是否做全部场景 |
| S9 | Video 1 v1.1：只用 v1；室内跟随相机防穿墙（Barts 背面帧 75 % → 0 %）；加真实规划时间时钟（A2 计时；每个视频约 40 s，按比例取倍速：Barts 26×、Bridge 20×）；Bridge s3 + Barts s2 | gpu118 GPU 0–3，每卡 1 进程、2 线程 | ✅ | 11-21 | `fig/video1/video1_v1.1_{barts_s2,bridge_s3}.mp4`（39.8 s / 38.9 s；Barts 26×、Bridge 20×；Ours 344 s vs MAGICIAN 717 s、448 s vs 533 s；两边都完成后时钟停住）。室内跟随相机背面帧 0 %（之前 51–73 %）。GPU 已空 |
| S10 | 规划深度消融 PD-v1：V3-T0，Unseen-6 × 5 起点；深度 3 / 4（冻结 D-v1 策略 d2 / d4）+ 深度 5（pd_config.yaml 新增 d5，beam 3）；深度 1 / 2 复用正文 Table 4 记录 | gpu118 + gpu113（新申请 job 3555377），8 卡，每卡 2 个 worker，CAPS | ✅ | 11-21 17:30–21:20 | 90 / 90，0 失败。Unseen-6（AUC@20 / AUC@100 / Final）：深度 1 0.401 / 0.756 / 0.901（相对深度 2 三项都显著更差），深度 2 0.432 / 0.783 / 0.930，深度 3 0.421 / 0.779 / 0.929，深度 4 0.425 / 0.776 / 0.911，深度 5 0.427 / 0.782 / 0.911（3–5 相对深度 2 都不显著）；闭环日志的决策中位数 2.2 / 8.7 / 15.1 / 20.8 / 23.5 s（共享 GPU，只作相对比较）。`exp_d_depth_gt/results/` |
| S11 | GT 深度上限 DGT-v1：模拟器渲染真实首次命中深度（合法候选 + 网格邻居）→ 规划器替换生成样本；V3-T0-D1-GT（两步）+ V3-T0-DEPTH1-GT（一步）；回归 V3-T0-D1-GTOFF barts s0 必须与 Table 1 逐位一致后才开始 | 同上 | ✅ | 11-21 17:30–21:50 | 两步 GT 0.458 / 0.796 / 0.921（相对 Seen2Map ΔAUC@20 +0.026 [−0.004, +0.047]，5/1 场景）；一步 GT 0.427 / 0.781 / 0.916（ΔFinal −0.014 显著，其余不显著）。一步 GT 首轮因 kd_config 路径错误在启动时失败，修正后 30 / 30。图 `fig/fig5/fig5_v1`，报告 `exp_d_depth_gt/FINAL_REPORT.md` |
| S12 | Video 1 v4：第三段由 Neuschwanstein s0（Ours Final 0.941 < MAG 0.944）换成 Eiffel Tower s4（select_v4_segment.py：Unseen-6、去掉已有场景和 inside-mesh 起点，硬条件 AUC@20 / Final / 规划时间均优于 MAG，三项平均名次最小）| gpu113 GPU 0–1，每卡 1 进程、2 线程 | ✅ 渲染 | 11-23 20:57–21:25 | Eiffel s4：AUC@20 0.510 vs 0.398，Final 0.946 vs 0.918，100 步 297 s vs 548 s；视角 330°/55°；1190 帧 × 2；`fig/video1/video1_v4_part1.mp4`（只有这一段），用户认可 → **v5** = `fig/video1/video1_v5.mp4`（Barts s2 → Bridge s3 → Eiffel s4，其余同 v3）|

**资源与位置：**
- gpu114：作业 3517076，4 卡，每卡 3 个 worker，20:35 后不再认领新任务（作业 21:04 到期）。
- gpu118：作业 3550785，4 卡。每卡的 worker A 先跑 Dunnottar（独占），worker B / C 等这张卡上的 Dunnottar 跑完再开始。
- 队列：`supplementary/scripts/supp_queue.sh`，任务清单在 `work_dirs/cvpr_results/supplementary/cl/jobs/`。
- 规范记录：`work_dirs/cvpr_results/supplementary/episodes/<MODEL>/`。

## 事件记录

**2026-11-19 16:28：** 第一次启动，18 条全部在规划器启动时退出。
- **错误：** `INVALID: frozen files changed: m_world.py, t5_diagnostic.py`。
- **原因：** 11-18 整理 experiments/ 时，`rewrite_paths.py` 的 R2 规则把这两个冻结文件里的 `"experiments", "exp_vis"` 改成了 `"experiments", "exp2_baseline", "vis"`，每个文件 1 处。
  - 这两行只在旧的 EXP2 世界模型（`build_world_model`）和 T5 冻结清单（`code_files`）里用到，不在 D1 / D-v2 闭环路径上。
- **处理：**
  - 原样撤销这 1 处改写，两个文件的 sha256 恢复为冻结值：m_world `5ff0b863…`，t5_diagnostic `a13b4561…`；
  - `v2_frozen.verify_frozen()` 返回 True，26 个冻结文件全部一致；
  - 改写后的版本备份在 `work_dirs/archive/experiments_cleanup_20261118/frozen_revert_20261119/`；
  - 18 次失败的输出移到 `cl/failed_frozen_guard_20261119/`，重试计数从零开始。
- **复查：**
  - 闭环路径上（exp3b、exp5 task1 / task2、exp6_v3 D / E / H / shared、exp4 ablation、seen2scene）没有其他被改写的文件；
  - 改写过的 `exp3b_paths.py` 不在冻结表里，新路径存在；
  - A1 的 rep 0 冒烟会逐位核对整个闭环。
- **16:32：** 重新启动。

**16:51：** 21:06 自动执行 `supp_release_host.sh gpu114`，释放 gpu114 到期时被中断的任务，日志写入 `cl/logs/release_gpu114.log`。

**17:10：** 两条 A3 任务（bridge s1、s2，都在 gpu114 的 GPU 1 上）因为显存不够失败（CUDA OOM）。
- **原因：** 同一张卡上同时跑三条 bridge 的规划器（每条峰值约 12.4 GB）加三个模拟器，超过了 44.5 GiB。任务清单把同一场景的 5 个起点排在一起，大场景容易撞到同一张卡上。
- 失败的输出已按规则移到 `cl/failed/`，会自动重试。重跑是确定性的，结果与正常运行逐位相同。

**17:14：** 换成 v2 worker（`scripts/supp_worker_v2.sh`）。运行命令与 v1 完全相同，只改了认领规则：
- **按显存预算认领：** 每张卡预算 42 GB，每条任务按场景 / 方法的历史峰值预留，例如 bridge 18、colosseum 15、MACARONS 23、Dunnottar 36。认领前把这张卡上所有未完成认领的预留量加起来（v1 的也算），加上新任务放不下就跳过，先认领能放下的较小任务。
- **加锁：** 同一张卡上的检查和认领用 mkdir 锁。
- **worker 数：** 每卡 4 个。
- **gpu114：** 只跑 A1 / A3（`NO_B3=1`），20:35 后不再认领新任务。
- **gpu118：** 先跑 B3 回归（V3-T0-D1-B3REG barts s0），再跑 A1 / A3，最后跑 St. Sofia。
- **旧 worker：** v1 worker 通过 `STOP_<MODEL>` / `STOP_B3` 标记，跑完手上的任务就退出。还在等待的 v1 B3 启动器已直接关掉，它当时还没开始任何任务。

**17:23–17:40：** gpu118 上 177 次任务启动失败。
- **原因：** 每节点 16 条任务、每条约 260 个线程（torch / OpenBLAS 默认按 64 核开线程池），超过了每用户 4096 的线程软上限，进程在创建 OpenBLAS 线程时段错误退出。你的 Claude 在 gpu118 上也无法 fork。
- B3 回归（经启动器重跑 barts s0）在此之前已通过：**BITWISE_OK**。

**17:40–18:03：** 按你的要求降线程。
- 两次误判先记下：我曾准备提高 ulimit，没有执行；我用 `pgrep -f` 时误杀了自己的 shell。
- 每个节点只保留进度最多的任务，其余结束后释放。被结束和取消的尝试都归档到 `cl/failed_trim_20261119/`，177 次线程失败归档到 `cl/failed_nproc_20261119/`。这两类都不计入重试次数。

**18:01：** v4 worker（`supp_worker_v4.sh`）：每张卡最多同时跑 MAXJ 条任务，仍保留显存预算；可选 CAPS=1（OMP / OpenBLAS / MKL / NumExpr 线程 = 2）。
- **gpu118：** 4 张卡各 1 条（默认线程），约 2300 个线程（56%）。
- **gpu114：** 只用 GPU 0、1 各 1 条。vscode 交互步本身就占约 1940 个线程，那里余量小。
- **限线程回归：** barts s0 rep 0 在 CAPS 下重跑（gpu118 GPU 3，`supplementary/caps_test/`），每个模拟器进程只有 5 个线程，原来是 129 个。如果与 Table 1 逐位一致，就改为 CAPS + 每卡 2 条。

**18:12：** 限线程回归 **通过**。
- barts s0 rep 0 在 OMP / OpenBLAS / MKL / NumExpr 线程 = 2 下，101 个动作和官方覆盖曲线与 Table 1 **逐位一致**，Final 0.99893。
- 耗时 682 s，默认线程约 1050 s。
- 记录在 `work_dirs/cvpr_results/supplementary/caps_test/`。

**18:13：** 切换到 v5 worker（`supp_worker_v5.sh` = v4，停止标记 STOP5），CAPS=1、MAXJ=2，两个节点 4 张卡各 2 条。
- 新任务每个 python 进程 5 个线程，原来 129 个。
- v4 收到 STOP4 后跑完手上的任务退出。
- **gpu118 的任务顺序：** B3 回归（已完成）→ A1 / A3 → St. Sofia。gpu114 只跑 A1 / A3，20:35 后不再认领。

**预计完成时间：** A1 / A3 / B3 约 21:30–22:30；A2 计时约 6 h，明早约 04:00–05:00。

**19:39：** B3 St. Sofia 在 gpu118 上开始（MAG-B、FisherRF 先跑）。

**19:51：** gpu114 改跑 St. Sofia 的短任务，排除 MAG-B 和 MACARONS，20:30 后不再认领。`supp_release_host.sh` 已补上 B3 模型，21:06 自动释放。

**19:52：** St. Sofia 上 Ours 的 4 个模型（D1、rep 1 / 2、D-v2）共 20 条任务，规划器都在启动时退出。
- **原因：** `FileNotFoundError work_dirs/exp6_v3/H/pose_tables/sofia_church.npz`。H / D 系列规划器每个场景需要一张官方设置网格的位姿表（每个位姿的 R、T、中心）。11-03 的数据审计只查了 V2 系列规划器，没有列出这一项。
- 基线方法（MAG-B、FisherRF、SCONE、Random、MACARONS）不受影响，照常运行。
- 已用 `STOP5_<MODEL>` 暂停这 4 个模型。

**19:55–20:00：** 补上协议 v1.1 的第 5 项：St. Sofia 位姿表。冻结文件和冻结目录都不改。
- **生成：** `exp_b3_sofia/scripts/b3_pose_table.py` 原样调用 `exp6_v3/H/scripts/build_pose_tables.py` 的 `main()`，只把输出目录改到 `b3_sofia/protocol_v1_1/pose_tables/`。这张表只由 settings.json 和 MAGICIAN 的相机代码算出，不用网格模型和 GT。
- **回归：** 用同一代码重建 barts、pantheon、sestino 三张表，与冻结表 **逐位一致**。
- **核对：** St. Sofia 的表有 8640 个位姿，与场景登记一致。用 384 条 St. Sofia MAG-B 服务记录核对 2938 行合法位姿（R / T / 中心），**0 处不一致**。
- **读取：** 启动器加了 `d_policy` 钩子，只在冻结目录里没有该场景的表、而 v1.1 目录里有时，才改读 v1.1 目录。配置文件本身不变，因此 config sha 不变。
- **重跑：** 20 次启动失败归档到 `cl/failed_posetable_20261119/`，不计入重试；删除 `STOP5_<MODEL>` 后，20:00 起重新运行。日志确认窗口表和位姿表都读自 v1.1。

**11-20：** Fig. S6 完成（`fig_s6_hypotheses/`）。
- **选例规则：** 先写定 `SELECTION_RULE.md`，再排名、再出图。
  - 典型例：每个未见场景取 flip share 的中位数。
  - 失败例：phantom_area 最大的两个状态（来自不同场景）。
  - 室内：HO-12 中位数。
- **选出的状态：**
  - 典型：Alhambra s3 t20、Neuschwanstein s3 t20、Eiffel s0 t0、Bridge s2 t10、Barts s0 t0、Sestino s3 t0；
  - 室内：QUCT L0 S31 t20、2azQ L1 S53 t20；
  - 失败：Bridge s4 t10（缆索被填成整片）、Neuschwanstein s0 t0（远处地形被放得太近）。
- 没有新推理，所有守护检查逐位通过。
- **又一处整理遗留：** `fig/experiments/ablation_qualitative/scripts/fig4/fig4_v2_scene.py` import 的 `fig/fig2/scripts/s1_scene_thumbs.py` 11-18 被移到了 `work_dirs/archive/cvpr_results_cleanup_20261118/`，Fig. 4 的渲染脚本无法原地运行。S6 通过 sys.path 读取归档副本，没有改任何文件。是否恢复，待用户决定。

**11-20：** Table S9（超参数，`tables_s/table_s9_hyperparameters.{md,tex}`）和公式一节（`formulas/METRICS.md`、`metrics_section.tex`）完成，每项都注明出处 `file:line`。
- **核对：** G2 协议 sha256 `83dd7436…` 与其 `.sha256` 文件一致；模型共 23,539,622 个参数（VAE 编码器 559,680；解码器 585,188，只在训练时用；射线编码器 60,864；U-Net 22,333,890）。
- **Energy score：** 公平估计量，范数为每个视角已标注未知射线上的均方根，"没有命中"编码为整段未知弧长，单位为 0.011 模型单位的体素。已对照 `g2_prob.py:63-71` 核对。
- **没找到：** dropout、除零初始化输出层以外的权重初始化、FLOPs。
- **文档与代码不一致（写论文时注意）：**
  1. `d_config.yaml:3` 写的是 V3-T1 权重；Seen2Map 运行时用 T0 覆盖（`t1_queue.sh:39`，运行记录里的 sha 已核对为 T0）。
  2. `FROZEN_CONFIG.yaml:25`、闭环 `PROTOCOL.md:35`、`exp6_v3/protocol.md:22` 仍把规划器写成 Greedy-NV + DistP1，不是 D1。
  3. `exp6_v3/README.md` 和 `CVPR_MODEL_AUDIT.md` 把带交叉注意力的 T1 当主模型；T0 的文档是仓库根目录的 `V3_T0_D1_MODEL_ARCHITECTURE.md`。
  4. `SCENE_REGISTRY.yaml:17` 写 S-c 有 44 / 180 条轨迹，T0 训练清单的计数是 42 条 S-c、138 条训练，未核清。
  5. 同名指标口径不同：Energy score 在 Table 5 用计数弧长，在 checkpoint 选择和 G2 验证集用连续形式；"深度误差"在 Table 4 是相对 z 深度（%），在 G3 表里是绝对射线距离。
- `.tex` 没有编译过（节点上没有 LaTeX），只用脚本检查了括号、环境和转义。
