# MAGICIAN "25×" 单候选覆盖增益计时声明审计（EXP8-R2，只读 CPU 审计，2026-11-11）

**范围：** 只读审计。没有运行 GPU 代码，没有提交 Slurm 作业，没有修改任何已有文件。本文件是唯一新建的文件。

**标签（每条陈述后标注）：**
- `[Paper]`：Directly from paper，含补充材料。
- `[Code]`：Directly from code。
- `[EXP8]`：Measured by us (EXP8)，由原始逐步日志重新计算。
- `[not specified]`：来源中没有给出。
- `[Derived]`：只对上面几类来源的数字做除法或比值，不引入新信息。凡是带条件的推导，都写明了条件。
- `[Proposal]`：§5 的复现建议，不是事实陈述。

---

## 0. 来源与可获取性

| 来源 | 状态 |
|---|---|
| 论文 PDF（CVPR 2026 open access，10 页） | WebFetch 返回 HTTP 403；改用 `curl` 加浏览器 UA 后下载成功（sha256 前缀 `056a32db2eef16f1`）。副本：`/tmp/claude-723282/-bsuscratch-jiahuizhang-projects-occupancy-seen2scene/d0f59b60-1dec-45a8-bd11-10c8b566010e/scratchpad/dl/paper.pdf` |
| 补充材料 | 论文 html 页给出的链接是 `https://openaccess.thecvf.com/content/CVPR2026/supplemental/Li_MAGICIAN_Efficient_Long-Term_CVPR_2026_supplemental.pdf`。已下载，8 页，sha256 前缀 `29a0f9cb44a2b096`，与 paper.pdf 同目录 |
| arXiv 2603.22650（16 页） | 已下载。计时句与 CVPR 版逐字相同，补充材料中的 V100 句也相同 |
| 官方代码（实际执行的版本） | `work_dirs/exp5_future_view/task0/magician_comparison/external/MAGICIAN`，即上游 `shiyao-li/MAGICIAN` 的 e697009，未修改（`git status` 只有 `weights` 软链接未跟踪）。我们的 adapter 通过 `MAGICIAN_ROOT` 导入的就是它（`adapters/magician_core.py:21-26`）。**下文的官方代码行号都指这个 clone** |
| `/bsuscratch/jiahuizhang/projects/occupancy/MAGICIAN` | 是 fork：03df76e 为上游 1aad178 的 squash 导入，HEAD 为 18ae34a，另有未提交的修改。`magician_planning.py` 比上游多出 +648 行（我们的 hallucination audit 等）。对应行号：`render_gaussian_depth` :102，beam 循环 :1083，beam 内渲染 :1138，增益 :1169 |
| `/bsuscratch/jiahuizhang/projects/occupancy/MAGICIAN_clean_9521d69` | 同一 fork 的 9521d69，上面列出的行号与它相同 |
| 上游 03df76e 与 e697009 的差别 | `magician_planning.py` 只差 `occupied_pose` 参数的传递（diff 共 6 处）。beam 循环、`magician_utils.py`、`gaussian_utils.py` 完全相同 `[Code]` |

---

## 1. 论文原文（逐字）

**(P1) 计时声明。** 正文第 8 页（会议页码 21613），§4.3 Ablation Study，段落 "Imagined Gaussians for coverage gain computation." `[Paper]`

> "Furthermore, we conducted a direct comparison of surface coverage gain computation efficiency with MACARONS. When evaluating a single candidate viewpoint under identical settings, our method achieves a 25× speedup, requiring only 0.002s compared to 0.05s for MACARONS."

**(P2) §4.3 开头。** 第 7 页 `[Paper]`

> "We conduct ablation studies on three unseen and challenging scenes: Sestino Museum, St. Sofia Church, and Neuschwanstein Castle of the Macarons++ dataset."

P1 段本身没有说明计时用了哪些场景 `[not specified]`。

**(P3) MACARONS 的增益计算方式。** §3.4，第 4 页 `[Paper]`

> "Prior work [18, 19] approximates Eq. (1) with a volumetric Monte Carlo integral over the camera frustum … the product ô(x, c)γ̂(x|C_t) is approximated by a second neural network. However, computing this integral via Monte Carlo sampling requires repeatedly querying both networks on dense 3D points…"

**(P4) MAGICIAN 单候选增益的定义。** §3.4，第 5 页 `[Paper]`

> "For any candidate pose, we compute its coverage gain by first rendering a novelty map from the current Imagined Gaussian state via volumetric rendering (Eq. (4)), then summing the rendered novelty over all pixels. The coverage gain is computed only over valid regions where depth is available…"

**(P5) beam search 中的状态更新。** §3.5，第 5 页 `[Paper]`

> "We calculate the coverage gain with the corresponding Imagined Gaussians for each move and only keep the top N_b beams … When a Gaussian is observed from a candidate pose—as determined by rendering its depth and checking visibility—we update its novelty from 1 to 0 for that beam's state."

**(P6) 每步流程。** 图 2 图注，第 3 页 `[Paper]`

> "At time t, we first predict the occupancy field using the occupancy model and update the Imagined Gaussians. We can then efficiently estimate the coverage gain and apply beam search…"

**(P7) 配置。** 第 6 页 `[Paper]`
- Table 1，Macarons++ 列："Image Resolution 456 × 256"，"Total Steps 100"。
- Implementation details："RaDe-GS [46] … We set the beam width N_b = 10 and the planning horizon N_d = 10 steps, executing N_f = 1 step before replanning."

**(P8) 增益公式。** 补充材料 A.2.1，第 1 页 `[Paper]`
- 公式："G_rendered(c) = Σ_{p∈P_valid} w_depth(p) I_novelty(p)"，"w_depth(p) = min(1, (D(p)/D_th)²)"。
- D_th 的定义："set to half of the estimated scene scale"。

**(P9) 硬件。** 补充材料 B.1，第 3 页 `[Paper]`

> "The pretrained occupancy model was trained using four NVIDIA Tesla V100 SXM2 32 GB GPUs, while inference was performed on a single V100 GPU."

这句是对推理的总体说明，没有和 P1 的计时联系起来。

**(P10) 关于每步规划耗时。** 在正文与补充材料全文中检索 time、runtime、second、latency、per step、0.0x s 等词，除 P1 以外没有任何耗时数字。论文和补充材料都没有报告 MAGICIAN 每步（或整条 beam search）的规划耗时 `[Paper]`。

---

## 2. 必答问题

| # | 问题 | 回答 | 依据 |
|---|---|---|---|
| 1 | 0.002 s 是否只包括"在已建好的 imagined Gaussians 上，单个候选的 novelty 渲染加归约"？ | **[not specified]** | P1 只写了 "evaluating a single candidate viewpoint under identical settings"。P4 把单候选增益定义为"渲染 novelty 图再对像素求和"，但 P1 没有说计时范围与 P4 一致 |
| 2a | 是否包括占用网络前向？ | **[not specified]** | P6 说占用预测是每步一次、在增益估计之前，但 P1 没有说明是否计入 |
| 2b | 是否包括 Gaussian 的构建、更新或上传到 GPU？ | **[not specified]** | — |
| 2c | 是否包括 beam search？ | **不包括整个 beam search** `[Paper]`：P1 明确是 "a single candidate viewpoint"。P5 中 beam 内每个候选的 novelty 状态更新（可见性检查）是否计入，**[not specified]** | P1，P5 |
| 3a | 计时所用的相机分辨率 | **[not specified]** | Table 1 给 Macarons++ 的分辨率为 456 × 256 `[Paper]`；官方代码渲染候选时用 H × W = 256 × 456 `[Code]`（`configs/macarons/macarons_default_training_config.json:49-50` → `Camera.image_height/width`，`macarons_utils.py:2071-2072`） |
| 3b | 计时使用的候选数、重复次数、是否取平均 | **[not specified]** | — |
| 3c | GPU 型号 | 计时句本身 **[not specified]**。补充材料说推理在单张 V100 上进行（P9）`[Paper]`，但没有说明 P1 的计时是否在那张卡上 | P9 |
| 3d | CUDA 计时方法（cuda.Event、synchronize、time.time） | **[not specified]** `[Paper]`。官方仓库里 MAGICIAN 规划路径没有任何计时代码 `[Code]`：在 `magician_planning.py`、`magician_utils.py`、`gaussian_utils.py` 中检索 `time`、`perf_counter`、`cuda.Event`、`synchronize`、`elapsed_time`、`benchmark`、`0.002`，只命中一行注释（:276 "real-time"）。全仓库里的计时代码只出现在 MACARONS 训练循环（`train_macarons.py:200-201, 318-319, 536-538, 1108-1112, 1309-1311`，用 `time.time()`，统计决策加 memory building）、预训练脚本，以及 `scene.py:574` 一行被注释掉的语句。另外两个本地 fork 中也没有相关计时代码 | 代码检索 |
| 4 | 0.002 s 是 GPU kernel 时间还是 CPU 墙钟延迟？ | **[not specified]** | — |
| 5 | 25× 是相对 MACARONS 单候选评分吗？是否与 RAYSCOUT 或整步规划无关？ | **是，相对 MACARONS 的单候选评分** `[Paper]`（P1："compared to 0.05s for MACARONS"）。0.05 / 0.002 = 25 `[Derived]`。论文里没有 RAYSCOUT，也没有报告任何整步规划耗时（P10），所以 25× 不是相对 RAYSCOUT 的，也不是相对整步规划的 `[Paper]`。论文只给出一位有效数字，是否四舍五入、是否取平均 **[not specified]**。如果两数都是按显示位数四舍五入的，比值区间为 0.045/0.0025 ≈ 18× 到 0.055/0.0015 ≈ 37× `[Derived，有条件]` | P1，P10 |
| 6 | MACARONS 的 0.05 s 包括什么？ | **[not specified]** | P3 只定性描述了 MACARONS 需要"在稠密 3D 点上反复查询两个网络"，没有说 0.05 s 是否包含占用场前向 |
| 6b | MACARONS 在代码中的对应函数（不代表论文就是这样计时的） | 单候选评分是 `predict_coverage_gain_for_single_camera`（`macarons_utils.py:1746`）。它读入预先算好的 `X_world / view_harmonics / occ_probs`，在其上做视场筛选、采样 `seq_len = 2048` 个代理点，然后做 SconeVis 前向 `macarons(mode='visibility', …)`（:1831）。预先算好的输入来自每步调用一次的 `compute_scene_occupancy_probability_field`（`scene.py:524`，候选循环在 `scene.py:539-559`）`[Code]`。论文的 0.05 s 计的是哪一段，**[not specified]** | 代码 |
| 7a | 官方代码中"一个候选的覆盖增益计算"对应哪些函数？ | `compute_magician_trajectory` 中 beam 循环的单候选体，`magician_planning.py:641-704` `[Code]`，依次为：（i）`convert_camera_from_pytorch3d_to_gs`，:645-651，定义在 `gaussian_utils.py:491`，内部有 `.cpu().numpy()` 和 `.item()`；（ii）`update_gaussian_colors_from_novelty`，:654-655，定义在 :156-167；（iii）`render_gaussian_depth`，:657-669，定义在 :78-153，**每次调用都会新建 `SimpleGaussianModel`**（:101-108，对 N 个 Gaussian 做 logit 和 log），再调用 RaDe-GS 的 `GaussianRasterizer`（:115-151，`require_depth=True`）；（iv）**增益归约**，:676-691，`grayscale * min(1,(d/(scene_scale/2))²) * (d>0)` 之后 `.sum().item()`，即 P8 的公式；（v）beam 状态更新，不属于增益本身：`check_point_visibility_from_depth`（:671-674，定义在 `macarons_utils.py:3213`，投影全部 N 个 Gaussian）和 `new_novelty` 的 clone 与赋值（:693-694）。与 P4 字面一致的最小集合是（iii）加（iv） | 代码 |
| 7b | 每步而非每候选的部分 | 占用场 `compute_scene_occupancy_probability_field`（:518-522，定义在 `macarons_utils.py:1561`）；构建 Gaussian：occ > 0.5，scale 0.7154/2，旋转为单位四元数（:523-534）；历史 novelty：对每个历史相机渲染一次并做可见性检查（:543-584）`[Code]` | 代码 |
| 7c | 我们的 adapter 在 beam search 中怎样调用这些函数？ | 调用链：`t24_mag_out_planner.py:61` 构建 `CORE.MagicianCore` → `Planner.step`（继承自 `magician_planner_grid.py:76-109`，在 :98 调用 `self.core.plan`）→ `magician_core.py:113-174 plan()`。beam 循环在 :142-168：候选来自 `neighbours`（:145，`GridNeighbours.__call__`，`magician_planner_grid.py:43-45`）；第 0 层以后做占用点线段碰撞检测（:148）；`get_camera_RT` 和 `FoVPerspectiveCameras`（:150-151）；`self._render`（:153 → :106-111 → `_gs` :101-104 → `MP.convert_camera_from_pytorch3d_to_gs`，然后 `MP.render_gaussian_depth`）；`check_point_visibility_from_depth`（:154）；增益（:155-157）；novelty 更新（:158-159）；`expanded += 1`（:160）；排序剪枝（:167-168）`[Code]`。与官方的差别：官方第 0 层用 trimesh GT 网格做线段检测（`magician_planning.py:626-628`）；adapter 第 0 层直接使用环境给出的合法列表，第 0 层以后同样用 `line_segment_intersects_point_cloud_region`（`magician_core.py:146-148`）`[Code]` | 代码 |
| 7d | beam 10 × 10 每步渲染多少个候选？ | **按代码算的上限：** `get_neighboring_poses` 有 10 个平移或旋转偏移，unique 后每个 beam 至多 10 个邻居（`macarons_utils.py:3864-3896`，`grid_env.py:43-57`）。第 0 层渲染 n_legal 个（不超过 10），之后 9 层每层至多 10 beam × 10 = 100 个，共**不超过 910 次候选渲染**。另外每步还有 `len(X_cam_history)` = t + 1 次历史渲染（`magician_core.py:133-138`）`[Code]`。**实测（室外主测，n = 630）：** 候选渲染 `expanded` 均值 700.8，中位数 769，P95 858，最大 889；历史渲染均值 55.5（11..100）；合计均值 756，中位数 819 次。585 / 630 步跑满 10 层 `[EXP8]`。**室内（n = 1120）：** 候选渲染均值 581.0，中位数 669；历史渲染均值 80.5；合计均值 662 `[EXP8]`。Table E1 的"701 次渲染"只计入候选渲染，不含历史渲染 `[EXP8]` | 代码与原始日志 |

---

## 3. 本地 MAGICIAN beam 单步分解 `[EXP8]`

**数据来源：** `work_dirs/cvpr_results/efficiency/runs/MAG-B/*/steps.jsonl`（室外），`work_dirs/cvpr_results/efficiency/runs_in/MAG-B/*/steps.jsonl`（室内）。

**字段：**
- 室外子进程不输出 `timing`，其中 `"timing": null`，各阶段时间在 `diag.{occ_s, novelty_s, beam_s, expanded, n_history, n_gaussians, layers}`，另有 `decision_s` 与 `roundtrip_s`。
- 室内子进程输出 `timing.{decision_s, observe_s, occ_s, novelty_s, beam_s}`。
- `experiments/cvpr_results/fig/experiments/efficiency/raw*/MAG-B__*.jsonl` 是同一批数据压平后的副本。

**各阶段的计时范围（`magician_core.py`）`[Code]`：**
- `occ_s`（:116 → :126）：SCONE 占用场前向，加上 occ > 0.5 筛选，加上构建 scale 和 rotation。
- `novelty_s`（:126 → :139）：首次求 K，以及 `n_history` 次历史渲染加可见性检查。
- `beam_s`（:139 → :173）：整个 beam 循环。
- 决策延迟 = 三者之和；计算周期 = 决策延迟加 `observe`（地图更新）。

**计时方式：** `time.time()`，adapter 中没有 `torch.cuda.synchronize` 或 `cuda.Event` `[Code]`。阶段末尾的 `.item()`（:157）和布尔掩码索引（:121、:138）会强制主机与设备同步 `[Code]`。对照：室外主测的计算周期均值 6.056 s，往返墙钟均值 6.086 s，相差 0.5% `[EXP8]`。

**硬件：** 全部为 NVIDIA L40S 独占。室外在 gpu116 GPU 0 与 gpu117 GPU 2，室内在 gpu113 `[EXP8]`（`summary.json`）。

**统计窗口：** 室外 t = 10..99，室内 t = 10..149。

### 3.1 各阶段耗时（秒；均值 / 中位数 / P95）

| 阶段 | 室外主测（RAYSCOUT 的 7 条轨迹，n = 630） | 室外 MAGICIAN 自身 2 条轨迹（n = 180） | 室内 MP3D 8 条（n = 1120） |
|---|---|---|---|
| `occ_s`：占用场与 Gaussian 构建 | 1.911 / 2.009 / 3.500 | 1.471 / 1.417 / 2.274 | 1.989 / 1.936 / 3.016 |
| `novelty_s`：历史重渲染 | 0.269 / 0.265 / 0.460 | 0.294 / 0.302 / 0.470 | 0.276 / 0.275 / 0.491 |
| `beam_s`：beam search | 3.609 / 3.947 / 4.390 | 4.373 / 4.333 / 5.060 | 2.210 / 2.546 / 3.096 |
| **决策延迟（三者之和）** | **5.788 / 5.962 / 7.099** | 6.138 / 6.141 / 7.185 | **4.475 / 4.559 / 5.745** |
| observe：地图更新，不计入决策 | 0.268 / 0.160 / 0.511 | 0.264 / 0.177 / 0.333 | 0.266 / 0.111 / 1.163 |
| 计算周期 | 6.056 / 6.180 / 7.683 | 6.402 / 6.391 / 7.552 | 4.741 / 4.738 / 6.032 |
| 往返墙钟 | 6.086 / 6.203 / 7.721 | 6.453 / 6.456 / 7.586 | 4.776 / 4.774 / 6.069 |
| 各阶段占决策的比例（按均值） | occ 33.0%，nov 4.6%，beam 62.3% | 24.0%，4.8%，71.2% | 44.4%，6.2%，49.4% |

- 5.96 s（室外）和 4.56 s（室内）都是"决策延迟"的中位数，与 EXP8 报告一致。
- 各阶段中位数之和不等于总延迟的中位数。按均值分解为：室外 1.91 + 0.27 + 3.61 = 5.79 s；室内 1.99 + 0.28 + 2.21 = 4.47 s `[EXP8]`。

### 3.2 渲染次数与折算到每次渲染的耗时

| 量 | 室外主测 | 室外自身 | 室内 |
|---|---|---|---|
| 每步候选渲染 `expanded`（均值 / 中位数） | 700.8 / 769 | 750.7 / 761.5 | 581.0 / 669 |
| 每步历史渲染 `n_history`（均值） | 55.5 | 55.5 | 80.5 |
| `n_gaussians`（中位数，范围） | 246k（54k–611k） | 135k（4.8k–257k） | 271k（48k–518k） |
| beam 内每候选平均耗时 `beam_s / expanded`（逐步中位数；合并值） | **5.13 ms；5.15 ms** | 5.94 ms；5.83 ms | **3.82 ms；3.80 ms** |
| 每次历史渲染耗时 `novelty_s / n_history`（合并值） | 4.84 ms | 5.30 ms | 3.43 ms |

**每候选耗时随 `n_gaussians` 变化（逐步中位数，按 `n_gaussians` 四分位分组）：**
- 室外主测：5.08 / 5.11 / 5.13 / 5.30 ms，相关系数 r = 0.59。
- 室内：3.76 / 3.79 / 3.84 / 3.87 ms，r = 0.34。

`n_gaussians` 增大约 10 倍，每候选耗时只增加约 4% `[EXP8]`。原因可能是每候选有较大的固定开销，但这一点没有经过分解测量。室外"自身轨迹"与"主测"、室外与室内之间每候选耗时的差异也都没有分析原因。

**注意：** `beam_s / expanded` 是循环内的平均值 `[Code]` + `[EXP8]`，不是论文意义上的单候选计时。它包含了 P4 定义之外的开销：
- 相机转换中的 CPU 同步；
- 每次新建 `SimpleGaussianModel`；
- 对全部 Gaussian 做可见性投影；
- novelty 的 clone；
- 被碰撞检测拒掉的候选所花的检测时间（这些候选不计入 `expanded`）；
- 每层的排序。

它与 0.002 s 不可直接比较：GPU 不同（L40S 对补充材料中的 V100；但 P1 用的是哪张卡本身 [not specified]），计时范围也不同。仅作数值参考：5.15 ms / 2 ms ≈ 2.6 `[Derived]`。另作量级参考：假设单候选耗时就是论文的 0.002 s，每步约 756 次渲染约需 1.5 s `[Derived，假设性，未验证]`。

---

## 4. 结论

1. **0.002 s 和 0.05 s 是"单个候选视角"的覆盖增益计时，25× 相对的是 MACARONS 的单候选评分** `[Paper]`。论文和补充材料没有给出以下任何一项：计时范围（是否含占用网络、Gaussian 构建或更新、beam 状态更新）、分辨率、候选数或重复次数、GPU、计时方法、kernel 时间还是墙钟。全部 **[not specified]**。官方代码中也没有对应的计时实现 `[Code]`。
2. 论文没有报告 MAGICIAN 的整步规划耗时（P10）`[Paper]`。因此，25× **不能**用来推断 MAGICIAN 每步的规划延迟，也与 RAYSCOUT 无关。
3. 在我们的协议下（L40S，beam 10 × 10），MAGICIAN 每步决策延迟中位数为：室外 5.96 s，其中 beam 约占 62%，占用场约 33%，novelty 约 5%；室内 4.56 s，三者约为 49% / 44% / 6% `[EXP8]`。每步约 700 次候选渲染（室内约 580 次），另加 t + 1 次历史渲染。
4. **建议的写法 `[Proposal]`：** 引用对方数字时写成 "per-candidate gain evaluation (0.002 s, as reported by MAGICIAN)"，与我们的 "per-decision latency" 分列，不要把两者相除。

---

## 5. 可直接复现的单候选计时口径 `[Proposal]`（不运行；供你在 GPU 上自行微基准）

**准备状态：**
- 用室外子进程 `t24_mag_out_planner.py` 的 `--resume-t T` 机制，或在 Python 中直接实例化 `Planner` 并对 t < T 的 svc 记录调用 `pl.step(t, rec)`。
- 在第 T 步执行 `core.plan` 时，停在 `magician_core.py:139` 之后，也就是 novelty 已经算好、beam 还没开始的位置。
- 取下列已建好的输入，**全部放在计时器外**：

| 输入 | 产生位置 |
|---|---|
| `gaussian_means = Xg` | `magician_core.py:118-122`：`MP.compute_scene_occupancy_probability_field(...)` 之后 `occ > 0.5` 筛选 |
| `gaussian_opacities = opac` | `:123` |
| `gaussian_scales` | `:124`，常数 0.7154/2，见 `:29` |
| `gaussian_rotations` | `:125` |
| `novelty` | `:131-138`，历史渲染得到；beam 内是 `beam["novelty"]` |
| `gaussian_colors` | `MP.update_gaussian_colors_from_novelty(novelty)`，`:153` |
| 候选位姿 `(Xn, Vn)` | `self.nb(key, 0)`，即 `GridNeighbours.__call__` / `XV`，`magician_planner_grid.py:31-34, 43-45`；`key` 在 `:81` |
| `fov` | `MP.get_camera_RT(Xn, Vn)` 加 `MP.FoVPerspectiveCameras(R, T, zfar=cam.zfar)`，`magician_core.py:150-151` |
| `K` | `magician_core.py:127-130`，`fov.K = K` 在 `:102` |
| `gs_camera` | `MP.convert_camera_from_pytorch3d_to_gs(fov, height=256, width=456, device)[0]`，`:101-104`。H × W 来自 `Camera.image_height/width`（`macarons_utils.py:2071-2072`，配置 :49-50） |
| `depth_thr` | `scene_scale / 2`，`:141`；`scene_scale` 在 `:67-68` |
| 其余参数 | `kernel_size = 0.01`，白色背景，`:109-110` |

**计时层级（同一状态、同一候选，各层分开测）：**
- **T1：最窄，对应 P4 和补充材料公式 5 的字面含义。**
  - 被计时的部分：`d, img = MP.render_gaussian_depth(Xg, opac, scales, rots, colors, gs_camera, dev, bg, 0.01)`，取 `d = d[0]`，然后计算 `gain = (img.mean(0) * ((d/depth_thr)**2).clamp_max(1.0) * (d > 0).float()).sum()`。
  - `.item()` 两种情况都测：放在计时器内，与官方代码一致；放在计时器外。
  - 每次调用 `render_gaussian_depth` 都会新建 `SimpleGaussianModel`（`magician_planning.py:101-108`）。这是官方函数本身的行为，计入 T1。
- **T2：** T1 加上 `get_camera_RT`、`FoVPerspectiveCameras`、`convert_camera_from_pytorch3d_to_gs`、`update_gaussian_colors_from_novelty`。对应 adapter 的 `:150-153` 加 `:155-157`。
- **T3：** T2 加上 `cam.check_point_visibility_from_depth(Xg, fov, d, depth_tolerance=1.0)`（`:154`），以及 `nv = novelty.clone(); nv[vis] = 1.0`（`:158-159`）。这就是 beam 内实际执行的完整单候选体，对应官方 `magician_planning.py:641-704`。
- **每步参考项：**
  - R1：`MP.compute_scene_occupancy_probability_field`（`:117-119`）。
  - R2：历史 novelty（`:131-138`）。
- **MACARONS 对照：** 在同一状态下，先调用 `compute_scene_occupancy_probability_field(params, macarons.scone, cam, surface_scene, proxy_scene, dev)` 得到 `X_world, view_harmonics, occ_probs`（放在计时器外）。然后计时 `predict_coverage_gain_for_single_camera(params, macarons.scone, proxy_scene, surface_scene, X_world, view_harmonics, occ_probs, camera=cam, X_cam_world=Xn, fov_camera=fov)`。这与官方 `scene.py:550-555` 的写法一致。注意：该函数用到 `camera.fov_camera_0` 和 `params.seq_len = 2048`。

**计时方法：**
- 每层在 `torch.no_grad()` 下先预热 20 次以上。
- 用一对 `torch.cuda.Event(enable_timing=True)`，结束后 `synchronize`，得到 GPU 时间。
- 同时在 `torch.cuda.synchronize()` 前后用 `time.perf_counter()` 计时，得到墙钟延迟。两者都报告。
- 每个状态记录 `n_gaussians`、H × W 和 GPU 名称。
- 取多个 T（例如 10 / 50 / 99），覆盖 `n_gaussians` 在 54k–611k 的范围。
- 若要贴近论文的硬件，在 V100 上也测一次。补充材料说推理用的是 V100，但没有说明计时用的是哪张卡 [not specified]。

---

## 附：统计口径

- 室外：读取每个 `steps.jsonl` 行的 `diag`，取 t ∈ [10, 99]，`decision = occ_s + novelty_s + beam_s`，`observe = decision_s − decision`。
- 室内：取 `timing.decision_s` 与 `timing.observe_s`，t ∈ [10, 149]。
- 每候选耗时 = `beam_s / expanded`；每次历史渲染耗时 = `novelty_s / n_history`。
- 计算脚本（会话临时目录）：`/tmp/claude-723282/-bsuscratch-jiahuizhang-projects-occupancy-seen2scene/d0f59b60-1dec-45a8-bd11-10c8b566010e/scratchpad/scripts/mag_stats.py`，用 `/bsuscratch/jiahuizhang/envs/seen2scene/bin/python -I` 运行。
