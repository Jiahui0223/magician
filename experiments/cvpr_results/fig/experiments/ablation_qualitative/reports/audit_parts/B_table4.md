# 审计 B — Table 4（RayForge 条件分支消融）

> 2026-11-11，只读 CPU 审计：没有修改、删除或重命名任何已有文件，没有用 GPU，没有提交 Slurm 作业。只新写了本文件。参数量是在 CPU 上实例化模型数出来的，脚本在 scratchpad，不在仓库里。
> 任务书：`RAYSCOUT_CVPR_EXP9_ABLATION_QUALITATIVE_EXECUTION.md:75-92`（§4 Table 4）。
> 被审计的主模型：V3-T0@40K（`work_dirs/exp6_v3/task0_vae/checkpoints/final.pt`）。本次重算 sha256 = `7ed0ddd72bb91d1e8c6563f3192201c24a49fe862b49d2387ea8770915145ab6`，与登记值一致。

## 0. 结论速览

| 行 | 状态 | 理由 |
|---|---|---|
| Full RayForge（= `V3-T0-D1`） | **REUSED_VERIFIED 候选** | checkpoint sha 一致；`work_dirs/cvpr_results/table1/episodes/V3-T0-D1/` 有 70 / 70 个 json；`TABLE1_FULL.csv` all14 行：AUC@20 0.42046、Cov@20 0.6458、AUC@50 0.63337、AUC@100 0.7635、Final 0.91069（`TABLE1_FULL.csv:100`），与任务书的参考值一致 |
| Explicit-only（去掉 64 维 latent 射线特征） | **需要新训练**（另需 70 条闭环） | 仓库和 work_dirs 里没有任何这样的 checkpoint、配置或 episode（§2） |
| Latent-only（去掉 11 维显式几何条件） | **需要新训练**（另需 70 条闭环） | 同上 |
| 用 XA / XB 已有变体顶替 | **不可用** | XA 只在 T1 上换注意力块，条件图仍是 11 + 64 + 1；XB 是推理时干预和数据减半，都没有动条件分支（§2.2） |
| 在 T0 上推理时把通道置零 | 只能算诊断 | 任务书 §4 禁止拿它当 Table 4 结论；本审计没有运行 |
| 资源 | 目前**被资源阻塞**（P2） | `squeue` 显示用户的两台 4 × L40 节点（gpu115 `exp9_gpu115`、gpu114 `vscode-dev`）都在运行；任务书 §9 规定 Table 4 重训不能与主作业抢 GPU |

## 1. V3-T0 如何给 rectified-flow 生成器加条件

### 1.1 数据流（T0：`xattn.enabled = false`，`experiments/exp6_v3/configs/model_v3.json:52`）

1. **场景侧（GeoAnchor）**：`V3Model.encode`（`seen2scene/v3/model.py:60-65`）把 4× partial TSDF `[sdf, band, free] + valid` 输入 `VAEEncoder`，得到 `mu [1,16,X/2,Y/2,Z/2]`、`valid8`。生成器条件只用 `mu`，不用采样出的 z（`seen2scene/v3/vae.py:6-7`："z_cond = mu feeds the ray encoder / flow"）。
2. **Latent 射线特征**：`LatentRayEncoder.forward`（`model.py:27-39`）在每条射线上取 32 个点，位置 t_j = (j + 0.5)/32 · t_cap（`seen2scene/futureview/model.py:83-86`）。每个点对 `mu` 做三线性 `grid_sample`（16 通道），再加 1 个通道 `valid8 · inside`（`model.py:32-35`），得到 `[R, 17, 32]`。之后经过 Conv1d 17→64、Conv1d stride 2、Conv1d stride 2、fc 512→64（`futureview/model.py:75-81`，层次结构不变）输出 `rf [R, 64]`。层宽来自 `model_v3.json:26-28`（`n_points 32`、`out_ch 64`）。
3. **显式几何条件 `ch [V, 11, R]`**：在训练中由 `data.py:164-165` 计算，在规划器里由 `predictor.py:46` 计算，两处都调用 `geometry.channels_from_stats`（`seen2scene/futureview/geometry.py:180-186`）。射线统计量来自在细体素 P1 上的确定性投影（`geometry.py:169-177`）。
4. **拼接**：`V3Model.view_cond`（`model.py:74-93`）：
   - `model.py:83`：`c = cat([ch, rf^T])` → `[V, 75, 64, 114]`
   - `model.py:84`：补零到 128 列
   - `model.py:85-87`：拼上 1 个 `valid` 列通道（前 114 列为 1，填充列为 0）→ `cond [V, 76, 64, 128]`
   - `model.py:88-89`：T0 到这里直接返回
5. **U-Net 输入**：`velocity`（`model.py:95-96`）计算 `cat([x_τ, cond])` → 78 通道。`FlowUNet(x_ch + cond_ch, …)`（`model.py:49-50, 55`）中 `cond_ch = proj_ch + ray_ch + 1 = 11 + 64 + 1`。第一层是 `unet.inp = Conv2d(78, 64, 3)`（`futureview/model.py:221`）。

### 1.2 通道表（U-Net 输入，78 通道）

| 通道 | 内容 | 来源（file:line） | 数量 |
|---|---|---|---|
| 0–1 | `x_τ`（b, y 的流状态），非 UNKNOWN 射线上恒为 0 | `losses.py:20-22`，`model.py:106, 114` | 2 |
| 2–4 | 射线类别 one-hot：UNKNOWN / KNOWN / EMPTY | `geometry.py:21, 183`；分类规则在 `ray_class` | 3 |
| 5–8 | `t_known`、`d_lo`、`d_hi`、`L_u`，都除以 t_cap，存为 fp16 | `geometry.py:169-177` | 4 |
| 9 | `n_seg`（UNKNOWN 段数，截断到 3 再除以 3） | `geometry.py:184` | 1 |
| 10 | `d_z`（射线方向的 z 分量） | `geometry.py:184` | 1 |
| 11 | `cam_z / PATCH_H`（相机高度） | `geometry.py:185` | 1 |
| 12 | `log(t_cap)` | `geometry.py:185` | 1 |
| 13–76 | latent 射线特征 `rf` | `model.py:27-39, 83` | 64 |
| 77 | `valid` 列（填充掩码） | `model.py:85-87` | 1 |

显式条件的 11 个通道（2–12）中，8 个由当前观测图决定（类别 3 + 统计量 4 + 段数 1）。另外 3 个（10–12）只描述相机和射线几何，与地图无关。如果 Latent-only 要去掉这 11 个通道，必须事先定好去哪些（见 §4.4）。

### 1.3 即使去掉某个分支，仍然留着的信息通路（必须在论文里说明）

- **UNKNOWN 掩码 `m_unk`**：训练时 `xt = (...) * m`（`losses.py:20-22`），采样时 `x = eps * m_unk`，每一步都再乘一次掩码（`model.py:106, 114`）。所以 U-Net 从 `x_τ` 的精确零值就能知道哪些射线是 UNKNOWN。在 Latent-only 里，one-hot 的 UNKNOWN 通道其实仍被间接提供，真正丢掉的是 KNOWN 与 EMPTY 的区分，以及 `t_known / d_lo / d_hi / L_u / n_seg / d_z / cam_z / t_cap`。
- **损失掩码 `lmask`**（`data.py:168`）和**解码**：`geometry.decode`（`geometry.py:194-217`）用的是投影统计 `pr`（`t_known`、`n_u`、UNKNOWN 样本），不读 `cond`。标签 y 是 UNKNOWN 弧长上的相对位置，所以 Latent-only 必须在不显式知道弧的位置和长度的情况下预测 y。
- XB B3 已经发现命中判断主要由 `L_u` 驱动（`experiment_XB_bottleneck_audit/FINAL_REPORT.md` 问题 3）。这只是先验线索，不能当 Table 4 的结果。

### 1.4 有没有现成的关闭某个分支的开关？**没有。**

- 在 `seen2scene/v3/*.py`、`seen2scene/futureview/*.py`、`experiments/exp6_v3/configs`、`task0_vae` 中搜索 `use_latent|use_explicit|cond_mode|ray_feat|explicit|geom_cond|no_latent|latent_only|explicit_only|zero_ch|drop_ch|ablate|mask_cond|cond_drop`。命中的只有 `seen2scene/v3/xa/queries.py:96` 的 `_ray_feat`（XA 的 query 编码）和 `futureview/model.py:171` 的注释，都与条件分支无关。
- 唯一的结构开关是 `xattn.enabled`（`model_v3.json:52`）。`trainer.model_cfg` 按 arm 设置它（`trainer.py:105-108`），`--arm` 只能取 `t0` / `t1`（`trainer.py:134`）。`proj_ch` 和 `ray.out_ch` 虽然可配，但 `view_cond` 的拼接是硬编码的（`model.py:83`），把它们设成 0 跑不通。

## 2. 有没有已训练好的消融 checkpoint 或闭环 episode

### 2.1 搜索范围和结果

- `experiments/`、`seen2scene/`、`docs/`（*.md / *.py / *.json / *.yaml / *.sh / *.csv）：搜 `explicit_only|latent_only|no_latent|no_explicit|cond_ablation|ray_condition|explicit-only|latent-only|geometry only|latent only|no_proj|proj_only|no_ray_feat|zero_rf|zero_ch`，以及 `projection only|no ray context|仅投影|去掉射线|条件消融` 等变体。命中的只有 EXP3b / EXP4 / EXP6-V4 / C 实验里含义不相关的字样，例如 "geometry only outside the domain"、"V4 checkpoint without ray_xattn"。
- `work_dirs/`：用 `find -maxdepth 6` 按文件名查 `*explicit*|*latent_only*|*no_latent*|*cond_abl*|*ray_cond*|*no_proj*|*proj_only*|*no_rf*|*geom_only*|*table4*|*rayforge*`，结果为 0。对 `cvpr_results`、`exp6_v3`、`checkpoints` 下小于 2 MB 的 md / yaml / json / txt 文件做 `grep -l`，结果也为 0。
- 所有模型配置的 `proj_ch` 都是 11，`ray.out_ch` 都是 64，没有例外：`exp5_future_view/task1/configs/model_v1.json`（V2）、`exp6_v3/configs/model_v3.json`、`exp6_v3.1/configs/model_v3_1.json`、`exp6_v4/configs/model_v4.json`、`exp6_v5/configs/model_v5.json`、`exp6_v5_2/configs/model_v52.json`、`exp6_v5_2_scratch70k/configs/model_v52m.json`、XA 的 6 个 `model_xa_*.json`。
- checkpoint 登记（`work_dirs/checkpoints/exp6_v3/`）只有 `T0_vae`、`T1_xattn` 两项。
- Table 1 episodes（`work_dirs/cvpr_results/table1/episodes/`）共 39 个 ID，其中没有条件消融。和 T0 有关的只有 `V3-T0-D1`（70）、`V3-T0-K4D1`、`V3-T0-K1D1(-N1..3)`、`V3-T0-K1D2(-N1..3)`（各 70）。它们都是 Table 3 的 K × 规划深度变体，用的是同一个 T0 权重（`MODEL_REGISTRY.yaml:630-704`）。
- EXP5 的消融（A1 预测–打分对齐、A2 随机未来视角、密度消融，以及 B0/B1/B2）都没有动条件分支。

### 2.2 XA / XB 到底消融了什么

- **XA（6 个变体）**：
  - 每个变体是 V3-T1 的配置加一个 `xa` 字段。用 Python 对 6 个 `model_xa_*.json` 和 `model_v3.json` 做逐键 diff，只有 `version`、`note`、`xa` 三个键不同。
  - 改动内容：T1 瓶颈处的交叉注意力换成 16 × 32 层的 `XABlock`（`experiment_XA_multiscale_ray_scene/reports/FINAL_REPORT.md:17`）。记忆有 S / M 两种，query 有 2D / Ray / Interval 三种。
  - 训练用不改动的训练器（`scripts/train_xa.py:1-31`，arm 为 t1），条件图仍是 11 + 64 + 1。
  - 结论：6 个变体都是"T1 + 另一种注意力"，没有一个等于 T0 的 Explicit-only 或 Latent-only。它们有 70 条室外闭环，但不能用于 Table 4。
- **XB**：
  - Task A：对已训练的 T1 / XA-SR / XA-MI 做推理时干预（`zero_wo`、`shuffle_tok`、`shuffle_pe`、`drop_band`、`drop_free`、`drop_f16`、`drop_f8`、`drop_local`）。干预对象都是注意力的 K/V，不是条件通道，也没有重训（`A_ATTENTION_AUDIT.md:1-67`）。
  - Task B：输入几何保真度和 oracle 余量。"保留 100 % 存在性"指 4× / 8× 网格中已观测表面的存在性，属于诊断，不是消融（`FINAL_REPORT.md` 问题 2）。
  - Task C：`xb_t1_red3`，T1 配方只把室外训练场景减到 3 个（`configs/train_t1_red3.json`，model 仍是 `model_v3.json`），是数据量消融。
  - 结论：没有一项可以充当 Table 4 的行。
- **任何 `rf = 0` 或 `ch = 0` 的推理期扰动**：没有找到记录，本审计也没有运行。

## 3. 公平重训所需的 T0 精确配方

| 项 | 值 | 证据 |
|---|---|---|
| 入口 | `experiments/exp6_v3/task0_vae/scripts/train.py`（插入 `--arm t0` 后调用 `seen2scene.v3.trainer.main`） | `train.py:1-11` |
| 启动 | `work_dirs/exp6_v3/train_arm.sh t0`：`torchrun --standalone --nproc_per_node 4 … --out work_dirs/exp6_v3/task0_vae/runs/main`，env `/bsuscratch/jiahuizhang/envs/seen2scene`（加 LD_PRELOAD libtbb，`OMP_NUM_THREADS=6`） | `train_arm.sh:1-11` |
| 配置 | `experiments/exp6_v3/configs/train_v3.json`（sha `a076e088…`）、`model_v3.json`（sha `d42e5d26…`）。本次重算与 `FROZEN_SHA256.json` 一致 | `FROZEN_SHA256.json` |
| 代码 | 提交 `7de02cc`；`git diff 7de02cc HEAD -- seen2scene/v3/` 为空，工作区干净。`seen2scene/futureview/model.py` 之后的改动只涉及 V2/V4（`point_features`/`head` 重构、`RayXAttn`），V3 的 `LatentRayEncoder.forward` 自己实现了前向，`UNet2D` 没变 | `git diff` |
| 初始化 | `torch.manual_seed(0)` 后构造 `V3Model`（`trainer.py:111-113`）。在 CPU 上重建得到的 `common_init_sha256 = 6a9d6071…`，与运行清单一致，说明初始化可以复现 | `run_none.json` |
| seed | 模型 seed 0（`train_v3.json:5`）；之后每个 rank 重设 `torch.manual_seed(0 + 1000·rank)`（`trainer.py:171`）；numpy 用 `default_rng([0, rank])`（`trainer.py:176`） | |
| 世界规模 | 必须是 4 个 rank：轨迹按 `sorted()[rank::world]` 分片（`trainer.py:124`），每个 rank 的 batch 由 world 推出（`trainer.py:203-206`）。换卡数会改变数据流 | |
| 数据 | 室内 MP3D E2 D100 视角分片 `work_dirs/exp5_future_view/task3_full_depth_p1/e2/w2_d100/mp3d/views`：train 228 条轨迹 / 66,803 个视角，VALSEL 9 / 10,473。室外 Macarons++ Train-6 `…/e2/out_views_d100`：train 138 / 25,225，S-c（heldout）42 / 31,027。VAE 输入是 4× 缓存 `work_dirs/exp6_v3/shared_cache/tsdf4`（磁盘 44 GB） | `data.py:22-58`；`run_none.json` `data_counts` / `views` |
| 划分 | 室内按 `task2/mp3d/manifests/traj_jobs.json` 的 `purpose`（train / valsel）；室外按 npz 的 `heldout` 标志区分 train 和 S-c | `data.py:43-58` |
| 数据完整性 | 清单记录的 143 个 rank-0 文件（shard 和 cache）都在，字节数一致。本次 CPU 核对 | |
| 步数 / 调度 | 40,000 步；线性 warmup 1,000 步，然后 cosine 降到 0 | `train_v3.json:6-7`；`trainer.py:61-65` |
| 优化器 | AdamW，lr 1e-4，betas (0.9, 0.99)，wd 0.01；全局梯度裁剪 1.0；手写 DDP 梯度 all-reduce | `train_v3.json:8-14`；`trainer.py:175, 266-283` |
| EMA / 精度 | EMA 0.999（`lerp`，buffers 直接复制）；bf16 autocast，TF32 | `train_v3.json:15-16`；`trainer.py:149-150, 285-289` |
| batch | 每步全局 64 个视角 = 4 rank × (8 MP3D + 8 Macarons++)，各来自 1 + 1 个状态；每个状态最多 8 个候选；staleness 概率 0.5，最大 9；t ≤ 20 的状态权重 ×2 | `train_v3.json:17-24`；`T0_TRAINING.md:12` |
| 损失 | `L_FM`（UNKNOWN 且有标签射线上的速度 MSE，除以 2·全局射线数）+ `λ_rec = 1.0` × 重建项（类别平衡 CE + BAND 上 SDF 的 L1）+ `β(step)` × KL（β 在 5k 步内从 0 线性升到 0.02） | `losses.py:18-71`；`trainer.py:250-257`；`train_v3.json:25-30` |
| 验证 | 每 5,000 步（含第 0 步）在固定子集上评估：in_val 2048、out_sc 2048、两个 train 子集各 1024 个视角。指标为 FM、fair ES、Brier 等；每次评估都保存 `ema_<step>.pt` | `trainer.py:214-226`；`train_v3.json:31-46` |
| 选模 | 不是固定取 40K。规则：在 step ≥ 5k 的评估点上，按 `ES_in/ES_in(5k) + ES_out/ES_out(5k)` 取最小值，平局取较晚的步。T0 选中的恰好是 EMA@40000（分数 1.3803，单调下降） | `train_v3.json:47-51`；`trainer.py:81-87`；`final.json` |
| 早停 | `train_v3.json` 里是开的（2/3 预算之后连续 2 次评估不改善就停），T0 没有触发。XA / XB 对新臂都关掉了早停以保证跑满 40K | `train_v3.json:58-62`；`train_t1_red3.json` 的 note |
| 硬件 / 耗时 | gpu117，4 × L40S（交互分配 3429774），torch 2.4.1。2026-10-30 06:24 → 22:18，墙钟 15.9 h ≈ **63.7 GPU-h**，1.34–1.37 s/步，峰值 33.2 GB/卡 | `T0_TRAINING.md:3, 33-38, 48-61` |
| 参数 | 总计 23,539,622：vae_enc 559,680；vae_dec 585,188（只用于训练）；rays 60,864；unet 22,333,890。推理 22,954,434 | 本次 CPU 实例化；`run_none.json` |
| 闭环（Table 1） | `MODEL_REGISTRY.yaml:617-629`：`sim_out_d.py --v3-ckpt <final.pt> --policy d1 --group V2M --scene $S --start $K --root $T1W/closed_loop/outdoor/<ID>/V2M`。推理设置：p1_mode b2、D100 输入、S10 打分、R10 刷新、Greedy-NV + d1、K = 4、Euler 10 步、规划区域为整个场景。节点脚本 `experiments/cvpr_results/fig/experiments/closed_loop/scripts/run_t0d1.sh`：每卡 3 个 worker，dunnottar 峰值约 40 GB，必须独占一张卡 | |
| 闭环耗时 | V3-T0-D1 共 70 条，18:53 → 20:44，gpu115 上 4 卡 × 3 worker，平均每条 16.8 min，记录为 19.6 GPU-h（按 worker 时累计；实际占用约 1.85 h × 4 卡 ≈ 7.4 卡时） | `experiments/exp6_v3/STATUS.md:227`；`table1/README.md:51` |
| 模型加载 | 规划器通过 `planner_v3.V3Core` 调用 `predictor.load_core`，后者执行 `V3Model(ck["model_cfg"])` 并加载 EMA（`predictor.py:74-84`；`planner_v3.py:34-37`）。如果把开关放在 `model_cfg` 里，它会随 checkpoint 自动传到规划器 | |

### 3.1 GPU 时间估算（2 次 40K 训练 + 2 × 70 条闭环）

| 项 | 依据 | 估计 |
|---|---|---|
| 训练 ×2 | T0 63.7 GPU-h；XA 6 个变体训练共 394 GPU-h，约 65.7 / 变体；XB red3 约 12 h 50 min × 4 卡 ≈ 51 GPU-h（与诊断任务共享卡） | 每个约 60–65 GPU-h（4 × L40S，约 16 h 墙钟），合计 **≈ 125–130 GPU-h**。Explicit-only 不跑射线编码器，可能略快，但没有实测 |
| G0 smoke（overfit 200 / short 300 / profile 100 步） | 惯例 | ≈ 1–2 GPU-h |
| 闭环 2 × 70 | 按 V3-T0-D1 实测 | 按 worker 时累计约 39 GPU-h，按实际占卡约 15 卡时（一台 4 卡节点约 2 × 1.9 h） |
| 合计 | | **≈ 145 卡时**（按 worker 时口径约 170）。两台节点并行时墙钟约 16 h 训练 + 4 h 闭环；只有一台节点时约 36 h |
| 对照 | XA：6 个变体共 454 GPU-h，约 76 / 变体（含 6 条室内） | 两个变体约 150，与上面的估算一致 |
| 可选：室内配对验证 | XA 的做法：每个变体 6 条室内 H0 闭环 | 另加几个 GPU-h |

## 4. 最小代码改动规格（只给规格，不写代码）

### 4.1 配置

- 在 `model_cfg` 中加一个可选键：`"cond": {"latent": true|false, "explicit": true|false}`。缺省时两项都为 true，即 T0 原行为。
- 两个新模型配置是 `model_v3.json` 的逐字节副本，只多这个键（以及 `version` / `note`）。
- 训练配置建议直接用 `train_v3.json`，保持 sha 不变。早停按 XA / XB 的先例对两个新臂关闭；或者三臂都保持原规则（T0 没有触发）。二者选一，开训前冻结并写明。选模规则不变。

### 4.2 `V3Model.__init__`（`seen2scene/v3/model.py:43-57`）

1. 先完全按 T0 构造（同一个 seed、同样的模块顺序），保证 RNG 消耗不变。
2. 然后修剪：
   - Explicit-only：`self.rays = None`（−60,864 参数）。
   - 两种变体都把 `self.unet.inp` 换成新建的 `Conv2d(n_in, 64, 3, padding=1)`。新建前重设 `torch.manual_seed(seed)`，这样 PyTorch 会按实际 fan-in 做默认初始化。
   - `cond_ch` 改为 `(11 if explicit) + (64 if latent) + 1`。
3. 这样除 `unet.inp.*`（以及 Explicit-only 的 `rays.*`）以外，所有参数的初值与 T0 **逐位相同**。CPU 实测：其余键全部 `torch.equal`。开训前可以把这一点做成 init 审计。
4. 另一种写法是在构造时直接传 `x_ch + cond_ch`。这会改变 U-Net 后续层的随机流，T0 与消融之间就不再是"公共模块初值逐位相同"的配对比较。不推荐。
5. 训练流的配对：训练器在建模之后会对每个 rank 重新设 seed（`trainer.py:171`），numpy 的数据流与模型无关（`trainer.py:176`），每步的 eps / tau 形状也与变体无关。所以三个臂看到的状态、视角和噪声序列相同（bf16 原子操作引起的非确定性除外）。

### 4.3 `V3Model.view_cond`（`model.py:74-93`）

- `latent = false`：不调用 `self.rays`，也不调用 checkpoint 包装（`model.py:79-82`），直接跳过。
- 拼接改为按开关选择 `[ch]`（explicit）和 `[rf^T]`（latent），再 reshape 成 `[V, C, 64, 114]`、补零、拼 `valid`（`model.py:83-87`）。`valid` 通道在所有臂中都保留。
- dtype：原来的 `ch.to(rf.dtype)` 在没有 rf 时要换成固定 dtype。U-Net 的 `inp` 卷积在 autocast 下本来就以 bf16 计算，数值上与 T0 的处理一致。
- `predictor.py`、`data.py`、`geometry.py`、规划器、模拟器、覆盖评估都**不用改**：
  - `ch` 照常计算和传入（Latent-only 不使用而已）。
  - `m_unk`（`predictor.py:50`；`data.py:166`）、`lmask`、解码（`geometry.py:194-217`）、R10 GeoAnchor 刷新、D1、K = 4、Euler 10 都保持不变。

### 4.4 变体定义与参数变化（CPU 实例化实测）

| 变体 | 去掉的通道 | U-Net 输入 | 总参数 | 推理参数 | 生成器路径（unet + rays） | 相对 T0 |
|---|---|---|---|---|---|---|
| Full RayForge（T0） | — | 78 = 2 + 11 + 64 + 1 | 23,539,622 | 22,954,434 | 22,394,754 | — |
| Explicit-only | `rf` 64 通道 + 整个 `LatentRayEncoder` | 14 = 2 + 11 + 1 | 23,441,894 | 22,856,706（其中 vae_enc 559,680 不再连到生成器） | 22,297,026 | −97,728（−0.42 %）；`unet.inp` −36,864，`rays` −60,864 |
| Latent-only | `ch` 11 通道 | 67 = 2 + 64 + 1 | 23,533,286 | 22,948,098 | 22,388,418 | −6,336（−0.03 %） |

`unet.inp` 每个输入通道对应 64 × 3 × 3 = 576 个参数。两种变体的差别都不到 0.5 %，不需要做参数量匹配的对照，在表注里披露即可。

开训前**需要用户决定**的两点：

1. **Latent-only 的范围。** 按任务书的字面意思，应去掉全部 11 个通道（67 通道输入，推荐作主定义）。但其中 `d_z`、`cam_z`、`log t_cap` 是纯相机/射线几何，不是"观测几何"。如果论文正文把 explicit geometry 定义为"由地图投影得到的统计"，就应只去掉 8 个通道、保留这 3 个（70 通道输入，−4,608 参数）。这个选择必须在训练前冻结。
2. **Explicit-only 是否保留 VAE。**
   - 保留（推荐）：`L_recon + KL` 不变，总损失定义与 T0 一致。但 VAE 不再有 FM 梯度，变成一个与生成器无关的副任务。它仍然通过全局梯度裁剪（`trainer.py:283`）与生成器耦合，这一点要披露。
   - 去掉：等于同时改了损失和模块，不推荐。

### 4.5 其他必须的小改动

- `trainer.py:279-281`：overfit smoke 的梯度检查会遍历 `("vae_enc","vae_dec","rays","unet")`。Explicit-only 里 `rays` 是 None，会报错。需要跳过 None 模块（或在 smoke 里放宽这一项）。
- `trainer.py:134` 的 `--arm` 只接受 t0 / t1。建议按 XA 的做法加一个实验内的包装脚本（参照 `train_xa.py:15-31`，hook `CFG_DIR` / `model_cfg` / `make_model`），以 arm t0 调用不改动的训练器；输出放在新的 `work_dirs/.../exp9_ablation_qualitative/table4/<id>/runs/main`。
- `experiments/exp6_v3/shared/select_final.py:12` 把任务目录写死了，需要一个参数化的副本，规则保持不变。
- 开关放在哪里：
  - **(a) 推荐**：放进 `V3Model`，缺省为关闭。好处是 `load_core` 会通过 `ck["model_cfg"]` 自动构建正确的结构，规划器链（`d_out_planner.py:16` → `planner_v3` → `load_core`）一行都不用改。代价是改动了冻结的核心文件，需要两道回归关：① T0 `final.pt` 用 strict 方式加载后，固定状态上的 `cond` / `velocity` 输出逐位相同；② 按 Table 3 的先例，`liberty_s0` 单条闭环逐位复现 V3-T0-D1（`work_dirs/cvpr_results/overnight_20261110/regression`）。
  - **(b)**：写一个实验内的子类，再加一个规划器 hook（参照 `planner_xa.py:1-20`）。`seen2scene/v3` 保持冻结，但需要多改一层规划器 glue。
- 新 ID 按"加入新模型"流程写进 `MODEL_REGISTRY.yaml`（复制 617-629 的条目，只换 `--v3-ckpt` / `--root` / sha），用 `run_t0d1.sh` 的同款 worker 脚本运行。

### 4.6 不能混淆的两件事

用 train-time 开关**从零训练**的模型才是正式消融。在已训练的 T0 上把 `ch` 或 `rf` 置零只是推理扰动或鲁棒性诊断（任务书 §4）。两者不能出现在同一张 Table 4 里。

## 5. 风险与解读注意事项

1. **分辨率有限。** XB 估计 7 个模型的 All-14 训练方差 sd 为 0.003–0.005，T0 / T1 这对模型的差 ≤ 0.005（`experiment_XB_bottleneck_audit/FINAL_REPORT.md` "Training variance" 行）。每臂只有 1 个 seed 时，< 0.01 的差都不能解读。应事先登记解读阈值，并按场景 bootstrap 给 95 % CI（14 个场景 × 5 个起点，先在场景内平均，再对场景等权）。不预设 Full 最好。
2. **Explicit-only 本质上是"无 GeoAnchor 条件的投影条件 flow"。** 它的 VAE 还会运行，但对生成器没有作用。论文措辞要写清楚。
3. **Latent-only 仍然通过 `x_τ` 的掩码知道 UNKNOWN 支持集**（§1.3）。这是"保持 valid / UNKNOWN 掩码不变"的必然结果，需要披露。
4. **选模可能不在 40K。** 规则相同，但新臂可能选到 < 40K 的点。要如实报告，可附 EMA@40K 作敏感性分析。
5. **资源。** 两台 4 × L40 节点都在跑 EXP9 和其他作业。任务书 §9 把 Table 4 列为 P2，须单独申请资源，并在 Table 3 / Fig 4 / Fig 6 之后进行。

## 6. 标记汇总

- `V3-T0-D1` 作为 Full RayForge 行：**REUSED_VERIFIED 候选**（sha、70 / 70、All-14 数值三项一致；正式登记前建议再跑一次 Table 1 的 `replay_check.sh` 抽查）。
- Explicit-only：**需要新训练**，外加 70 条闭环（NEWLY_RUN）。目前被 GPU 资源 / 用户批准阻塞，约 72 卡时。
- Latent-only：**需要新训练**，外加 70 条闭环（NEWLY_RUN）。同样被阻塞，约 72 卡时；先要定 11 通道还是 8 通道。
- XA 6 个变体、XB A / B / C、Table 1 其他 ID：不能作 Table 4 的行（INVALID for Table 4）。
- 推理时置零：只能作诊断，未运行。
