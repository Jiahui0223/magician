# EXP9 审计 C：Figure 4（多假设未来观测）与 Figure 6（Step-20 观测表面覆盖）资产审计

- 日期：2026-11-11；只读 CPU 审计（未用 GPU、未提交 Slurm、未改动/删除/重命名任何已有文件）。
- 主模型 RAYSCOUT = V3-T0@40K + D1，checkpoint `work_dirs/exp6_v3/task0_vae/checkpoints/final.pt`，sha256 `7ed0ddd72bb91d1e8c6563f3192201c24a49fe862b49d2387ea8770915145ab6`。
- 本次新写的文件（只有这三个）：
  - 本报告 `experiments/cvpr_results/fig/experiments/ablation_qualitative/reports/audit_parts/C_fig4_fig6.md`
  - `experiments/cvpr_results/fig/experiments/ablation_qualitative/manifests/fig6_cov20_candidates.csv`（150 行）
  - 生成脚本 `experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/audit_c_fig6_cov20.py`（seen2scene env，纯 CPU）
- 本审计**不挑选案例**。只给出数据和可复用性判断。

---

## 0. 结论速览

| 问题 | 结论 |
|---|---|
| 户外 Fig 4 的 K=4 假设深度是否确实来自 V3-T0 + D1，且用的是冻结噪声 key？ | **是**。180/180 个状态三项守卫全部通过：4× grid hash = planner log；每个样本的 `h_value_k` = planner log；下一条记录 = 执行的 pick。 |
| 户外 GT 未来深度 | 已存。`real_zbuf` = svc t+1 的 zbuf，抽查主图 2 个状态，**逐位相等**。 |
| 户外 "partial 3D observation + candidate pose" 面板 | **不存在**。可以在 CPU 上从 svc 记录重建（RECOMPUTE_FROM_RAW）。 |
| 室内（MP3D）每样本假设深度 | **任何地方都没有存**（V3-T0 + D1 没有）。需要 GPU 单状态前向（L40S；planner 峰值约 19.6 GB，fvdb 在 P100 上跑不了）。 |
| 室内 GT 未来深度 | 对执行的候选：svc t+1 的 zbuf 已存（CPU 可用）。对未执行的候选：需要轻量 GPU 渲染。 |
| Fig 6 户外逐点观测掩码（step 20） | 有 GT 点的 38/70 个 episode 可在 CPU 上精确重算：mono 覆盖与存储的 `coverage_mono[20]` **逐位相等**，MAG-B 与 RAYSCOUT 都是。其余 32 个缺 start-k 的 GT 点（8 个场景的 start 1–4），需要轻量 GPU 导出。 |
| Fig 6 室内逐点观测掩码（step 20） | 44 × 2 = **88/88** 个 episode 在 CPU 上重算的 C_obs[0..20] 与存储值逐位相等。 |
| 两种方法的 svc 记录是否齐全 | 户外：MAG-B 70（g3 40 + exp5 30）、V3-T0-D1 70，均为 t0..t99。室内：两种方法各 44 个，均为 t0..t150。**全齐**。 |

---

## 1. 本次实际运行的 CPU 检查（全部只读）

1. **fig4 中间文件**
   - 30 个 npz、6 个 metrics jsonl 的键、形状和守卫统计：180/180 通过。
   - 主图 2 个状态（alhambra s3 t30、pantheon s1 t50）逐位核对：
     - `real_zbuf` == svc t+1 的 `zbuf`
     - `R`/`T` == 当步 `legal_R/legal_T[pick]`
     - svc t+1 的 `pose_idx` == `legal_idx[pick]`
2. **fig4 假设多样性**（只是描述，不用于选例）
   - 已知射线（cls ≠ UNKNOWN）：180/180 个状态中 4 个样本**完全相同**，且等于 `t_known`。
   - 多样性只出现在 UNKNOWN 射线上，见 §2.5。
3. **户外 Fig 6 逐点重算**
   - 方法：用 svc t0..t20 的 `sample_points` + GT 点做 cKDTree 半径查询，半径 eps·(1−1e-12)，eps = 1.0。
   - 覆盖率 = 被覆盖点数 / n / vis，与 `coverage_mono[20]` 对比。
   - 14 个场景的 start 0 全部逐位相等（两种方法都是）。
   - exp5 GT 覆盖的 6 个场景，start 0..4 全部逐位相等（alhambra 另外核对了 t = 0..20 的整条曲线）。
   - 合计 38/38 个 episode × 2 种方法全部相等。
4. **室内 Fig 6 逐点重算**
   - 方法：`mp3d_sim.Coverage` 规则（cKDTree 半径 `eps_rt`，取 `covered & visible`）。
   - 88/88 个 episode 的 C_obs[0..20] 全部逐位相等。
5. **起点一致性**
   - 户外 70/70 对：`executed_keys[0]` 和 C[0] 两种方法相同。
   - 室内 44/44 对：`start_pose` 相同，且 EXP7 的 `V4_same_start` 检查为 True。
6. **Fig 2 replay 守卫**：18 个 `*_replay.npz` 中 `scores_replay` 与 `scores_logged` 的最大差值都是 0.0。

---

## 2. Figure 4（多假设未来观测）

### 2.1 现有户外 Fig 4：`experiments/cvpr_results/fig/fig4/`

**选例规则**写在 `fig4_plot.py` 的 docstring 里，在扫描候选池之前就已冻结。

- 候选池：6 个场景 × 5 个官方起点 × t ∈ {0, 10, 20, 30, 40, 50}，共 180 个状态。
  - Train：bannerman、redeemer
  - Dev：colosseum、pantheon
  - Test：alhambra、neuschwanstein
- 只取 R10 latent 刷新步，所以 latent 正好是 P_t 的。
- dunnottar 被排除：它的 planner 状态要占满一整张 GPU。

**合格条件（eligible）**：
- 三项守卫都为真；
- UNKNOWN 射线 ≥ 20 %；
- UNKNOWN 射线中 ≥ 15 % 有真实表面；
- 背面 < 5 %。
- 2026-11-10 05:40 的补充：当前视图以及已观测的 0, 10, …, t 各步视图的背面也都要 < 5 %。

**选择方式**：每个 split 各选一个 success（flip ≥ 合格状态中位数时，hit agreement 最大）和一个 hard（hit agreement 最小）。

**结果**：
- 合格 83/180。
- 主图：`success: alhambra s3 t30`、`hard: pantheon s1 t50`（`selection.json`）。

**现有图的布局与新规格不同**：
- 每个案例是 2 × 4 的块。
  - 第 1 行：Observed surface in P_t / Candidate rays / Real depth after the move / Samples with a hit。
  - 第 2 行：k = 1..4。
- 色标：viridis_r，0–70 benchmark 单位，白色 = 70 以内无表面。
- 新规格是每个案例一行：Partial 3D + pose | GT future depth | H1..H4。所以**数据可复用，但图要按新布局重画**（CPU）。

**`panels/` 里有 2 组过期面板**，来自修正前的 `selection_v0.json`，不能使用：
- `train_hard_bannerman_s1_t0.*`：bannerman:1 的起点在网格内部。
- `test_hard_alhambra_s2_t40.*`：alhambra:2 在起点处背面 6.8 %，被 manifest 标为 inside mesh。

其余 6 组面板与当前 `selection.json` 一致。

### 2.2 原始数组：`work_dirs/cvpr_results/overnight_20261110/intermediates/fig4/`

**文件清单**：
- `<scene>_s<k>.npz`：30 个，6 场景 × 5 起点。每个文件含 6 个步 × 18 个键，键名带 `t<t>_` 前缀。
- `<scene>.jsonl`：每个状态的指标与守卫。
- `backface_<scene>.jsonl`：由 `fig4_backface.py` 产生，magician env，GPU 光栅化。

**每个状态只存了执行的候选（planner pick）**：

| 键 | 形状 | 含义 |
|---|---|---|
| `b`, `y` | [4, 7296] | K=4 个样本的原始流输出（hit logit / offset）；7296 = 64×114 条打分射线 |
| `t_dec` | [4, 7296] | 每个样本解码后的首次命中距离（模型单位，inf = 无命中）；**z-depth = `t_dec · k_M · dz`**（runtime 单位） |
| `dz`, `k_M` | [7296], 标量 | 射线 z 分量、模型到 runtime 的缩放 |
| `cls`, `t_known` | [7296] | 该候选射线在 P_t 中的类别（0 = UNKNOWN）、已知表面距离 |
| `novel`, `value_k` | [4, 7296], [4] | planner `value_cov` 计入的新覆盖射线和每样本的值（= planner log 的 `h_value_k`） |
| `real_zbuf`, `real_mask` | [256, 456] | **GT 未来深度** = svc t+1 的真实观测（全分辨率） |
| `real_depth`, `real_valid` | [7296] | 同上，在 64×114 网格上采样：取 4×4 块中心 `[2::4, 2::4]`，有效条件 `< 70` |
| `cur_zbuf`, `cur_mask` | [256, 456] | 当前步 t 的真实深度 |
| `R`, `T`, `pick` | [3,3], [3], 标量 | **候选位姿** = `legal_R/legal_T[pick]`（PyTorch3D 约定，y-up runtime） |

**没有存 3D 局部几何**：没有 P_t 的 TSDF，也没有点云。不过 svc t0..t 都在，可以重建（见 §2.4）。

### 2.3 精确性守卫：来自 `fig4_scan.py`

- **checkpoint**：`PV3.V3Core(CKPT, dev, SHA)` 校验 sha256 = `7ed0dd…`，并 `assert core.model.xa is None`（确认是 V3-T0）。
- **输入**：Table 1 V3-T0-D1 episode 的 svc 0..t，经 `P1FusionFull`（D100）融合 → `pack_grid(aggregate_fusion)` → `pred.encode`。
- **噪声**：`PR.noise(dev, 4, sha_seed(LC.seed_key(s, k, 0, t, kk)))`，与闭环的冻结 key 相同。
- **打分**：`PC.score_state(..., keep_hits=True)`，再用 `HP.value_cov` 计算每个样本的值。
- **三项守卫，180/180 全部为 True**：
  - `grid_hash_equal_log`：4× grid sha256 = planner log 的 `refresh.coarse_sha256`。
  - `values_equal_log`：所有候选 × 4 个样本的 value 与 planner log 的 `all_scores.h_value_k` **逐位相等**，所以存下来的样本就是 planner 当时实际打分的样本。
  - `next_is_pick`：svc t+1 的 `pose_idx` = `legal_idx[pick]`。
- **D1 两步 lookahead 本身没有在 fig4_scan 里重算**：存的 `d1_score` 直接取自 log。但 D1 是这些样本的确定性函数，h_value_k 一致已经足够。如果要 D1 分数逐位守卫，用 `m3_planner_replay.py` 的做法。

**结论**：H1..H4 与 GT 未来深度这两类列是 **REUSED_VERIFIED candidate**。

### 2.4 新布局逐列的数据来源（户外）

| 列 | 现有资产 | 决定 |
|---|---|---|
| Partial 3D observation + candidate pose | 不存在。Fig 2 只渲染过 colosseum s1 t0 和 neuschwanstein 若干状态，与 Fig 4 候选池不重叠 | **RECOMPUTE_FROM_RAW (CPU)**，见下方两种方案 |
| GT future depth | `t<t>_real_zbuf` / `real_mask`（全分辨率）或 `real_depth`（64×114） | **REUSED_VERIFIED** |
| Hypothesis 1..4 | `t<t>_t_dec`，用 `k_M·dz` 转成 z-depth | **REUSED_VERIFIED**。色标沿用 `fig4_plot.py` 的 0–70 viridis_r（与 GT 同一色标） |

**Partial 3D 面板的两种方案**：
- **方案 a（纯 CPU）**：
  - 观测点 = svc t0..t 的 `sample_points`。这正是 planner 和评估器用的 10 % 真实点，runtime y-up。
  - 也可以用 `zbuf < 70` 反投影的全部像素。
  - 候选视锥可直接复用 `s2_stage1_map.frustum_world`（纯 numpy），位姿取 `R/T`；也可以加上当步其他合法候选 `legal_R/T`。
  - 用 matplotlib / numpy 做 z-buffer 点渲染。
- **方案 b（Fig 2 风格，需要轻量 GPU）**：
  - `t1_partial_tsdf.py` 生成真实的 4× TSDF：fvdb + `run_py.sh`，P100 上跑过。
  - `s3_stage1_panels.py` / `s9_abstract_tsdf.py` 渲染纹理场景 + 紫色 BAND 方块 + 候选 glyph：magician env，P100 可以。
  - `t1_partial_tsdf.py` 有 `--device` 参数，`partial_tsdf` 有 CPU 分支。但本次**未测** CPU 运行，CPU 上的 float32 聚合也可能与 GPU 的 half 不逐位相等，所以不作为精确数据使用。

### 2.5 风险与注意事项（户外 Fig 4）

1. **多样性很低（最重要）**。在 83 个合格状态的 UNKNOWN 射线上：
   - flip share（hit / no-hit 在 4 个样本间不一致）：中位数 0.046，p90 0.159，最大 0.295。
   - 按 `m5_scan_diversity` 规则（hit / no-hit 不同，或深度差 > 7 单位）算"肉眼可见不同"的比例：成对均值的中位数 0.055，最大 0.285。
   - 4 个样本都命中的射线上，深度极差的状态中位数为 0.00 单位（p90 7.45）。
   - 现有主图：alhambra s3 t30 的可见差异 8.3 %，pantheon s1 t50 只有 2.2 %。
   - 因此 **H1..H4 四列在多数状态下几乎相同**。图注应说明这一点：多样性只在 UNKNOWN 区域；已知射线上 4 个样本必然相同（已验证 180/180）。
   - 要更多样的案例，选例规则需要事先改写（例如加一个"可见差异"门槛）。这一点留给用户决定。
2. **分辨率不同**：假设深度是 64×114，GT 是 256×456。并排时要么把 GT 降到 `real_depth`（64×114），要么在图注里说明。
3. **候选池有限**：只有 6 个场景、R10 刷新步、执行的候选。超出这个范围（其他场景、非刷新步、未执行候选）都需要 GPU 单状态前向：
   - `fig4_scan.py --scene S`：L40S，每个场景 158–294 s（5 起点 × 6 步）。
   - 或 `m1_model_internals.py --cand c` / `m3_planner_replay.py`。
   - 未执行候选的 GT 深度：用 `s11_candidate_view.py`（magician env，P100 可以）渲染。
4. **起点在网格内的状态不能用**：neuschwanstein s2/s4、bannerman s1、alhambra s2，以及 pantheon s2 的 t ≥ 10（轨迹进入网格）。补充规则已经把它们从合格集合中排除。

### 2.6 Fig 2 中可复用的单状态前向 / 渲染代码：`experiments/cvpr_results/fig/fig2/scripts/`

| 脚本 | 环境 / 硬件 | 作用 | 对 EXP9 的用处 |
|---|---|---|---|
| `t1_partial_tsdf.py` | seen2scene，`run_py.sh`（fvdb），GPU（P100 跑过） | svc 0..t → P1FusionFull → 4× 聚合（VAE 输入），输出 `figs/fig2/tsdf/` | 户外 partial 3D（方案 b） |
| `m1_model_internals.py` | seen2scene，L40S | 单状态前向：R10 latent（t_r）+ 冻结噪声 key，**所有合法候选**的 K=4 `t_dec` / b / y、Euler 轨迹、mu；`--cand` 可选任意候选 | 未执行候选 / 非池状态的假设深度。没有 D1 分数守卫 |
| `m3_planner_replay.py` | seen2scene，L40S | 精确 D1 replay：所有候选 × K 的 `t_dec`、novel 点，以及 `scores_replay` vs `scores_logged` | **首选的户外单状态前向**（自带 D1 逐位守卫）。18 个已有 replay 的最大差值都是 0.0 |
| `m4_replay_depth_figures.py` | CPU | 从 replay npz 画 K 假设深度 + 真实下一帧深度（同色标 70） | 画图代码可复用 |
| `m5_scan_diversity.py` | CPU | 在 replay 中找 4 个假设可见差异大的候选 | 多样性指标（§2.5 用的就是它的规则） |
| `s2_stage1_map.py` | magician，GPU 光栅化 | 纹理渲染 + seen / ghost（对存储深度做 shadow-map 测试）+ 轨迹 / 候选视锥 | 视锥 / 轨迹叠加代码可复用。seen 的定义注意事项见 §3.1 |
| `s3_stage1_panels.py`、`s9_abstract_tsdf.py`、`s4/s5` | magician，GPU 光栅化（P100 可以） | TSDF 方块 + 候选位姿 glyph | partial 3D + candidate pose（方案 b） |
| `s11_candidate_view.py` | magician，P100 可以 | 任意候选位姿的 GT RGB + z-depth + 背面比例 | 未执行候选的 GT 深度 |
| `s8_backface_check.py` / `scripts/fig4/fig4_backface.py` | magician，GPU 光栅化 | 背面 / 天空比例 | 状态有效性检查 |

**Fig 2 已有的模型输出 `work_dirs/cvpr_results/figs/fig2/model/`**：
- 18 个 `*_replay.npz`：colosseum s1 t0 / s4 t4，neuschwanstein s0 / s1 / s2 / s3 / s4 的若干步。全部为 V3-T0 final.pt，D1 分数守卫通过，含所有候选的 K=4 深度。
- 另有 5 个 m1 internals npz。

这些都**不是**按 Fig 4 预声明规则选出来的（Fig 2 是人工 / 多样性扫描选的），而且 neuschwanstein s2/s4 在网格内（BLOCKED）。只有在用户修改选例规则、把它们纳入候选池时才可以用。

### 2.7 室内（MP3D）Fig 4

**是否有已存的每样本假设深度？没有。**
- EXP7 MP3D-150 `raw/OURS/V2M/<tag>/planner.jsonl` 每步只有：`scores`（D1 分数，每候选一个数）、`pick`、`pick_greedy_rule`、`nv_candidates`、`refresh{n_windows, box_m, region_box_m}`、timing、`peak_mem_gb`（例如 19.6 GB）。
- 没有 `h_value_k`，没有 grid hash，没有样本。
- 已排查的其他室内 npz 都不是 V3-T0 + D1：
  - `exp5_future_view/task0/fixed_state*`（V2 / frozen / C）
  - `exp6_v5*`（V5）
  - `exp6_v3/ablation_study/experiment_C/.../indoor/C1|C2/<tag>/cq/cq_t*.npz`：这是 GT-depth 闭环中**模拟器给出的 GT 首次命中 `tstar` [n_legal, 7296]**，属于另外的轨迹，不能当 RAYSCOUT 的状态用。

→ **NEEDS_GPU_SINGLE_STATE**。

**已有的输入（CPU 可读）**：
- svc：`work_dirs/cvpr_results/exp7/episodes/mp3d150/raw/OURS/V2M/<tag>/svc/svc_t<t>.npz`，t = 0..150。含 zbuf、mask、R、T、cam_center、pose_idx、sample_points、executed_pose_idx_history、legal_idx/R/T/center。
- 另有 `planner.jsonl`、`planner_info.json`（ckpt sha = `7ed0dd…`，d_policy d1，n_win 5）。
- MAG-B 室内 svc：10 个在 `work_dirs/exp5_future_view/task2/eval/indoor/closed_loop/MAG-B/<tag>/svc/`（REUSED），34 个在 `.../exp7/episodes/mp3d150/raw/MAG-B/MAG-B/<tag>/svc/`。

**单状态室内前向需要什么**（建议新写 `fig4_scan_indoor.py`，以 `fig4_scan.py` 为模板）：

1. **进程设置**：完全照 `experiments/cvpr_results/fig/experiments/mp3d_uav/scripts/d_in_planner.py` 的链路组装，**不经过模拟器**：
   - `t23_v2_in_planner` 的 import 和 `region_box_m` 补丁（n_win = 5）
   - `PF.patch()`（`T3_P1_MODE=b2`：D100 输入 + 稀疏 S10）
   - `PV3.install()`，加上 `V3_CKPT` = final.pt
   - `DP.install("d1")`，加上 `D_CONFIG = experiments/cvpr_results/fig/experiments/mp3d_uav/configs/d_config_mp3d.yaml`，需要 `--scene <level key>`，位姿表在 `work_dirs/cvpr_results/exp7/pose_tables/<level>.npz`（22 个齐全）
   - `install_once_capture()`
   - 然后 `TP.Planner("V2K4", card, tag, dev)`，其中 TP = `task0/scripts/t06_planner.py`，经 `v2nv_planner` 引入。
2. **回放**：对 t' = 0..t 依次调用 `pl.step(t', rec)`，rec 直接读 svc。
   - 每一步要求 `scores` == `planner.jsonl` 的 `scores`（逐位），并检查 `NV.nv_choice(...)` 的 pick == log 的 pick。
   - 刷新步要求 `refresh.box_m` == log。
   - 这能复现 planner 的全部状态：区域坐标系重建、P1 replay、`HP.STATE` 捕获。
3. **取样本**：在目标刷新步 t（t % 10 == 0 时，latent 正好是 P_t 的），对 planner 当时的 `geo / h / eps` 再调用一次 `PC.score_state(..., keep_hits=True)`。
   - 噪声 key：`exp5-V2|task0cl|<tag>|t<t_r>|k<k>`
   - 存执行候选的 K=4 `t`、`b`、`y`、`dz`、`cls`、`t_known`，再加上 svc t+1 的 zbuf。
4. **可用的守卫**：ckpt sha、每步 D1 `scores` 逐位相等、pick 相等、svc t+1 `pose_idx == legal_idx[pick]`、region box 相等。
   - D1 分数是 K 个样本的确定性函数，所以分数守卫的强度与户外 `h_value_k` 守卫相当。
   - **室内没有 4× grid hash 守卫**，因为室内 log 没记。
5. **GPU**：需要 L40S（log 里 planner 峰值约 19.6 GB，P100 只有 16 GB，而且 fvdb 在 P100 上跑不了，见 OVERNIGHT_AUDIT）。
   - 估算：每步决策约 9.6 s（`decision_s_mean`），回放到 t = 50 约 8 min / episode。
   - 如果对预声明的候选池扫描（例如 HO-12 的 24 个 episode × 6 个刷新步，一次回放可以取完全部 6 步），约 24 × 8 min ≈ 3.2 GPU-h。这是估算，不是实测。

**室内 GT 未来深度**：
- **执行的候选（推荐）**：svc t+1 的 `zbuf` / `mask`（256×456，runtime 单位，7 单位 = 1 m）。CPU 可读，属于 RECOMPUTE_FROM_RAW。64×114 采样与户外一致，用 `[2::4, 2::4]`。
- **未执行的候选**：需要在 GT 网格上按 `legal_R / legal_T` 渲染。现成工具：
  - `experiments/exp5_future_view/task0/scripts/mp3d_sim.py` 的 `Sensor.render`（PyTorch3D 冻结传感器，magician env）。
  - `experiments/exp6_v3/ablation_study/experiment_C_gtdepth_closed_loop/scripts/c_gt.py` 的 `IndoorGT.tstar`（64×114 打分射线的 GT 首次命中，模型单位）。
  - 都需要轻量 GPU 光栅化，P100 应该够用；CPU 版 PyTorch3D 理论上可行，但未测。
- 网格：`work_dirs/exp5_future_view/task0/preprocessing/mesh_cache/<scan>.npz`（v, f，z-up 米）。纹理 OBJ 在 `~/scratch/data/matterport3d/v1/scans/<scan>/matterport_mesh/*/*.obj`，11 个 scan 都在。

**室内 partial 3D + candidate pose**：
- svc t0..t 的 `sample_points` + 候选 `legal_R/T`（或 t+1 的 `R/T`），CPU 点渲染，RECOMPUTE_FROM_RAW。
- 室内要做顶视或剖切，需要去掉天花板。可以参考 `t11_viz.raster` 只取 2 m 以下点的做法。

---

## 3. Figure 6（Step-20 观测表面覆盖）

### 3.1 户外（Macarons++，Table 1 规范 episode）

**记录**：
- `work_dirs/cvpr_results/table1/episodes/{MAG-B,V3-T0-D1}/<scene>_s<k>.json`，各 70 个。
- 键：`coverage_official` C[0..100]、`coverage_mono` C[0..100]、`executed_keys`、`ckpt_sha256`、`episode_file`、`metrics_file`，全部存在。
- MAG-B 有 30 个来自 `work_dirs/exp5_future_view/task2/eval/outdoor/closed_loop/MAG-B`：alhambra、barts、bridge、colosseum、neuschwanstein、pantheon。另外 40 个来自 `work_dirs/cvpr_results/table1/g3/closed_loop/outdoor/MAG-B/MAG-B`。
- V3-T0-D1 全部来自 `.../g3/closed_loop/outdoor/V3-T0-D1/V2M`。
- 每个 episode 的 svc 都齐全：t0..t99 共 100 个文件（t100 不存；step 20 只需要 t0..t20）。

**官方覆盖是怎么算的**：`experiments/exp5_future_view/task2/scripts/t25_out_cov.py`，magician env，GPU。

1. 它重放 `exp3b m_t6_sim.EpisodeSim` 的冻结模拟器：
   - `torch.manual_seed(derived_seed(s, k, -1, "gt"))`，然后 `setup_test_scene` 在 CUDA 上从网格采样 GT 点；每个粗格最多 1000 点。
   - 每步 `observe(t)` 用种子 "sample" 取 10 % 点 `part_pc`，这正是 svc 里的 `sample_points`。
   - 用种子 "cap" 执行 `covered.fill_cells`（每格容量上限，可随机替换）。
2. **official** = `gt_scene.scene_coverage(covered, eps)`（同格内 cdist < eps）/ `visibility_ratio`。点可能被替换掉，所以官方值不单调。
3. **mono** = 所有 `part_pc` 都保留时，GT 点在 eps 内即视为覆盖 / vis，单调。
4. eps = 2 × 0.05 × scale = 1.0 runtime 单位。

**逐点掩码能否在 CPU 上得到**：
- **mono 逐点掩码可以在 CPU 上精确得到**：GT 点 + svc `sample_points` t0..t20，半径查询。已验证 38/38 个 episode 与存储的 `coverage_mono[20]` 逐位相等（两种方法都是）。代码可直接参考：
  - `experiments/cvpr_results/geometry_roi_audit/scripts/d_roi_coverage.py`（同样的 CPU 重算）
  - 本次的 `audit_c_fig6_cov20.py`
- **GT 点在哪里**（都是冻结模拟器初始化时导出的 float32，就是官方目标点）：
  - start 0、全部 14 个场景：`work_dirs/cvpr_results/geometry_roi_audit/a1/<scene>.npz:gt_points`
    - 同一文件还有 `mesh_sample`（30 万面积加权网格采样）、`box_lo/hi`、`mesh_sample_in_box`，可作为 GT 参考几何。
    - a1 的 alhambra 与 exp5 的 `alhambra_s0` 逐位相同。
  - start 0..4、6 个场景（alhambra、barts、bridge、colosseum、neuschwanstein、pantheon）：`work_dirs/exp5_future_view/ablation_study/gt_points/<scene>_s<k>.npz:G, eps, vis`。
  - **缺**：其余 8 个场景（bannerman、dunnottar、eiffel、fushimi、liberty、pisa、redeemer、sestino_museum）的 start 1–4，共 32 个 episode。GT 种子与 start 有关（a1 s0 与 exp5 s1 的点不同，已核对）。
    - 补齐方法：照 `experiments/exp5_future_view/ablation_study/A1_prediction_scoring/a1_gtpoints_out.py` 做一次 EpisodeSim 初始化导出。magician env，轻量 GPU，只做网格采样和第一帧光栅化，**不做模型前向**，P100 可以，约 1 min / episode。
    - 导出后用 CPU mono 重算与 `coverage_mono` 逐位比对，作为守卫。
    - 在 CPU 上没法重现：GT 采样用的是 CUDA RNG。
- **official 逐点掩码（有容量上限，点会丢失）**：没有现成结果。照 `experiments/exp4_multiworld_belief/ablation_study/abl_1/common/abl_cov_replay.py` 重放 EpisodeSim（magician env，GPU）即可逐点逐步得到，并逐位自检曲线。
  - CPU 重放 `fill_cells`（randperm 是 CPU 生成器）理论上可行，但没有验证。
  - 建议 Fig 6 使用 **mono 逐点掩码**（"真实观测到的 GT 表面点"），图注写 mono Cov@20；或者同时给出 official 值。CSV 两列都有。两者在 step 20 约差 0.01–0.02。
- **网格**：`/bsuscratch/jiahuizhang/projects/occupancy/MAGICIAN/data/Macarons++/<scene>/*.obj`（72–273 MB）+ `settings.json`（ROI 盒 = x_min/x_max × 10）。
  - 纹理渲染：用 `s1_scene_thumbs.render`（magician env，P100 可以）。
  - CPU 替代：用 a1 的 `mesh_sample` 做点渲染。
- **`s2_stage1_map.py` 的 seen 掩码不等于覆盖指标**。它是对渲染像素的 shadow-map 测试（容差 rel 2 % / abs 0.4），存在以下问题，**不能原样当作 Fig 6 的"观测表面"**（作为指标定义 BLOCKED）：
  - 用的是全部像素而不是 10 % 样本；
  - **没有过滤 `zbuf < 70`**（传感器量程），所以 70 单位以外"看见但没有融合"的表面也会被染色；
  - 测的是屏幕像素，而不是官方 GT 点。

  它的渲染、视锥和轨迹代码仍然可以作为背景层复用。要用 seen 掩码的话至少加上 `zb < 70`，并在图注里写明定义。
- **现成的逐点画图代码（CPU）**：
  - `experiments/exp4_multiworld_belief/ablation_study/abl_1/common/abl_viz.py`：`fig_cover` / `raster` / `draw_pts`，顶视 + 正视，按首次覆盖步着色，红色 = 未覆盖。
  - `experiments/exp5_future_view/task1/scripts/t14_viz.py`：同一套代码。
- **取景**：从 ROI 盒（a1 的 `box_lo/hi`）确定，与方法无关，所以两种方法天然一致。
- **起点**：70/70 对两种方法的 start key 和 C[0] 相同。
- **背面检查**（`experiments/cvpr_results/fig/experiments/protocol/manifest/start_pose_backface.csv`）：
  - start inside mesh：alhambra:2、bannerman:1、neuschwanstein:2、neuschwanstein:4。
  - pantheon:2 的 V3-T0-D1 轨迹在 t = 10/20/50 背面 > 33 %。
  - 该检查只对 **V3-T0-D1 的轨迹**做过（步 0/10/20/50）。**MAG-B 的 step-20 轨迹没有做背面检查**；需要的话用 `fig4_backface.py` 的方式补，属于轻量 GPU。
- **异常值**：MAG-B alhambra s1 的 C[0] = 0，到 step 20 时只有 0.011。起点看不到目标。

### 3.2 室内（MP3D，EXP7 MP3D-150）

**记录**：
- `work_dirs/cvpr_results/exp7/episodes/mp3d150/{MAG-B,OURS}/<level>_S<start>.json`，各 44 个（22 层 × 2 起点）。
- 键：`coverage` C[0..150]（C_obs）、`metrics.Cov@20` == `coverage[20]`（44/44 已核对）、`source`、`checks`（V1–V5 全为 True）、`replay_max_abs_diff` 0.0。
- OURS 的 svc：`raw/OURS/V2M/<tag>/svc/svc_t<t>.npz`，t0..t150 共 151 个。MAG-B 见 §2.7。两种方法都是 44/44 齐全。

**C_obs 评估器**：`experiments/exp5_future_view/task0/scripts/mp3d_sim.py` 的 `class Coverage`，在 t23 / t12 中不经修改直接使用。
- GT 点：30 万个，在场景盒内的纹理网格面上按面积加权采样，用 numpy RNG，种子 `derived_seed(level, -1, -1, "gt")`。
- visible：从所有站点位姿都能看到的点。
- eps_rt = 0.08 · k_I。
- 计算方式：C_obs = 半径 eps_rt 内有观测点的 visible GT 点数 / visible 点数。
- 缓存：`work_dirs/exp5_future_view/task0/preprocessing/coverage/<level>.npz:{pts, visible, eps_rt}`，22 层齐全。

**结论：CPU 可以精确重算**。88/88 个 episode 的 C[0..20] 逐位相等。逐点 step-20 掩码 = `covered & visible`，属于 **RECOMPUTE_FROM_RAW (CPU)**。

**现成代码**：
- `experiments/exp5_future_view/task0/magician_comparison/scripts/t12_viz.py`
  - `covrep`：每个 GT 点的首次覆盖步，带逐位自检。
  - `fig_cover`：2 m 以下 GT 点的顶视栅格 + 轨迹。
- `t11_viz.raster` / `raster_img`：CPU。
- 这些代码的路径是写死给 Task 2 / T0.12 的，需要一个小适配器指向 EXP7 的 svc 路径（`t27_viz.py` 对 Task 2 做过同样的重定向）。

**现成的逐点结果**：`work_dirs/exp5_future_view/task2/viz/covrep_grid/MAG-B/*.npz`
- 只有 5 个 MAG-B episode（2azQ1b91cZZ_L0_S60、oLBMNvg9in8_L1_S36、QUCTc6BB5sX_L1_S34、TbHJrupSAjP_L1_S112、Z6MFQCViBuw_L0_S6），格式为 `first` / `visible` / `curve`。
- 它们来自被 EXP7 复用的 Task 2 MAG-B 运行；V2M 那组是旧模型。
- 重算很便宜，建议统一重算，不单独复用。

**划分**：
- HO-12：留出房屋，24 个 episode，从未用于训练或选择。
- VALSEL-10：验证监控房屋，20 个 episode，checkpoint 固定在 40K，没有据此挑选，但这些房屋不算完全未见。
- 选例时应事先声明是否只从 HO 中选。

### 3.3 Cov@20 数据（CSV：`experiments/cvpr_results/fig/experiments/ablation_qualitative/manifests/fig6_cov20_candidates.csv`）

**行结构**：
- 户外：70 个 episode 行 + 14 个 scene_mean 行。
- 室内：44 个 episode 行 + 22 个 level_mean 行。

**列**：
- 基本信息：`domain, scene, start, row_type, split, metric`。
- 覆盖：`magb_cov20, rayscout_cov20, delta_rayscout_minus_magb`。户外是 official（Table 1 口径），室内是 C_obs。
- 户外 mono：`magb_cov20_mono, rayscout_cov20_mono, delta_mono`。
- 来源：两种方法的记录 json、svc 目录、`gt_points_source`。
- 校验：`per_point_cpu_recompute_equal_stored`（True / GT_MISSING）。
- 背面：`start_inside_mesh`、`rayscout_traj_backface_ge5pct_steps`。
- `notes`：MAG-B 是否从 EXP5 导入、背面审计标记。

**汇总**（描述用，不是选例）：
- 户外 70 个 episode 的 official Cov@20 均值：MAG-B 0.537，RAYSCOUT 0.646，RAYSCOUT 更高的有 50/70。
- 室内 44 个 episode 的 C_obs Cov@20 均值：MAG-B 0.264，RAYSCOUT 0.353，RAYSCOUT 更高的有 40/44。

户外各场景的起点均值（official，MAG-B / RAYSCOUT / 差值）：

| split | scene | MAG-B | RAYSCOUT | Δ | 备注 |
|---|---|---|---|---|---|
| train | bannerman | 0.653 | 0.552 | −0.101 | 含 inside-mesh 起点 s1 |
| train | dunnottar | 0.454 | 0.642 | +0.188 | |
| train | fushimi | 0.662 | 0.690 | +0.028 | |
| train | liberty | 0.632 | 0.676 | +0.044 | |
| train | pisa | 0.512 | 0.594 | +0.082 | |
| train | redeemer | 0.560 | 0.819 | +0.259 | |
| dev | barts | 0.636 | 0.875 | +0.239 | |
| dev | colosseum | 0.583 | 0.613 | +0.031 | |
| dev | eiffel | 0.589 | 0.739 | +0.150 | |
| dev | pantheon | 0.351 | 0.400 | +0.049 | s2 的 RAYSCOUT 轨迹背面 > 5 % |
| dev | sestino_museum | 0.503 | 0.718 | +0.214 | |
| test | alhambra | 0.429 | 0.506 | +0.077 | 含 inside-mesh 起点 s2；MAG-B s1 = 0.011 |
| test | bridge | 0.588 | 0.737 | +0.148 | |
| test | neuschwanstein | 0.362 | 0.480 | +0.118 | 含 inside-mesh 起点 s2、s4 |

每个起点的数值、mono 值以及室内 22 层的数值见 CSV。

---

## 4. 资产清单与复用决定

| # | 路径 | 类型 | 产生脚本 | checkpoint / 模型 | 场景 / 起点 / 步 | 完整性 | 决定与理由 |
|---|---|---|---|---|---|---|---|
| F4-1 | `experiments/cvpr_results/fig/fig4/hypothesis_depth{,_all}.{pdf,png}` | 图 | `scripts/fig4/fig4_plot.py` | V3-T0@40K + D1 | 主图 alhambra s3 t30、pantheon s1 t50；_all 含 6 个 | 旧布局完整 | 数据是 **REUSED_VERIFIED candidate**；新布局需在 CPU 上重画（RECOMPUTE_FROM_RAW） |
| F4-2 | `fig/fig4/panels/*`（6 组当前 + 2 组过期） | 图 | `fig4_plot.py` | 同上 | 见 §2.1 | — | 当前 6 组可作参考；`train_hard_bannerman_s1_t0`、`test_hard_alhambra_s2_t40` **BLOCKED**（起点在网格内，修正前 v0 的选择） |
| F4-3 | `fig/fig4/selection.json`、`selection_v0.json`、`visualization_manifest.csv` | 选例记录 | `fig4_plot.py` | — | 180 个状态 | 完整 | **REUSED_VERIFIED**（预声明规则 + 全部候选和排除原因） |
| F4-4 | `work_dirs/cvpr_results/overnight_20261110/intermediates/fig4/<scene>_s<k>.npz` ×30 | 原始数组（§2.2） | `scripts/fig4/fig4_scan.py`（L40S） | sha `7ed0dd…`，`xa is None` | 6 场景 × s0–4 × t{0..50/10}，只有执行的候选 | 180/180，守卫全部通过 | H1..H4 与 GT future depth 两类列：**REUSED_VERIFIED** |
| F4-5 | 同目录 `<scene>.jsonl`、`backface_<scene>.jsonl` | 指标 / 有效性 | `fig4_scan.py`、`fig4_backface.py`（magician GPU） | — | 同上 | 完整 | **REUSED_VERIFIED** |
| F4-6 | （不存在）partial 3D + candidate pose，户外 | 面板 | — | — | — | 缺 | **RECOMPUTE_FROM_RAW (CPU)**：svc t0..t 的 `sample_points` + `R/T` / `legal_R/T` + `frustum_world`。Fig-2 风格 TSDF 方块需要轻量 GPU（`t1_partial_tsdf` + `s3`） |
| F4-7 | `work_dirs/cvpr_results/figs/fig2/model/*_replay.npz` ×18、m1 npz ×5 | 所有候选的 K=4 深度 | `m3_planner_replay.py` / `m1_model_internals.py` | V3-T0 final.pt；D1 守卫最大差 0.0 | colosseum s1/s4，neuschwanstein s0–s4（多数为非刷新步） | 完整 | 不属于 Fig 4 预声明候选池。只有用户修改选例规则时才是 REUSED_VERIFIED candidate；neuschwanstein s2/s4 **BLOCKED**（起点在网格内） |
| F4-8 | `work_dirs/cvpr_results/figs/fig2/tsdf/*.npz` ×10 | 4× partial TSDF | `t1_partial_tsdf.py` | 无模型 | neuschwanstein / colosseum 若干步 | 与 Fig 4 状态不重叠 | 代码复用；数据本身不适用 |
| F4-9 | （不存在）室内每样本假设深度 | — | — | V3-T0 + D1 | EXP7 任意状态 | 无 | **NEEDS_GPU_SINGLE_STATE**（L40S，按 §2.7 组装，D1 scores 逐位守卫） |
| F4-10 | `.../exp7/episodes/mp3d150/raw/OURS/V2M/<tag>/svc/svc_t{t+1}.npz` | 执行候选的 GT 未来深度 | `sim_in_d.py`（t23 模拟器） | — | 44 个 episode × t0..150 | 完整 | **RECOMPUTE_FROM_RAW (CPU)** |
| F4-11 | （按需）室内 / 户外未执行候选的 GT 深度 | — | `mp3d_sim.Sensor.render` / `c_gt.IndoorGT.tstar` / `s11_candidate_view.py` | — | — | — | 只在需要未执行候选时用：轻量 GPU 光栅化（magician，P100 可以） |
| F4-12 | 同 F4-10 的 svc t0..t `sample_points`、`legal_R/T` | 室内 partial 3D + candidate pose | — | — | — | 完整 | **RECOMPUTE_FROM_RAW (CPU)** |
| F6-1 | `work_dirs/cvpr_results/table1/episodes/{MAG-B,V3-T0-D1}/<scene>_s<k>.json` ×140 | 覆盖曲线 | Table 1 导入 | MAG-B sha `34c5…`；RAYSCOUT `7ed0…` | 14 × 5 | 完整 | **REUSED_VERIFIED**（Cov@20 数值） |
| F6-2 | 户外 svc：`.../g3/closed_loop/outdoor/V3-T0-D1/V2M/svc/V2M_<s>_s<k>_r0/`；`.../g3/.../MAG-B/MAG-B/svc/MAG-B_*`（40）；`work_dirs/exp5_future_view/task2/eval/outdoor/closed_loop/MAG-B/svc/MAG-B_*`（30） | 原始观测 | `m_t6_sim` | — | 70 + 70，t0..t99 | 完整 | **REUSED_VERIFIED** |
| F6-3 | `work_dirs/cvpr_results/geometry_roi_audit/a1/<scene>.npz`（s0，14 个）；`work_dirs/exp5_future_view/ablation_study/gt_points/<s>_s<k>.npz`（6 × 5） | 官方 GT 目标点 | `geometry_roi_audit/scripts/a1_gt_target.py`、`a1_gtpoints_out.py` | — | 38 个 episode | 38/70 | **REUSED_VERIFIED**（38/38 逐位）；缺的 32 个 **NEEDS_GPU_SINGLE_STATE**（轻量 GT 导出，无模型前向，P100 可以） |
| F6-4 | （新算）户外 step-20 mono 逐点掩码 | 掩码 | `audit_c_fig6_cov20.py` / `d_roi_coverage.py` 的做法 | — | 38 个 episode 现在可算 | — | **RECOMPUTE_FROM_RAW (CPU)** |
| F6-5 | （新算）户外 official 逐点掩码 | 掩码 | `abl_cov_replay.py` 的做法 | — | — | 无 | 可选，NEEDS GPU（EpisodeSim 重放，magician env） |
| F6-6 | a1 `mesh_sample` / Macarons++ OBJ | GT 参考几何 | a1 / 原始数据 | — | 14 个场景 | 完整 | CPU 点渲染（RECOMPUTE_FROM_RAW）；纹理网格渲染需要轻量 GPU（`s1_scene_thumbs.render`） |
| F6-7 | `fig/fig2/scripts/s2_stage1_map.py` | 渲染代码 | — | — | — | — | 代码可复用。seen 掩码作为"观测 GT 表面"的定义 **BLOCKED**（未过滤 < 70、用全部像素、测的是像素） |
| F6-8 | `abl_viz.py`（fig_cover）、`t12_viz.py`（covrep / fig_cover）、`t11_viz.py`（raster） | 画图代码 | — | — | — | — | CPU 复用；室内需要一个路径适配器 |
| F6-9 | `work_dirs/cvpr_results/exp7/episodes/mp3d150/{MAG-B,OURS}/*.json` + raw svc；`work_dirs/exp5_future_view/task0/preprocessing/coverage/<level>.npz` | 曲线、原始观测、GT 点 | `sim_in_d.py` / `t23_in_sim.py` / `mp3d_sim.Coverage` | 同 F6-1 | 22 层 × 2，t0..150 | 完整 | **REUSED_VERIFIED** + 逐点掩码 **RECOMPUTE_FROM_RAW (CPU)**（88/88 逐位） |
| F6-10 | `work_dirs/exp5_future_view/task2/viz/covrep_grid/MAG-B/*.npz` ×5 | 逐点首次覆盖步 | `t12_viz.covrep`（经 t27） | MAG-B | 5 个 episode | 部分 | 可用，但建议统一重算（便宜） |
| F6-11 | `experiments/cvpr_results/fig/experiments/protocol/manifest/start_pose_backface.csv` / `_summary.json` | 有效性 | overnight 背面审计 | — | 14 × 5 × 步{0,10,20,50}（只对 V3-T0-D1 轨迹） | MAG-B 轨迹未检查 | **REUSED_VERIFIED**（起点标记）；MAG-B step-20 背面需轻量 GPU 补查 |
| F6-12 | `exp9.../manifests/fig6_cov20_candidates.csv` | 选例数据表 | `exp9.../scripts/audit_c_fig6_cov20.py` | — | 户外 70 + 14，室内 44 + 22 | 完整 | 新产出 |

---

## 5. 需要用户决定的事项（本审计不做决定）

1. **Fig 4 选例规则**：是否沿用现有的预声明规则（主图 alhambra s3 t30 / pantheon s1 t50）？还是在看结果之前新增一个"可见多样性"门槛？现有多数状态的 4 个假设几乎相同（§2.5）。
2. **Fig 4 室内**：是否批准 GPU 单状态前向（L40S，§2.7）？候选池（例如只用 HO-12、刷新步 t ∈ {0..50}）和选例规则需要在扫描之前写定。
3. **Fig 6 观测表面的定义**：用 mono 逐点掩码（CPU，精确，推荐），还是 official（容量上限，需要 GPU 重放）？图注里的 Cov@20 用哪一种？
4. **Fig 6 户外起点**：只用 start 0（14 个场景 CPU 即可），还是允许 start 1–4（32 个 episode 需先做轻量 GPU 的 GT 点导出）？是否排除 inside-mesh 起点和 pantheon s2？是否先补查 MAG-B step-20 的背面？
5. **Fig 6 室内**：只从 HO-12 中选，还是包括 VALSEL-10？
