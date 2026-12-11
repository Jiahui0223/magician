# EXP9 Figure 4（多假设未来观测）验证报告

- 日期：2026-11-11；户外部分只用 CPU（seen2scene env），**没有 GPU 运行，没有提交 Slurm**；室内回放脚本**只写未跑**。
- 主模型 RAYSCOUT = V3-T0@40K + D1，checkpoint `work_dirs/exp6_v3/task0_vae/checkpoints/final.pt`，sha256 `7ed0ddd72bb91d1e8c6563f3192201c24a49fe862b49d2387ea8770915145ab6`。
- 选例规则：`01_GAP_ANALYSIS.md` §3（冻结）。没有修改任何已有文件。

## 0. 结论速览

| 项 | 结果 |
|---|---|
| 户外候选池 | 180 个已核验状态，三项守卫 180/180 为真（沿用 `fig4_scan.py`） |
| 排除（起点或轨迹在网格内部） | 33 个（6 组 scene/start）；其中 4 个只有逐状态背面检查能发现，见 §3.1 |
| 合格（UNKNOWN 射线 ≥ 0.20） | **87** 个 |
| 选例指标 | flip share = UNKNOWN 射线中，4 个样本命中 / 未命中不一致的比例（与 `fig4_scan.py` 的 `flip_share_on_unknown` 完全相同，180/180 重算值与 jsonl 逐位相等） |
| (a) 典型（中位数） | **Pantheon（dev）start 3, step 20**：名次 44/87（百分位 50.6），flip 4.39 %，UNKNOWN 48.4 % |
| (b) 多样性较高（第 90 百分位） | **Colosseum（dev）start 3, step 0**：名次 79/87（百分位 90.8），flip 16.15 %，UNKNOWN 53.6 % |
| 不同场景约束 | 自然满足，无需调整 |
| 已知射线上 4 个样本 | **100 % 逐位相同**，且等于 `t_known`（合格状态 207,356 条已知射线；全池 180/180 个状态） |
| 新增 CPU 守卫（两个选中状态） | 6/6 全部为真（候选位姿、下一帧位姿、GT 深度逐位复核，见 §2.2） |
| 草图 | `raw/fig4_draft/fig4_future_observations.{pdf,png}`（7.0 × 2.14 in，2 行户外），已目检并修正可读性；重跑字节一致 |
| 室内 | `scripts/fig4/fig4_indoor_replay.py` + `.sh` 已写好；CPU 输入检查 12/12 通过，CPU 装配干跑通过；估计每层约 7 GPU 分钟（L40S），12 层约 1.4 GPU 小时 |

## 1. 数据来源

| 列 | 来源 | 说明 |
|---|---|---|
| Hypothesis 1–4 | `work_dirs/cvpr_results/overnight_20261110/intermediates/fig4/<scene>_s<k>.npz`，键 `t<t>_t_dec`、`t<t>_dz`、`t<t>_k_M` | 深度 = `t_dec · k_M · dz`（z 深度，runtime 单位；inf = 传感器量程内无命中）。全池最大值 69.996 < 70，没有超量程的预测 |
| GT future depth | 同一 npz 的 `t<t>_real_depth` / `t<t>_real_valid` | svc t+1 的真实 zbuf 在像素 `[2::4, 2::4]` 取样（64 × 114，与假设同分辨率），有效 = `mask & zbuf < 70` |
| Partial observation + candidate | V3-T0-D1 Table 1 轨迹的 svc t0..t：`work_dirs/cvpr_results/table1/g3/closed_loop/outdoor/V3-T0-D1/V2M/svc/V2M_<s>_s<k>_r0/` | `sample_points`（规划器和评估器用的 10 % 观测点，runtime y-up）+ `cam_center`；候选位姿 = npz 的 `R/T` |
| 合格性 / 排除 | `<scene>.jsonl`（守卫）、`backface_<scene>.jsonl`、`experiments/cvpr_results/fig/experiments/protocol/manifest/start_pose_backface{.csv,_summary.json}` | 见 §3.1 |

单位：户外深度是 Macarons++ 场景单位（runtime 单位 = OBJ × 10，非公制）；室内为米（runtime / 7）。

## 2. 精确性守卫

### 2.1 沿用（`fig4_scan.py`，L40S，2026-11-10）
- ckpt sha256 校验，`core.model.xa is None`（确认 V3-T0）。
- 每个状态：4× grid hash = planner log 的 `coarse_sha256`；所有候选 × 4 个样本的 `value_cov` = planner log 的 `h_value_k`（**逐位**）；svc t+1 的 `pose_idx` = `legal_idx[pick]`。
- 180/180 全部为真，所以图里的 4 个样本就是规划器当时真正打分的样本。

### 2.2 本次新增（CPU，`fig4_panels.py` 内断言）
对两个选中状态逐位核对：
- npz `R` / `T` == svc t 的 `legal_R` / `legal_T[pick]`；svc t+1 的 `R` == 候选 `R`；
- svc t+1 `pose_idx` == svc t `legal_idx[pick]`；
- `real_depth` / `real_valid` == 从 svc t+1 `zbuf` / `mask` 重新取样的结果。

全部为真。另外 `fig4_select.py` 对全部 180 个状态从 npz 重算选例指标，与 `fig4_scan.py` 写入 jsonl 的值逐位相等（脚本内 assert）。

## 3. 选例（冻结规则的执行）

### 3.1 排除"起点或轨迹在网格内部"
规则写的是 `manifest/start_pose_backface.csv`。实现时用了三个来源（排名之前就定下，没有看排名结果）：
1. `start_pose_backface_summary.json` 的 `start_pose_inside_mesh`（alhambra:2、bannerman:1、neuschwanstein:2、neuschwanstein:4）→ 该起点的全部 6 个状态；
2. `start_pose_backface.csv`：该轨迹在步 s ≤ t+1 的检查结果中背面 ≥ 5 %（pantheon:2 的 10/20/50 步）；
3. 同一批池状态自己的逐状态背面检查（`backface_<scene>.jsonl`，`fig4_backface.py`，同一测试、同一 5 % 阈值）：候选视图 t+1、当前视图 t，或已观测的 0, 10, …, t 各步视图中任一 ≥ 5 %。

为什么要加 (3)：manifest 只抽查了第 0/10/20/50 步，漏掉了下面 4 个状态：
- neuschwanstein s0 的 t30/t40/t50：第 30 步的视图有 42 % 背面，地图是在网格内部建起来的；
- pantheon s2 t0：候选视图有 11 % 背面。

结果：排除 33 个状态，只用 (1)(2) 时是 29 个。

**敏感性**（只记录，不采用）：如果只用 (1)(2)，合格数是 89，按同一规则会选出 alhambra s0 t0 / colosseum s1 t0。名次靠近中位数时，指标值非常接近（第 43、44、45 名的 flip 分别为 0.04392、0.04392、0.04468），所以合格集合有很小的变化，选出的状态就会变。

### 3.2 合格条件与指标
- 合格：三项守卫为真、不在网格内部、UNKNOWN 射线占比 ≥ 0.20。
- 180 个状态中 72 个的 UNKNOWN 占比 < 0.20（与排除的状态有重叠）。最终合格 87 个，各场景 10–19 个。按步数分：t0 25、t10 21、t20 15、t30 12、t40 4、t50 10。
- 指标 `flip_share_on_unknown`：
  - 对每条 UNKNOWN 射线 r，hit_k(r) = `isfinite(t_dec[k, r])`；
  - flip(r) = 4 个样本中有的命中、有的不命中；
  - 指标 = flip(r) 在该视图 UNKNOWN 射线上的均值。
  - 这就是旧 `fig4_scan.py` / `fig4_plot.py` 以及审计 C §2.5 的 "flip share"。

### 3.3 排名与选择
- 合格状态按（指标，冻结池顺序）升序排列，N = 87，用最近名次法：
  - (a) 名次 ⌈0.5 N⌉ = 44；
  - (b) 名次 ⌈0.9 N⌉ = 79（不取最大值）。
  - 如果两者来自同一场景，(b) 改取与 (a) 不同场景的最近名次，等距时取较低名次。本次两者场景不同，没有触发。
- 选中：
  - (a) Pantheon s3 t20，flip 0.0439。在所有 4 个样本都命中的 UNKNOWN 射线上，深度极差的中位数为 5.8 单位；m5 "肉眼可见差异"成对比例为 0.161。
  - (b) Colosseum s3 t0，flip 0.1615。同口径下深度极差中位数 8.9 单位；m5 比例 0.213。
- 两个状态的背面比例都低于 0.3 %，guard 6/6 为真。
- 完整排名（87 个合格状态在前，其余按池顺序，附排除或不合格原因）、百分位和全池统计见 `manifests/fig4_selection_outdoor.csv`。该文件有两种行：`row_type=state` 和 `row_type=pool_stat`。

## 4. 诚实说明：假设只在 UNKNOWN 区域不同

- **已知射线**（cls ≠ UNKNOWN）上，4 个样本逐位相同，且等于 `t_known`：
  - 合格状态中 207,356/207,356 条；
  - 全部 180 个状态都是这样。
  - 这是解码的设计：已知表面或已知空的射线，直接取观测值。
- **UNKNOWN 射线**上（87 个合格状态）：
  - flip share 中位数 **4.39 %**，p90 15.5 %（线性插值），均值 6.6 %，最大 29.5 %，最小 0；
  - 换算到全部 7,296 条射线，中位数 2.1 %；
  - m5 "肉眼可见差异"（命中不一致或深度差 > 7 单位，6 对样本取平均）中位数 **5.1 %**。
  - 冻结规则里写的"约 5.5 %"是审计时用 m5 口径、在旧的 83 个合格状态上算出的；本池实测 flip 4.4 %、m5 5.1 %。
- **4 个样本都命中的 UNKNOWN 射线**（占 UNKNOWN 射线的中位数 53 %）：
  - 各状态内深度极差的中位数，再在状态间取中位数，为 0.0 单位；
  - 各状态内深度极差的 p90，再在状态间取中位数，为 6.1 单位。
  - 也就是说，多数状态里样本的差别主要在"有没有表面"，以及少数射线上的远近；在大部分射线上深度完全一致。
- **图中如何体现**：
  - 每个深度面板都画了 UNKNOWN 区域的边界（黑色细线）；边界之外的已知区域，在 4 个假设之间必然逐像素相同。
  - 行标题写明了该状态的 flip 值和池内百分位。
  - 图注应写明：(a) 是池中位数的典型案例，差异有限；(b) 是第 90 百分位。

## 5. 图的构成（草图）

### 5.1 布局
- 宽 7.0 in。每行一个案例，6 列：Partial observation + candidate | GT future depth | Hypothesis 1–4。
- 每行右侧一个色标。行标题格式为"scene / step"，后面接池百分位、名次和 flip 值。
- 文字一律用 "Hypothesis k"，不出现 "K=k" 或 "imagined worlds"。

### 5.2 Partial observation 面板
- **点云**：svc t0..t 的 `sample_points`，用 Fig. 6 的确定性点渲染器（`fig6_render.py`：正交投影、z-buffer 圆形 splat、EDL、深度雾，只读复用）。点按输出像素大小做体素抽稀，确定性地取每个体素的第一个点：
  - Pantheon：174,555 → 26,297；
  - Colosseum：5,840 → 5,059。
- **视角规则**：眼睛在候选相机后方，方位角 = 候选相机前向的反方向 + 45°；仰角户外 35°、室内 60°。室内去掉高于地面 min(2 m, 0.8 × 层高) 的点（天花板）。
- **叠加**：相机路径 0..t（蓝），候选视锥（橙，深度 = 裁剪框较大边的 15 %）。

### 5.3 深度面板
- 每个案例共用一个色图 viridis_r。vmin / vmax = 该案例 GT 与 4 个假设所有有效深度的 min / max，向外取整：
  - Pantheon 7–70 场景单位；
  - Colosseum 16–70 场景单位；
  - 室内取整步长为 0.1 m。
- 无效或无命中的像素为中性灰 `#D9D9D9`；UNKNOWN 边界为黑色细线。

### 5.4 可读性修正（读 PNG 后改的）
- 第一列标题被裁掉 → 改成两行；
- 白色 UNKNOWN 边界在黄色和灰色上看不清 → 改成黑色；
- 相机路径与边界都是黑色、容易混淆 → 路径改成蓝色；
- 图例溢出 → 改成两行；
- 视锥过大、遮挡点云 → 改小并降低填充不透明度。

### 5.5 其他说明
- 每个面板用到的原始数组（含渲染好的点云图像、视锥、路径、深度数组、色标范围、元数据 json）都在 `work_dirs/cvpr_results/exp9_ablation_qualitative/fig4/<case>.npz`，单面板图在同目录的 `panels/`。
- 逐面板来源见 `raw/fig4_draft/source_manifest.csv`（12 行）。
- `fig4_select` → `fig4_panels` → `fig4_layout` 整条链重跑后，PDF、PNG 和两个 CSV 字节一致。
- **已知的小差异**：打分射线穿过 4 × 4 像素块的中心（连续坐标 4i + 1.5），GT 取的是像素 4i + 2，相差不到半个像素。这沿用了 `fig4_scan.py` 已核验的取样方式。

## 6. 室内计划（只写未跑）

### 6.1 脚本
`scripts/fig4/fig4_indoor_replay.py` 加上启动器 `fig4_indoor_replay.sh`：一个进程处理一层，各层依次运行。

### 6.2 链路
在同一进程里，按 `fig/experiments/mp3d_uav/scripts/d_in_planner.py` 的 `__main__` 顺序组装：
1. `PV3.ckpt_override`（V3_CKPT = final.pt）；
2. `PF.patch()`（b2）；
3. `PV3.install()`；
4. `DP.install("d1")`（`fig/experiments/mp3d_uav/configs/d_config_mp3d.yaml`、`--scene <level>`、MP3D 位姿表）；
5. `install_once_capture()`；
6. 然后照 t23 的方式建 `TP.Planner("V2K4", level, tag, cuda)`，带冻结值 hook；n_win = 5 的补丁在 import 时完成。

每步执行 `pl.step(t, svc_t)`，然后 `nv_choice(scores, svc_t, "T2|V2M|<tag>", t)`。输入就是 EXP7 存下的 svc 记录。

### 6.3 守卫（每步 t = 0..50 都对照 `planner.jsonl`）
- **D1 分数逐位相等**（float64）。log 里存的是 Python repr 浮点数，能精确还原，所以"记录精度"就是完整的 float64。`--tol` 只用于诊断，此时状态仍记为不相等。
- pick、argmax pick、fallback、nv_candidates 都要相等，不等就停止。
- 每个刷新步的 `box_m` 相等。
- svc t+1 的 `pose_idx` == `legal_idx[pick]`。
- ckpt sha256 正确，且 `xa is None`。
- 结束时检查 capture-once 的点数 = svc 0..50 的 `sample_points` 总数。
- 4× grid hash 在室内 log 里没有，所以没法对照；本脚本会把每个刷新步的 hash 存下来，供以后使用。
- 没有安装 LeakGuard。它只拦截文件读取，而 EXP7 的 log 每行都是 `guard_denied == []`（已断言）。

### 6.4 取样方式
与户外 `fig4_scan.py` / Fig. 2 `m3_planner_replay.py` 相同，都是 `score_state(..., keep_hits=True)`：
- 在 d_policy 包装外面再包一层，只把 keep_hits 设为 True，取的是**规划器自己那一次调用**的 hits，不做第二次前向。
- d_policy 内部本来就以 keep_hits=True 调用冻结的 score_state，所以这一层不改变任何数值。

### 6.5 输出
- 在 t ∈ {10, 20, 30, 40, 50}，对**执行的候选**存 `fig4/indoor/<tag>_t<t>.npz`。
- 键名与户外相同（b, y, t_dec, dz, k_M, cls, t_known, novel, value_k, pick, R, T, real_*, cur_*），另加 scores_replay / logged、box_m、coarse hash、元数据。
- 另有 `<tag>.jsonl`（`fig4_select --domain indoor` 读取）、`<tag>.steps.jsonl`（每步守卫）、`<tag>.done.json`。

### 6.6 运行前已在 CPU 上做的检查（无 GPU）
- `CHECK=1` 输入检查 12/12 ALL_OK：planner_info 的 sha / d1 / b2 / n_win / d_config、log 连续、guard_denied 为空、svc t0..t51 齐全、位姿表齐全、5 个刷新步的下一帧 = log pick。
- import 加装配干跑：ckpt_override → b2 → PV3 → DP d1（位姿表 23,040 个位姿）→ capture-once，全部通过。
- 用合成假设在 scratch 目录跑通了室内的 select / panels / layout 代码路径，包括天花板裁剪和 4 行布局。没有写任何项目路径。

### 6.7 命令
在一张空闲 L40S 上，节点 gpu114 或 gpu115；EXP7 的 HO 回合都在这两个节点上跑，逐位相等只能在同型号 GPU 上期望：
```bash
bash experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/fig4/fig4_indoor_replay.sh <GPU>
# 单层：bash .../fig4_indoor_replay.sh <GPU> QUCTc6BB5sX_L0
```
跑完后：
```bash
PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin/python; cd experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/fig4
$PY -I fig4_select.py --domain indoor && $PY -I fig4_panels.py --domain indoor && $PY -I fig4_layout.py --domains outdoor indoor
```

### 6.8 GPU 时间估计
- EXP7 log 中 t = 0..50 的 decision_s 之和，12 层里有 10 层是 5.4–6.4 分钟。
- 另外两层是 19.6 分钟和 36.5 分钟（oLBMNvg9in8_L0、TbHJrupSAjP_L1），可能是当时 GPU 共享造成的。
- 加上模型加载和 IO（约 1 分钟），独占 L40S 时**每层约 7 GPU 分钟**，12 层约 85 分钟（约 1.4 GPU 小时）；最坏情况约 2.5 小时。
- 显存峰值约 19.6 GB。
- 室内池共 60 个状态（12 层 × 5 步）。合格条件和选例规则与户外相同，"不同场景"在室内指不同层。

## 7. 新文件

**脚本**（`experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/fig4/`）：
- `fig4_select.py`
- `fig4_panels.py`
- `fig4_layout.py`
- `fig4_indoor_replay.py`
- `fig4_indoor_replay.sh`

**manifest**：`experiments/cvpr_results/fig/experiments/ablation_qualitative/manifests/fig4_selection_outdoor.csv`

**草图**（`experiments/cvpr_results/fig/experiments/ablation_qualitative/raw/fig4_draft/`）：
- `fig4_future_observations.pdf`
- `fig4_future_observations.png`
- `source_manifest.csv`

**面板数据**（`work_dirs/cvpr_results/exp9_ablation_qualitative/fig4/`）：
- `outdoor_pantheon_s3_t20.npz`
- `outdoor_colosseum_s3_t0.npz`
- `panels/*.{png,pdf}`（12 张单面板）

**本报告**：`experiments/cvpr_results/fig/experiments/ablation_qualitative/reports/05_FIGURE4_VALIDATION.md`

## 8. 需要用户确认的事项
1. 排除来源 (3)（逐状态背面检查）是否认可。如果只按 manifest 字面执行，选出的会是 alhambra s0 t0 / colosseum s1 t0，但池中会包含 neuschwanstein s0 t30–50 和 pantheon s2 t0 这类网格内部的状态。
2. 图注里的全池统计请用实测值：flip 中位数 4.4 %（m5 口径 5.1 %），而不是"约 5.5 %"。
3. 室内回放需要一张 L40S，约 1.5 小时；需要批准后再跑。
4. 旧 `fig/fig4` 的归档，按 `01_GAP_ANALYSIS.md` 的说法要等新版本通过验证后再做。本次没有动。

---

## v2（2026-11-11 22:10，按用户 21:35 的要求修订；见 `01_GAP_ANALYSIS.md` 偏差日志 "2026-11-11 21:35，Fig. 4"）

### v2.0 结论速览

| 项 | 结果 |
|---|---|
| 选例规则 | `fig4_select.py --rule max_p90`：合格池中 flip share **最大** + **第 90 百分位**（nearest rank），两者不同场景；池、合格条件、指标、排名与 v1 完全相同 |
| (a) 最大 | **Colosseum s2, step 50**：名次 87/87，flip **29.5 %**，UNKNOWN 35.8 % |
| (b) 第 90 百分位 | **Bannerman s3, step 0**：目标名次 ⌈0.9 × 87⌉ = 79 是 colosseum s3 t0（与 (a) 同场景）→ 按不同场景规则移到最近名次 78（距离 1）；flip **15.1 %**，UNKNOWN 100 % |
| 左列 | 真实场景的**彩色纹理网格渲染**（固定规则的斜视角）+ 相机路径 0..t（细蓝线）+ 第 t 步相机（蓝点）+ 候选（实际执行的下一视角）视锥（橙） |
| 其余列 | GT future depth、Hypothesis 1–4 **与 v1 完全相同**（同一函数 `fig4_panels.depth_arrays / draw_depth`，每行一个色标，UNKNOWN 边界黑线） |
| 行标题 | 只保留"场景, step t"；池统计移到图注 |
| 守卫 | v1 的 CPU 守卫 6/6 + 新增场景渲染守卫 G1–G3 全部为真（见 v2.2） |
| GPU | 只用 gpu115 物理 GPU 1（`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`），allocator 上限 6.5 GB，实测峰值 1.86 GB；没有用 gpu114，没有 Slurm |
| 草图 | `raw/fig4_v2_draft/fig4_future_observations.{pdf,png}`（7.0 × 2.06 in，户外 2 行；版式已支持再加 2 行室内）；已读 PNG 并调整可读性 |
| **需注意** | (a) 的相机在场景 ROI 盒子外面，它的"大分歧"主要来自模型网格外的近处地面（v2.4）。规则照用户要求执行，未改；是否换例请用户决定 |
| 室内 | 左列代码已就绪并在 5 个真实室内状态上干跑通过（G1–G3 全真）；4 行版式用合成假设在 scratch 跑通；等回放结束后用 `fig4_v2_indoor_chain.sh` 一条命令出图 |

### v2.1 选例
- `fig4_select.py` 新增 `--rule {median_p90, max_p90}`（用户明确要求做成该脚本的选项，这是本次唯一修改的已有文件）。
  - 默认 `median_p90` 仍写 `manifests/fig4_selection_<domain>.csv`；修改后重跑，`fig4_selection_outdoor.csv` 与修改前**字节一致**（md5 `f78e5df3b4a42f2bb8f86ad8eb631a28`）。
  - `max_p90` 写 `manifests/fig4_selection_<domain>_maxp90.csv`（新文件，格式与 v1 相同：`row_type=state` 87 个合格状态在前 + `row_type=pool_stat`）。
  - 规则：(a) = 名次 N；(b) = 名次 ⌈0.9 N⌉；若 (b) 与 (a) 同场景（室内：同层），(b) 移到与 (a) 不同场景的最近名次，等距时取较低名次。室内直接沿用（`--domain indoor --rule max_p90`）。
- 结果与用户给出的完全一致：Colosseum s2 t50（0.2949）/ Bannerman s3 t0（0.1513）。
- 敏感性（只记录）：只用 manifest 排除源 (1)(2) 时，N = 89，选出 colosseum s2 t50 / bannerman s0 t10。
- 背面比例：(a) 候选视图 0.79 %，(b) 0.01 %，都低于 5 % 阈值。

### v2.2 左列：彩色真实场景 + 相机（`fig4_v2_scene.py`，magician env，GPU 轻量光栅化，无模型推理）
**场景**
- 户外：Macarons++ OBJ × 10 + 自带纹理，用 Fig. 2 `s1_scene_thumbs.load`（= MAGICIAN `load_scene`）加载；`get_rgb_renderer`（SoftPhong + ambient 0.85）+ 场景对比度系数，与 Fig. 2 / 模拟器一致。
- 室内：传感器网格（`mp3d_sim.mesh_zup` → `zup_m_to_rt`）+ OBJ 自带纹理（逐面 TexturesAtlas；逻辑复制自 `fisherrf_sim_in.TexturedRGB`：按质心匹配 OBJ 面并逐角点核对 ≤ 1e-5 m；atlas 改为 CPU 分块构建，因为 GPU 上的 grid_sample 会按面展开纹理而 OOM）。只显示该层 xy 盒子内、高度低于 floor + min(2.0 m, 0.8 × 层高) 的面（去天花板，与 v1 / Fig. 6 同规则）。
- `scripts/fig6_v2/` 的文件没有 import 也没有修改；只参考了 `f6v2_prep.build_atlas` 在 CPU 上分块建 atlas 的做法（那边是 CPU 网格预处理，没有可直接复用的渲染代码）。

**视角规则（固定，不按案例调）**
- 眼睛方向 = 候选相机前向的水平反方向再绕竖直轴 +45°（与 v1 / `fig6_render.oblique_basis` 同约定）；仰角户外 35°、室内 60°；透视相机，竖直视场 35°。
- 目标点和距离自动拟合，使"取景集合"占满面板（92 %）：
  - 户外：ROI 盒子内网格顶点的包围盒 + 第 t 步相机 + 候选视锥。路径 0..t 照画（超出面板处裁掉），但不参与取景，因为早期相机常飞到场景外很远。
  - 室内：候选视图观测到的点（只取显示出来的面上的点）+ 最近 10 步路径 + 视锥，水平至少 8 m（整层最大 46 m，整层取景时相机看不清）。
- 视锥深度 = 取景集合水平尺度的 16 %，只是位姿符号，不表示量程（(a) 18.6、(b) 17.6 场景单位）。
- 渲染 2280 × 1280（2× 超采样）→ 盒式滤波存为 1140 × 640，与深度面板同为 114:64；叠加层是矢量（PDF 中为线条）。

**守卫（脚本内断言，不满足即 STOP）**

| 守卫 | 内容 | (a) Colosseum s2 t50 | (b) Bannerman s3 t0 |
|---|---|---|---|
| G1 | svc t+1 的 R/T == svc t 的 legal_R/T[pick]，pose_idx == legal_idx[pick]（逐位） | 真 | 真 |
| G2 | 用候选位姿（模拟器相机，256 × 456，完整网格）重渲深度 vs 存储的 svc t+1 zbuf：mask 一致率 ≥ 0.99，\|Δz\| 中位数 ≤ 1 % z | 1.0000 / 0.0000 | 1.0000 / 0.0000 |
| G3 | 已观测点（svc t 与 t+1 的 sample_points）投到总览渲染：落在渲染表面上（7 × 7 超采样像素窗口内）或被遮挡；"浮在表面前"+"落在背景" ≤ 5 % | 表面 0.966 / 遮挡 0.034 / 前 0 / 背景 0 | 表面 0.215 / 遮挡 0.785 / 前 0 / 背景 0 |
| panels | 场景 npz 的候选 R/T == 规划器状态 R/T（逐位），pick、t 相同；v1 CPU 守卫 6/6 | 真 | 真 |

- G2 证明网格坐标系与位姿约定和模拟器完全一致，所以用同一约定画出的视锥、相机点就在正确位置。
- G3 证明总览相机的投影与渲染图对齐（错位时点会浮在表面前或落到背景上）。(b) 遮挡比例高，是因为相机在城堡内院、从外面斜看时大部分观测点被墙和树挡住，不是错位。
- G3 的两处实现细节（室内干跑时发现，排名前就定下，户外结果不受影响）：
  - 只检测"来源面被显示"的点：来源面由 G2 重渲的 pix_to_face 在 sample_pixel_flat 处取得；模拟器用同一种子的 randperm 取点和像素，已核对 1:1 对应（像素和 z 都 100 % 吻合）。室内去天花板后，被裁掉的面上的点不能参与检测。
  - 跳过总览视角下几乎侧对的面（\|cos(法线, 视线)\| < 0.1）上的点，并记录数量：侧对墙在光栅化时只剩细条，点会落到后面的地板上，这不是错位。(a) 跳过 417 个，(b) 跳过 2,079 个。
- 资源：峰值显存 1.86 GB（(a)）/ 1.59 GB（(b)），每例 13–29 s；GPU 1 上同时有闭环 worker 在跑。
- 可复现性：
  - 叠加几何（路径、视锥、视角）逐位可复现；Bannerman 渲染逐位可复现。
  - Colosseum 渲染三次重跑间有 ≤ 256 / 729,600 像素（0.035 %）不同（最大差 51/255），来自共面重叠面在 PyTorch3D 分箱光栅化中的先后次序，肉眼不可见。
  - CPU 部分（panels → layout）重跑后 PDF、PNG、CSV、npz 字节一致。

### v2.3 版式与可读性（读 PNG 后的调整）
- 6 列等大（每列 1.045 in），左列与深度面板同为 114:64，行高不变；列标题 "Scene + camera"。
- 行标题只保留 "(a) Colosseum, step 50" / "(b) Bannerman, step 0"，名次、百分位、flip 值都移到图注。
- 路径线加白色描边，并从 0.7 pt 减到 0.55 pt：原来太抢眼。视锥 0.9 pt 加白描边、填充透明度 0.32；第 t 步相机为蓝点白边，画在视锥之上，所以 (b) 原地转向时仍可见。
- 图例 5 项：相机、路径、候选视锥（自定义视锥图标）、灰色无表面、UNKNOWN 边界。去掉了 v1 的 "observed points"。
- 300 dpi 下逐面板查看：
  - Colosseum 一眼可认，候选视锥指向斗兽场外侧的街道 / 地面；
  - Bannerman 的城堡废墟可辨，相机在内院、朝上看墙。
  - PDF 用 pdftoppm 光栅化后与 PNG 一致。

### v2.4 诚实说明（v2 新增，请用户看）
- 与 v1 相同：已知射线上 4 个样本恒相同（87 个合格状态的 207,356 条已知射线，100 %）；合格状态的 flip 中位数 4.39 %（线性 p90 15.5 %，均值 6.6 %）。图里两行是**刻意挑出的最大 / 第 90 百分位**，不代表典型状态。
- **(a) Colosseum s2 t50 的几何很特殊（建议用户知情后再定）**：
  - 第 t 步相机在 (65, 4, 45)，候选在 (55, 4, 45)，都在 ROI 盒子外（x 上限 52.6）。候选斜向下看近处地面，GT 深度中位数只有 5.7 单位。
  - 这些地面在模型网格之外。UNKNOWN 射线上 GT 命中点只有 5.2 % 在盒子内；38 % 的射线是 CLS_EMPTY（射线上没有域内未知样本，也没有已知命中），所以 4 个假设都画成灰色，而 GT 是近处地面。
  - UNKNOWN 射线上 4 个样本的命中点有 72.6 % 比真实地面远 10 % 以上，也就是模型在真实地面"后面 / 下面"的未观测空间里放了表面。
  - 所以这一例的"分歧最大"主要来自场景盒子外的几何，不是模型对场景内部的多样想象。池中第 2 大的 colosseum s3 t50 也是同一情况（GT 命中在盒内 0.1 %）。
- 敏感性（只记录，**未采用**；规则是用户指定的）：

  | 附加条件 | N | 最大 | 第 90 百分位 | flip 中位数 |
  |---|---|---|---|---|
  | UNKNOWN 射线 GT 命中点在 ROI 盒内 ≥ 50 % | 69 | redeemer s3 t0（0.246） | bannerman s3 t0（0.151，不变） | 4.39 % |
  | 相机在 ROI 盒内 | 40 | bannerman s0 t10（0.219） | alhambra s0 t10（0.142） | 4.34 % |

- (b) Bannerman s3 t0 没有这个问题：相机在盒内，GT 命中 99.6 % 在盒内；比 GT 远 10 % 以上的样本命中只有 5.3 %。step 0 时全部射线都是 UNKNOWN，所以面板里没有边界线；候选是原地转向（位置不变）。

### v2.5 室内（代码就绪，未跑室内选例 / 出图）
- 回放正在 gpu114 GPU 0 上由别的流程运行（本次没有碰）。22:06 时 12 层中已完成 5 层，约每层 4 分钟。
- 回放全部完成后执行 `bash experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/fig4/fig4_v2_indoor_chain.sh`（`WAIT=1` 可轮询等待）。依次运行：
  1. `fig4_select --domain indoor`（v1 规则，保留）和 `--rule max_p90`；
  2. ssh 到 gpu115、在 GPU 1 上跑 `fig4_v2_scene --domain indoor`；
  3. `fig4_v2_panels --domain indoor`；
  4. `fig4_v2_layout --domains outdoor indoor`（4 行）。
  - 会覆盖 `raw/fig4_v2_draft/` 的 2 行版。出图后需要再读一次 PNG，检查室内行的可读性。
- 已做的干跑：
  - **真实室内状态**（gpu115 GPU 1）：QUCTc6BB5sX_L0 S31 t20、2azQ1b91cZZ_L0 S60 t30、TbHJrupSAjP_L2 S2 t40、oLBMNvg9in8_L1 S36 t50、Z6MFQCViBuw_L0 S6 t10。
    - G1 全真；G2 mask 一致率 1.0000，\|Δz\| 中位数 0；G3 表面 0.81–0.98，"前 + 背景" ≤ 0.3 %。
    - 峰值显存 0.45–0.58 GB，每例约 10 s。
    - 输出在 `work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v2/dryrun_indoor/`（含 QA 图，不进图）。
  - **4 行版式**（只在 scratch，没写项目路径）：用合成假设 + 上面 2 个真实室内渲染跑通 panels → layout。米制色标、"MP3D <scan> L<k>, step t" 行标题正常。

### v2.6 图注建议（英文）
> **Figure 4. Multi-hypothesis future observations.** Each row is one planner state of RAYSCOUT at step *t*. *Left:* the real scene (textured mesh, for orientation only; the agent never sees it) with the camera at step *t* (blue dot), its path so far (blue line) and the candidate view the planner executed next (orange frustum). *Right:* the depth the agent actually observed from that view (GT future depth) and the first-hit depth decoded from each of the *K* = 4 belief samples the planner scored for this candidate (Hypothesis 1–4), on one colour scale per row; grey = no surface within the sensor range (GT) or no predicted hit. Hypotheses can differ only inside the black outline (rays that are still unknown); every other ray is fixed by the partial map (a known surface, observed free space, or a ray that leaves the modelled scene region), so the four samples are identical there by construction; in (b), at step 0, all rays are unknown. **The rows are deliberately chosen to show the largest disagreement and are not typical.** Among the 87 eligible outdoor states (unknown rays ≥ 20 % of the view), (a) has the largest disagreement (hit/no-hit differs between the hypotheses on 29.5 % of its unknown rays) and (b) is the 90th-percentile state from a different scene (15.1 %). Across all eligible states the median disagreement is only 4.4 % of the unknown rays, and the samples are identical on every known ray. In (a) the camera stands just outside the modelled scene region: the near ground it sees lies outside the model's grid, so no hypothesis predicts it. Outdoor depth in Macarons++ scene units[; indoor rows (c, d): metres, same selection rule over the 60 indoor states].

（如果用户按 v2.4 换掉 (a)，图注中的数字和最后一句需相应修改。）

### v2.7 新文件 / 修改
- 修改（用户要求）：`scripts/fig4/fig4_select.py`。只新增 `--rule` 选项；默认输出字节一致。
- 新脚本（`scripts/fig4/`）：
  - `fig4_v2_scene.py`：magician env，gpu115 GPU 1；
  - `fig4_v2_panels.py`、`fig4_v2_layout.py`：seen2scene env，CPU；
  - `fig4_v2_indoor_chain.sh`。
- manifest：`manifests/fig4_selection_outdoor_maxp90.csv`
- 草图：`raw/fig4_v2_draft/fig4_future_observations.{pdf,png}`、`raw/fig4_v2_draft/source_manifest.csv`（12 行，逐面板列出上游文件、守卫和视角）。
- 面板数据（`work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v2/`）：
  - `<case>.npz`：每个面板用到的全部数组 + meta；
  - `scene/<case>.{npz,json}` 和 `_qa.png`；
  - `panels/<case>__{scene,gt,hyp1..4}.{png,pdf}`；
  - `dryrun_indoor/`。
- 未改动：v1 草图 `raw/fig4_draft/`（md5 不变）、STATUS.md、偏差日志（按本次指令只追加本报告）。

### v2.8 需要用户确认
1. (a) 是否保留 Colosseum s2 t50（规则的字面结果，但分歧来自场景盒外几何，见 v2.4），还是加"GT 在 ROI 内"条件改用 redeemer s3 t0（(b) 不变）。
2. 左列视角规则（候选身后 +45°、户外 35° / 室内 60°）与取景（户外整场景、室内候选视野周围 ≥ 8 m）是否认可。
3. 室内回放完成后是否由我运行 `fig4_v2_indoor_chain.sh`，并检查 4 行版的可读性。

---

## v3（2026-11-11 22:35，按用户 22:15 的决定修订；见 `01_GAP_ANALYSIS.md` 偏差日志 "Fig. 4 v3"）

### v3.0 结论速览

| 项 | 结果 |
|---|---|
| 选例规则 | `fig4_select.py --rule max_p90_inbox` = v2 的 max_p90，另加有效性条件：UNKNOWN 射线的 GT 命中点 ≥ 50 % 落在场景 ROI 盒内。户外、室内完全同一规则 |
| 户外 (a) 最大 | **Redeemer s3, step 0**：名次 69/69，flip **24.6 %**，UNKNOWN 68.4 %，GT 命中在盒内 62.1 % |
| 户外 (b) 第 90 百分位 | **Bannerman s3, step 0**：名次 63/69（⌈0.9 × 69⌉ = 63，未触发不同场景调整），flip **15.1 %**，UNKNOWN 100 %，盒内 99.6 % |
| 室内 (c) 最大 | **MP3D TbHJrupSAjP L2, step 10**：名次 41/41，flip **29.8 %**，UNKNOWN 100 %，盒内 59.9 % |
| 室内 (d) 第 90 百分位 | **MP3D oLBMNvg9in8 L2, step 10**：名次 37/41，flip **21.5 %**，UNKNOWN 100 %，盒内 82.0 % |
| 第一列 | **Camera view (RGB)**：带纹理网格从候选（实际执行的下一视角）位姿渲染的真实彩色图像；相机、内参、分辨率与传感器相同（fov 60，256 × 456），与 GT future depth 逐像素对齐 |
| 对齐验证 | 4 个案例，同一次光栅化得到的深度 vs 存储的 GT 下一帧深度：全图 mask 一致率 1.0000，**最大 \|Δz\| = 0，逐位相等比例 1.0000**；64 × 114 GT 单元同样为 0 / 1.0000 |
| 其余列 | GT future depth、Hypothesis 1–4 与 v1/v2 相同（同一函数） |
| 补充材料 | 4 个案例的 v2 场景全景 + 相机视锥：`raw/fig4_v3_draft/supp_scene_overview/<case>.{png,pdf}`；v2 草图与数据原样保留 |
| 草图 | `raw/fig4_v3_draft/fig4_future_observations.{pdf,png}`（7.0 × 3.50 in，户外 2 行 + 室内 2 行）；已读 PNG 和 PDF 光栅化 |
| GPU | 只用 gpu115 物理 GPU 1，每例 10–23 s，峰值 0.54–1.90 GB；没有用 gpu114，没有 Slurm |
| 室内链 | 回放 22:29 结束（launcher.log 出现 "fig4 indoor replays done"，12/12 done.json，回放自身守卫逐位通过）→ 我按更新后的 `fig4_v2_indoor_chain.sh` 跑完，22:31 出 4 行图 |

### v3.1 选例
- `fig4_select.py` 新增 `--rule max_p90_inbox`；输出 `manifests/fig4_selection_<domain>_maxp90_inbox.csv`，比 v2 多 5 列：`gt_hits_unknown_n`、`gt_hits_unknown_in_roi_share`、`gt_hits_all_in_roi_share`、`roi_lo`、`roi_hi`。
  - 旧规则的输出在 scratch 里重跑核对，字节一致：`fig4_selection_outdoor.csv` md5 `f78e5df3…`，`_maxp90.csv` `f16629d4…`。
  - 项目里的这两个文件没有重写。
- 有效性条件：
  - 每个 64 × 114 打分射线的 GT 命中点 = 传感器像素 (4r+2, 4c+2) 上的 GT z 深度，用候选相机反投影（PyTorch3D 约定，像素中心 +0.5）。
  - 只看 UNKNOWN 射线（cls = 0 且 GT 有效）上的命中点，要求落在 ROI 盒内的比例 ≥ 0.50；没有任何 GT 命中的状态视为不满足。
  - ROI 盒：户外 = settings.json × 10（评估器 / P1 盒）；室内 = 场景卡 `box_m`（z-up 米 → runtime）。
  - 反投影公式在 GPU 端与光栅化得到的表面点逐像素核对（A4）：4 个案例的最大偏差 ≤ 1.9e-5 单位，相对 ≤ 1.4e-6。
- 户外：
  - 87 个原合格状态中有 18 个不满足条件，剩 N = 69。
  - 被排除的包括原 (a) colosseum s2 t50（5.2 %）和第 2 大的 colosseum s3 t50（0.1 %）。
  - 合格池 flip 中位数 4.39 %（不变）、均值 6.4 %、线性 p90 14.9 %、最大 24.6 %；已知射线 143,450 条，4 个样本 100 % 逐位相同。
- 室内（HO-12，60 个状态）：
  - UNKNOWN < 0.20 的有 18 个，不满足盒内条件的有 1 个，剩 N = 41。
  - flip 中位数 6.95 %、均值 9.8 %、最大 29.8 %；已知射线 105,246 条，4 个样本 100 % 逐位相同。
  - 室内去掉条件（max_p90）时选出的两例相同。
  - 室内合格状态中有 13/41 的 UNKNOWN 占比为 100 %，两例都是。
- 敏感性（只记录）：
  - 条件改为"全部 GT 命中"而非只看 UNKNOWN 射线：户外 → redeemer s3 t0 | pantheon s1 t0，(b) 不同；室内不变。
  - 只用 manifest 排除源 (1)(2)：户外 → pantheon s2 t0 | bannerman s3 t0；pantheon s2 t0 的候选视图背面占 11 %，被排除源 (3) 排掉。
- 关于 (a) Redeemer 的如实说明：
  - 相机在 (8, 66.9, 2.2)，高于 ROI 盒顶（y 58.8），俯视 60°。
  - 只有 21 % 的射线在 70 单位量程内有表面，所以 GT 图大部分是灰色；而 RGB 图把远处山体也画了出来，RGB 不受量程限制。
  - UNKNOWN 射线的真实表面 62 % 在盒内；样本命中点没有比真实表面远 10 % 以上的（v2 的诊断：0.000），这一点与原 (a) 不同。

### v3.2 第一列：Camera view (RGB)（`fig4_v3_camview.py`，magician env，GPU 轻量光栅化，无模型推理）
- 相机：直接使用 svc t+1 的 R/T（A1：== svc t 的 legal_R/T[pick]，逐位），传感器相机 `FoVPerspectiveCameras(R, T, fov 60, znear 1, zfar 750)`，分辨率 256 × 456。
  - GT future depth 的 64 × 114 单元就是该图像的像素 (4r+2, 4c+2)。
  - 在版式里，RGB 用与深度面板相同的单元坐标（extent −0.5…113.5 × −0.5…63.5）显示，所以 RGB 的 4 × 4 像素块正好位于对应深度单元之下。
  - UNKNOWN 边界线也画在 RGB 上（只有 (a) 有边界，其余三例全部射线都是 UNKNOWN）。
- 着色：
  - 户外 = MAGICIAN `get_rgb_renderer` + 场景对比度系数，即模拟器的 RGB 采集方式，max_faces_per_bin = 面数。
  - 室内 = `fisherrf_sim_in.TexturedRGB` 的设定（SoftPhong + 环境光 0.85，OBJ 自带 UV 的逐面 atlas），atlas 只为该位姿可见的面构建。可见面由完整传感器网格以同一光栅化设定求出；纹理渲染的 zbuf 与完整网格的 zbuf 逐位相等（脚本内断言）。
  - 无命中的像素（天空、网格空洞）保留渲染器背景白色。
- 对齐守卫（脚本内断言）：

  | 案例 | A2 全图 mask 一致率 | A2 最大 \|Δz\| / 逐位相等 | A3 GT 单元 最大 \|Δz\| / 逐位相等 | A4 反投影偏差 |
  |---|---|---|---|---|
  | Redeemer s3 t0 | 1.0000 | 0 / 1.0000（55,173 像素） | 0 / 1.0000（1,548 单元） | 1.5e-5 |
  | Bannerman s3 t0 | 1.0000 | 0 / 1.0000 | 0 / 1.0000 | 1.6e-5 |
  | TbHJrupSAjP_L2 S2 t10 | 1.0000 | 0 / 1.0000 | 0 / 1.0000 | 1.9e-5 |
  | oLBMNvg9in8_L2 S50 t10 | 1.0000 | 0 / 1.0000 | 0 / 1.0000 | 8.7e-6 |

  也就是说，RGB 每个像素显示的面，正是存储的 GT 深度在该像素所测到的面。
- `fig4_v3_panels.py` 另外逐位核对：camview 候选 R/T == 规划器状态 R/T，pick 相同；v1 CPU 守卫 6/6。
- 同一脚本还用 v2 代码为 4 个 v3 案例重渲了场景全景（补充材料），G1–G3 全真。
- 资源：每例 10–23 s；峰值显存户外 1.90 GB、室内 0.57 GB。
- 可复现性：CPU 部分（panels → layout）重跑后 PDF、PNG、CSV 字节一致。

### v3.3 版式与可读性
- 列：Camera view (RGB) | GT future depth | Hypothesis 1–4；每行一个色标（户外场景单位，室内米）。
- 行标题："(a) Redeemer, step 0"、"(b) Bannerman, step 0"、"(c) MP3D TbHJrupSAjP L2, step 10"、"(d) MP3D oLBMNvg9in8 L2, step 10"。
- 图例只剩两项：灰色无表面、UNKNOWN 边界。相机、路径、视锥的图例随左列一起去掉。
- 读图检查（PNG 300 dpi 和 PDF 光栅化）：
  - RGB 与 GT 深度的结构逐处对应：(d) 的餐桌、门洞、壁炉，(c) 的窗、淋浴间，(b) 的墙和窗洞。
  - 文字和色标可读。
- 已知的视觉差异：
  - RGB 能看到 70 单位 / 10 m 量程以外的表面，GT 和假设在那里是灰色，例如 (a) 的山体；
  - 室内 RGB 中的网格空洞显示为白色，例如 (c) 窗外。

### v3.4 图注建议（英文）
> **Figure 4. Multi-hypothesis future observations.** Each row is one planner state of RAYSCOUT at step *t*. *Camera view (RGB):* the real image of the candidate view that the planner executed next (textured mesh rendered from the candidate pose with the sensor's intrinsics; pixel-aligned with the depth panels; shown for reference, the agent never sees colour). *GT future depth:* the depth the agent actually observed from that view. *Hypothesis 1–4:* the first-hit depth decoded from each of the *K* = 4 belief samples that the planner scored for this candidate. One colour scale per row; grey = no surface within the sensor range (70 scene units outdoors, 10 m indoors) or no predicted hit, so distant surfaces visible in the RGB image can be grey. The samples can differ only on rays that are still unknown (inside the black outline in (a); in (b)–(d) every ray of the view is unknown); every other ray is fixed by the partial map and identical in all samples by construction. **The rows are deliberately chosen to show the largest disagreement and are not typical.** Per domain we keep states whose unknown rays cover ≥ 20 % of the view and whose real surfaces on those rays lie mostly (≥ 50 %) inside the modelled scene region (69 outdoor, 41 indoor states), and show the state with the largest disagreement ((a) 24.6 %, (c) 29.8 % of the unknown rays change between hit and no hit across the samples) and the 90th-percentile state from a different scene ((b) 15.1 %, (d) 21.5 %). The median disagreement is only 4.4 % (outdoor) and 7.0 % (indoor) of the unknown rays, and the samples are identical on every known ray. Outdoor depth in Macarons++ scene units, indoor in metres.

### v3.5 新文件 / 修改
- 修改（用户要求）：
  - `scripts/fig4/fig4_select.py`：新增 `--rule max_p90_inbox` 以及 `roi_box` / `gt_hit_points` / `inbox_metrics`；旧规则的输出不变。
  - 本会话自己新建的 `fig4_v2_scene.py`：`Indoor` 的纹理构建拆成 `textured_subset()`，选例 CSV 后缀改为参数；v2 行为不变。
  - `fig4_v2_indoor_chain.sh`：改为等待 launcher.log 的 "fig4 indoor replays done" 并检查 12 个 done.json，然后跑 3 种选例、v3 camview、v3 panels、v3 4 行版式。
- 新脚本：`scripts/fig4/fig4_v3_camview.py`、`fig4_v3_panels.py`、`fig4_v3_layout.py`。
- 新 manifest：
  - `manifests/fig4_selection_outdoor_maxp90_inbox.csv`
  - `manifests/fig4_selection_indoor_maxp90_inbox.csv`
  - 由室内链按 v1 / v2 规则写出的 `fig4_selection_indoor.csv`、`fig4_selection_indoor_maxp90.csv`（首次生成）
- 草图：
  - `raw/fig4_v3_draft/fig4_future_observations.{pdf,png}`
  - `raw/fig4_v3_draft/source_manifest.csv`（24 行，逐面板上游与对齐守卫）
  - `raw/fig4_v3_draft/supp_scene_overview/<case>.{png,pdf}`
- 数据（`work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v3/`）：
  - `<case>.npz`：每个面板的全部数组，含 `cam_rgb`、`cam_rgb_at_rays`、`cam_zbuf`；
  - `camview/<case>.{npz,json}`；
  - `supp_overview/<case>.{npz,json,_qa.png}`；
  - `panels/<case>__{rgb,gt,hyp1..4}.{png,pdf}`。
- 未改动：v1 / v2 草图（md5 不变）、旧选例 CSV、STATUS.md、偏差日志。

---

## v4（2026-11-11 23:40，按用户 23:00 的要求；见 `01_GAP_ANALYSIS.md` 偏差日志 "Fig. 4 v4"）：手工排版素材

- **交付位置**：`experiments/cvpr_results/fig/fig4/fig4_v4_sources/{setA,setB}/`，附 `README.md`（中文：案例表、面板说明、校验、英文图注）和 `SHA256SUMS`。`fig4_v3_sources/` 没有改动。
- **新增面板**：
  - 当前视角真实 RGB（svc t 位姿，传感器相机）+ 当前真实深度（svc t zbuf；行色尺版与自身色尺版）；
  - 候选 RGB 上 UNKNOWN 射线染色（`#D55E00`，alpha 0.45，带 / 不带边界）；
  - 二值掩码（64 × 114 与 256 × 456）和已知射线占比。
  - GT 和假设面板与 v3 相同；色尺沿用 v3 规则。
- **选例**：`fig4_select.py` 新增 `--rule max_p90_inbox_mixed`（max_p90_inbox + 0.20 ≤ UNKNOWN ≤ 0.80）。
  - setA = v3 的 4 行，已知占比依次为 31.6 / 0 / 0 / 0 %。(b)(c)(d) 候选视角全部为 UNKNOWN，整幅染色。
  - setB：
    - 户外 Redeemer s3 t0（已知 31.6 %，flip 24.6 %，N = 35）、Colosseum s3 t0（46.4 %，16.2 %）；
    - 室内 oLBMNvg9in8 L0 S12 t40（73.2 %，26.4 %，N = 24）、QUCTc6BB5sX L1 S34 t40（62.1 %，24.1 %）。
    - 合格池 flip 中位数 4.6 % / 7.3 %。
  - 旧规则（median_p90、max_p90、max_p90_inbox，户外和室内）在 scratch 重跑，与已有 CSV 字节一致；已有 CSV 未被重写。
- **渲染**：`fig4_v4_render.py`（magician env）在 gpu114 物理 GPU 0 上运行，7 个状态各 7–18 s，峰值 ≤ 1.9 GB；没有用 gpu115 或 gpu114 的 GPU 1–3。
  - 当前视角检查（C1）：渲染深度 vs svc t zbuf，7/7 的 mask 一致率 1.0000、最大 \|Δz\| = 0、100 % 逐位相等。
  - 候选视角 A1–A4 与 v3 相同，全部逐位通过。
  - 重渲的 Redeemer 候选 RGB 与 v3 相差 7 个像素（光栅化中共面面片的次序），其余案例逐位相同。
- **已知射线（如实说明）**：
  - 4 个假设在已知射线上逐位相同，并等于部分地图的结论。
  - 已知表面射线与 GT 的差很小，中位数 3–4 mm（室内）/ 0.09 单位（户外）。
  - 已知为空的射线若真实表面在建模区域外，GT 有表面而假设是灰色：Colosseum 约 40 %（场景盒外的街道和建筑）；oLBMNvg9in8 L0 的 1,542 条全部（地面位于层盒底面下 0–3 cm）。README 已写明。
- **新脚本**：`scripts/fig4/fig4_v4_render.py`、`scripts/fig4/fig4_v4_sources.py`；导出重跑两次全部 710 个文件字节一致。
- **新 manifest**：`manifests/fig4_selection_{outdoor,indoor}_maxp90_inbox_mixed.csv`
- **渲染数据**：`work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v4/render/`

---

## final3 + outdoor candidates（2026-11-12 00:30，用户 00:15 的要求；只用 CPU，8 张 GPU 都在跑 Table 4 训练）

**final3（用户选定 3 行）**
- 3 行依次为：Bannerman s3 t0（setA b，已知 0 %）、Colosseum s3 t0（setB b，已知 46 %）、QUCTc6BB5sX L1 S34 t40（setB d，已知 62 %）。
- 输出到 `fig/fig4/fig4_v4_sources/final3/`：
  - 7 列草图，7.0 × 2.62 in；
  - 加可选 "Hypothesis disagreement" 列的版本，以及该列的单面板；
  - `cases.csv`。
- 全部由已有 npz 重画，没有重新计算；重跑后字节一致。
- disagreement 列的着色比例等于 flip（脚本内断言）。

**outdoor candidates**
- 规则在看面板前已写入偏差日志：69 个合格状态按 flip_share_all_rays 降序，排除已展示的 3 个，每个 (scene, start) 最多 1 个，取前 10。
- 池中位数：全部射线 2.3 %，UNKNOWN 射线 4.4 %。
- 前 10 名（全部射线 / UNKNOWN 射线 flip）：
  1. bannerman s0 t10：21.9 / 21.9 %
  2. colosseum s1 t0：16.6 / 16.6 %
  3. colosseum s0 t0：15.4 / 22.1 %（已知 30 %）
  4. pantheon s1 t0：14.9 / 14.9 %
  5. bannerman s2 t0：14.4 / 14.4 %
  6. alhambra s0 t10：14.2 / 14.2 %
  7. alhambra s4 t0：11.1 / 11.1 %
  8. neuschwanstein s0 t0：9.9 / 9.9 %
  9. neuschwanstein s1 t0：9.5 / 9.5 %
  10. pantheon s4 t0：9.1 / 9.1 %
- 除 #3 外，候选视图都是 100 % UNKNOWN。#3、#4 的样本彼此差异大，但都没有预测到 GT 中的近处结构。
- 候选表只含 CPU 可画的列；Current view depth 取自状态 npz 的 cur_zbuf，已逐位核对等于 svc t。用户选定的行等 GPU 空闲后再渲染 RGB。
- 新脚本：`scripts/fig4/fig4_v4_final3.py`、`scripts/fig4/fig4_v4_outdoor_candidates.py`。README 和 SHA256SUMS 已更新；`fig4_v3_sources` 校验未变。
