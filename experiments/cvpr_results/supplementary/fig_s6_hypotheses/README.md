# Fig. S6：更多多假设深度预测（Fig. 4 风格，2026-11-20）

方法记录 V3-T0-D1（模型 V3-T0，`work_dirs/exp6_v3/task0_vae/checkpoints/final.pt`，sha256 7ed0ddd7…）。

**没有新推理**：深度和 4 个生成都来自已有的状态文件，即 fig4_scan.py / fig4_indoor_replay.py 的输出（只取执行的下一视角，K = 4）。

## 文件

| 文件 | 内容 |
|---|---|
| `fig_s6a_typical.{pdf,png}` | **典型例**，6.875 × 7.95 in，300 dpi，共 8 行：6 个未见户外场景各 1 行，加 2 个 MP3D HO-12 楼层 |
| `fig_s6b_failure.{pdf,png}` | **失败例（虚假表面）**，6.875 × 2.14 in，2 行 |
| `SELECTION_RULE.md` | 选例规则。**在计算排名、看图之前写好**；末尾附偏差记录 |
| `selection.csv` | 两个池共 240 个状态（户外 180 + 室内 60）的全部指标、合格性和排名；`role` 列标出入选者 |
| `scripts/fig_s6.py` | 三个阶段：`select`（CPU，seen2scene env）→ `render`（GPU，magician env）→ `sheet`（CPU） |
| `work_dirs/cvpr_results/supplementary/fig_s6/` | 中间文件：`picks.json`、`render_sources.json`（每个状态的彩色图来源）、`zoom_windows.csv`（放大窗口统计）、`render/`（新渲染的 6 个状态与守卫记录）、`render.log` |

版式、配色、图例与主文 Fig. 4（`fig4_v7_final`，v5-3b）相同。列依次为：

- Current view、Candidate view；
- GT surface depth；
- Generated 1–4；
- Surface-hit variation（即"spread"列）。

## 规则（详见 SELECTION_RULE.md）

- **池与合格条件**：与主文 Fig. 4 相同（max_p90_inbox）。
- **硬排除**：
  - 起点在网格内的起点：neuschwanstein s2 / s4、alhambra s2；
  - 主文 Fig. 4 已用的状态：neuschwanstein s3 t0、MP3D QUCTc6BB5sX L1 S34 t40。
- **典型例**：
  - 每个未见场景内，只看有 v6 有效放大窗口的状态（窗口内真实表面 ≥ 30%）。
  - 按 flip share 升序排列（flip share = 未知射线上 4 个生成"命中 / 不命中"不一致的比例），取最近秩 ceil(0.5 N)，即中位数。
- **失败例**：
  - 管线原来没有现成指标，新定义 phantom_area = (1/K) Σ_k #{未知射线 ∧ 生成 k 命中 ∧ GT 在量程内无表面} / 7296，即生成画出了表面、GT 却是灰色的面积占比。
  - F1 取全池最大；F2 取另一场景中的最大。
  - 放大窗口取虚假射线最多的窗口。
- **室内**：在 HO-12 全池上取中位数为 I1，再取离中位数最近、且楼层不同的状态为 I2。

## 入选状态

| 角色 | 状态 | 指标 | 窗口 |
|---|---|---|---|
| 典型 | Alhambra s3 t20 | flip 0.034，秩 7/13 | v6，不一致射线 33 |
| 典型 | Neuschwanstein s3 t20 | flip 0.036，秩 4/7 | v6，12 |
| 典型 | Eiffel Tower s0 t0 | flip 0.047，秩 3/5 | v6，295 |
| 典型 | Manhattan Bridge s2 t10 | flip 0.054，秩 12/23 | v6，51 |
| 典型 | Barts s0 t0 | flip 0.017，秩 4/8 | v6，89 |
| 典型 | Sestino Museum s3 t0 | flip 0.063，秩 8/16 | v6，406 |
| 室内 I1 | MP3D QUCTc6BB5sX L0 S31 t20 | flip 0.068，秩 20/40 | v6，317 |
| 室内 I2 | MP3D 2azQ1b91cZZ L1 S53 t20 | flip 0.067，秩 19/40 | v6，20 |
| 失败 F1 | Manhattan Bridge s4 t10 | phantom_area 0.140，秩 1/69 | 虚假射线-样本 1722 |
| 失败 F2 | Neuschwanstein s0 t0 | phantom_area 0.047，秩 6/69（第 1–5 名都是 Bridge） | 1009 |

池的规模：

- 户外 180 个状态：合格 76 个，可选典型 72 个，失败池 69 个。
- 室内 60 个状态：合格 41 个，可选 40 个。

## 校验

- 合格判定、v6 窗口和得分都由脚本断言，与 `fig4_v7/ranking_v7.csv` 和 `manifests/fig4_selection_indoor_maxp90_inbox.csv` 逐条一致。
- 彩色图：
  - 4 个状态直接复用 `fig4_v7/render/` 的已有渲染（只读）：bridge s4 t10、eiffel s0 t0、neuschwanstein s0 t0 / s3 t20。
  - 其余 6 个用 `fig4_v4_render.run_case`（未改动）在 GPU 2 上新渲染。
  - 新渲染全部通过 C1 / A1–A4 守卫：掩码一致率 1.0，深度逐位相同，A4 ≤ 2.6e-5。

## 如实说明

- **典型例按规则选，不按好看选。**
  - Eiffel s0 t0 是 t0 起点，当前视角几乎全是天空。
  - Neuschwanstein s3 t20 的放大窗里只有 17% 是未知射线，分歧很少。这正是后期状态的典型情况。
- **F2 的性质与 F1 不同。**
  - F1（Bridge）：虚假射线 100% 落在天空，模型把细缆绳之间的空隙补成了整片面。
  - F2（Neuschwanstein s0 t0）：放大窗内 99% 的虚假射线对应的是量程（70 单位）以外的真实地形（候选 RGB 里能看到树），生成把它放在约 30 单位处。
  - 两者都符合冻结的定义，因为 GT 在量程内无表面。但 F2 应写成"预测的表面太近"，不能写成"天空里凭空出现表面"。
  - 敏感性检查（未使用）：只把"完全无网格命中"算作 GT 无表面时，F1 不变，F2 会换成 Alhambra s0 t10。
- 放大框沿用主文的黑边白芯样式，没有另加红色标记。试过在 GT 放大图上用纯红勾出虚假区域，但在 Bridge 上只会描出每根缆绳，徒增杂乱，所以去掉了。
- 与主文 Fig. 4 的差别只在版式：
  - 色尺刻度改为自适应间隔（主文固定 20，Barts 只剩 1 个刻度）；
  - 行距 0.085 in（相邻色尺的端点刻度原来会重叠）；
  - 行标签两行；
  - MP3D 标签字号 6 pt，以放进行高。
- **渲染器路径问题。** 11-18 清理后，`fig4_v2_scene.py` 引用的 `fig/fig2/scripts/s1_scene_thumbs.py` 已移到 `work_dirs/archive/cvpr_results_cleanup_20261118/files/fig/fig2/scripts/`，所以 Fig. 4 的渲染器在原位置已不能直接运行。本脚本的 `render` 阶段通过 sys.path 指向归档副本（只读），原文件都没有改动。

## 建议图注（英文）

> **Figure S6. More multi-hypothesis future observations of Seen2Map** (same layout and colours as Fig. 4).
>
> **(a) Typical states.** For each of the six unseen outdoor scenes, and for two MP3D HO-12 floors, we show the planner state with the *median* hit / no-hit disagreement among the four generations. States are chosen by this rule, not by appearance.
>
> **(b) Failure cases.** The two states (from different scenes) with the largest phantom-surface area, i.e. the share of rays on which a generation predicts a surface while the real view has none within the sensor range.
> - *Manhattan Bridge:* the thin suspension cables are filled in as a solid sheet.
> - *Neuschwanstein:* the empty rays are terrain beyond the 70-unit sensor range, which the generations place at about 30 units.
>
> **Zoom windows.** In (a), each box marks the 1/3 × 1/3 window with the most disagreeing unknown rays among windows with ≥ 30 % real surface. In (b), it marks the window with the most phantom rays.
>
> **Surface-hit variation:** white = known rays; light orange = unknown rays on which all four generations agree; pink to dark magenta = 1, 2 or 3 of the 4 generations predict a hit.
>
> Outdoor depth is in Macarons++ scene units, indoor depth in metres.

## 复现

```bash
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; S2E=/bsuscratch/jiahuizhang/envs/seen2scene; cd $R
ENV="OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 LD_PRELOAD=$S2E/lib/libtbb.so LD_LIBRARY_PATH=$S2E/lib PYTHONPATH=$R"
env CUDA_VISIBLE_DEVICES="" $ENV $S2E/bin/python -I -B experiments/cvpr_results/supplementary/fig_s6_hypotheses/scripts/fig_s6.py select
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 /bsuscratch/jiahuizhang/envs/magician/bin/python -I -B \
    experiments/cvpr_results/supplementary/fig_s6_hypotheses/scripts/fig_s6.py render
env CUDA_VISIBLE_DEVICES="" $ENV $S2E/bin/python -I -B experiments/cvpr_results/supplementary/fig_s6_hypotheses/scripts/fig_s6.py sheet
```
