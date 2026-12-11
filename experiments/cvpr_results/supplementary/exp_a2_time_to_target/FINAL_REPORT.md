# A2：Time to 80% coverage 补全 5 个起点：最终报告（2026-11-20）

## 1. 做了什么
- **原来的局限：** 主文 Table 2（v3）的"达到 80% 覆盖所需计算时间"每个场景只计时了起点 0 这一条。
- **做法：** 按 EXP8-R2 的冻结计时协议，在 Macarons++ 14 个场景 × 5 个起点上重新计时。Seen2Map（OURS-K4D2 = V3-T0 + D1）和 MAGICIAN（MAG-B，官方 beam 10 × 10）各自重放自己的 Table 1 轨迹，共 140 条。
  - 起点 0 也在新节点上重测，让 5 个起点出自同一节点、同一批次。R2 的旧数据只用来核对复现性。
- **预先定好（用户 2026-11-19）：**
  - 主文 Table 2 换成 5 个起点的版本，不论结果如何；
  - 阈值仍是 80%，即 R2 预先登记的主阈值。

## 2. 设置
- **硬件与协议：** gpu118，每张 L40S 同一时刻只跑 1 个规划器进程，节点上没有其他闭环任务。每次开跑前都记录该 GPU 上的进程数（全部为 0）和节点负载。线程设置与 R2 相同，用默认线程，不加线程上限。
- **驱动：** 冻结的 EXP8 `eff_replay.py`，通过 R2 的 `r2_replay_out.py` 调用。A2 只把认领目录换到 `work_dirs/cvpr_results/supplementary/a2_time/claims_run`。R2 目录里 11-11 的 PAUSE 标记原样保留，A2 不受它影响。
- **有效性：** 140 / 140 条重放的每一步动作都与闭环记录相同（picks_equal 100 / 100），没有无效数据。
- **运行时间：** 2026-11-19 20:29:56 – 2026-11-20 01:36:10，约 5.1 小时，4 张卡。
- **定义：** 计算时间 = 每步在线计算时间 cycle_t 的累加，直到官方覆盖率 ≥ 0.8；没达到的按整条预算计入（censored）。对所有 episode 取中位数。配对差只在两种方法都达到 80% 的 episode 上计算，按 episode bootstrap（10,000 次，seed 0）。

## 3. 结果

| 组 | 方法 | 达到 80% | 中位步数 | 中位计算时间（s，含 censored） | 只看已达到的（s） |
|---|---|---|---|---|---|
| **Unseen-6**（主表，30 对） | MAGICIAN | 27 / 30 | 47.5 | 287 | 270 |
| | **Seen2Map** | 28 / 30 | 26.5 | **122（快 2.35×）** | 120 |
| All-14（补充材料，70 对） | MAGICIAN | 66 / 70 | 40 | 241 | 222 |
| | **Seen2Map** | 64 / 70 | 32.5 | **129（快 1.87×）** | 123 |

**配对差（Seen2Map − MAGICIAN）：**
- Unseen-6：两者都达到的 27 对，−141.7 s [−186.7, −101.6]，Seen2Map 更快 25 / 27。
- All-14：两者都达到的 63 对，−104.2 s [−127.3, −82.2]，更快 59 / 63。

**主文 Table 2 v4（Unseen-6）：**

| | 规划时间（s） | 单步总时间（s） | 视角数 | 达到 80%（s） |
|---|---|---|---|---|
| MAGICIAN | 5.64 | 5.95 | 599 | 287 |
| Seen2Map | 3.37 | 3.73 | 38 | 122 |

- 前三列与 v3 相同（R2 起点 0，两种规划器在相同状态上运行）。
- v3 只用起点 0：283 → 119 s（2.4×）。5 个起点后为 287 → 122 s（2.35×），结论不变。

**没有达到 80% 的 episode：**
- **两种方法都没达到：** neuschwanstein s2 / s4（起点在网格内）、pantheon s2。
- **只有 MAGICIAN 没达到：** sestino s3。
- **只有 Seen2Map 没达到：** colosseum s1、s2、s4。就是 A1 / A3 里的平台期 episode，D-v2 能消除。

**复现性：** 起点 0 在新节点上的总计算时间，与 R2 相比中位相对差为 −0.2%（Ours）和 +0.3%（MAGICIAN），范围 −1.4% 到 +4.1%（14 个场景）。新旧两次计时可以直接比较。

**每步中位时间（各自轨迹，t = 10..99）：**
- Unseen-6：规划 3.29 s vs 6.18 s，单步总时间 3.67 s vs 6.42 s。
- All-14：3.21 s vs 6.06 s，3.59 s vs 6.33 s。
- 只作补充；主表的每步列仍用 R2 在相同状态上的数字。

## 4. 对照预先定好的判读
- 主文 Table 2 已换成 v4：`fig/table2/table2_v4.tex`，caption 写明是 30 个 episode 的中位数、各自达到 80% 的条数，以及配对更快的比例。
- 补充材料 Table S8 用 `table2_v4_all14.*` 和本报告第 3 节。
- 阈值没有改动。

## 5. 文件
- **原始计时：** `work_dirs/cvpr_results/supplementary/a2_time/runs/{OURS-K4D2,MAG-B}/<src>_<scene>_s<k>/`（steps.jsonl、summary.json、规划器日志）。
- **预热：** `a2_time/warmup_gpu118_g*`，不计入统计。
- **结果表：** `results/a2_per_episode.csv`、`a2_summary.csv`、`a2_per_step.csv`、`a2_repro_start0_vs_r2.csv`（脚本 `scripts/analyze_a2.py`）。
- **Table 2 v4：** `fig/table2/table2_v4{,_all14}.{tex,csv}`、`table2_v4_per_episode.csv`、`README_v4.md`（脚本 `fig/scripts/make_table2_v4.py`）。v3 的文件没有改动。

## 6. 下一步
- 补充材料 Fig. S9：coverage vs compute 曲线，5 个起点，只需 CPU。
