# 补充材料表 S1–S10（生成：`../scripts/make_supp_tables.py`，勿手改）

- **S1** `table_s1_all_units.*`：全部单元的主表，室外 All-15（含 St. Sofia）、室内 ALL-22，列同 Table 1 v4。
- **S2** `table_s2_per_scene_macaronspp.*`：Macarons++ 15 个场景 × 6 种方法 × AUC@20 / AUC@100 / Final，按"都未见 | 只有 MAGICIAN 见过 | 两者都训练过"分组。
- **S3** `table_s3_per_level_mp3d.*`：MP3D 22 层 × 5 种方法（MACARONS 没有室内运行器）× AUC@20 / AUC@150 / Final，上面 HO-12、下面 VALSEL-10。
- **S5** `table_s5_splits.*`：各划分上 Ours 与 MAGICIAN 的均值、配对差 [95% CI]、胜 / 负（室外 7 组、室内 3 组）。
- **S6** `table_s6_baseline_reproduction.*`：MAGICIAN 论文报告值 vs 我们的重新评测，14 场景和 15 场景（含 St. Sofia）各一组。
- **S7** `table_s7_extended_ablations.*`：主文表 3–5 之外的消融：K = 8、交叉注意力 T1、每步刷新潜变量 LR1、D-v2、按分歧探索 U2，Unseen-6 和 All-14。
- **S8** `table_s8_efficiency.*`：All-14 效率细节：每步时间、视角数、达到 80% 的时间 / 条数 / 步数（A2，5 个起点）、单视角延迟、显存。
- **S10** `table_s10_seed_robustness.*`：三个采样种子（rep 0 = 主文）的组均值、均值 ± SD，以及每个 rep 相对 MAGICIAN 的配对差 [95% CI]。

- S4（UAVScenes）沿用 `../table_uav/`；S9（超参数）见 `table_s9_hyperparameters.md`（手写，依据 V3-T0 + D1 的配置文件）。
- 所有 `.tex` 只需 booktabs；caption 里的 "Sec.~X" 在定稿时改成补充材料的实际章节号。
