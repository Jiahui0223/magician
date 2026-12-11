# 补充材料 Fig. 2：未见场景的覆盖曲线（2026-11-20）

生成脚本：`make_fig2.py`（CPU，数据来自已校验的运行记录，与 Table 1 v4、Table S2 / S3 是同一批数字）。`fig2_v1.{png,pdf}`：宽 7.0 in，压缩版（用户认为太挤）。**定稿 `fig2_v2.{png,pdf}`**（用户 2026-11-20）：11.0 × 7.9 in，密度同之前的 `fig_s2_curves`；每个面板都标横轴刻度和 "step"；纵轴 0.0–1.0 每 0.2 一格；横轴室外每 20 步、室内每 30 步一格。

- **(a) 室外：** Macarons++ 的 6 个未见场景（Unseen-6），100 步，5 个官方起点的平均，官方覆盖率；6 种方法。
- **(b) 室内：** MP3D HO-12 的 12 层（房屋从未用于训练或 checkpoint 选择），150 步，每层 2 个起点的平均，C_obs；5 种方法（MACARONS 没有室内版本）。
- **方法与配色：** 同 Fig. 1，另加 FisherRF (Full)（粉色点划线）和 Random Walk（浅灰点线）。
- **面板标题缩写：** 室内面板标题是房屋编号前 5 位 + 楼层号：

  - `2azQ1 L0` = `2azQ1b91cZZ_L0`
  - `2azQ1 L1` = `2azQ1b91cZZ_L1`
  - `QUCTc L0` = `QUCTc6BB5sX_L0`
  - `QUCTc L1` = `QUCTc6BB5sX_L1`
  - `TbHJr L0` = `TbHJrupSAjP_L0`
  - `TbHJr L1` = `TbHJrupSAjP_L1`
  - `TbHJr L2` = `TbHJrupSAjP_L2`
  - `Z6MFQ L0` = `Z6MFQCViBuw_L0`
  - `oLBMN L0` = `oLBMNvg9in8_L0`
  - `oLBMN L1` = `oLBMNvg9in8_L1`
  - `oLBMN L2` = `oLBMNvg9in8_L2`
  - `oLBMN L3` = `oLBMNvg9in8_L3`

**caption 草稿：** Coverage over time on every unseen evaluation unit. (a) The six Macarons++ scenes that no method was trained on (mean of the 5 official starts). (b) The twelve MP3D floors of the five held-out houses (mean of 2 starts). MACARONS has no indoor runner.

## v3（用户 2026-11-23，当前版本）

`make_fig2_v3.py` → `fig2_v3.{png,pdf}`：与 v2 完全相同，只改了室内面板标题。
- 标题统一由 `scripts/supp_data.mp3d_label` 生成，缩写规则不变（扫描编码前 5 位 + 层号）。
- 正文 Fig. 3 展示过的楼层加上正文里的名字，即 **`oLBMN L2 (Scene 1)`**。
- 正文的 Scene 2（`8194n L0`）属于 VALSEL 房屋，不在 HO-12 里，所以本图没有它；它出现在 Table S3。
- `values.csv` 逐字节不变；v1 没有重写。
