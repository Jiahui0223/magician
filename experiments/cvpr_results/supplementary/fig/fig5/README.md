# 补充材料 Fig. 5：规划深度（2026-11-21 / 22）

数据：`../../exp_d_depth_gt/results/summary.csv`，由 `analyze_dgt.py` 按预先声明的分析生成（Unseen-6 × 5 起点，场景等权均值，95 % 场景 bootstrap CI）。完整结果与配对检验见 `../../exp_d_depth_gt/FINAL_REPORT.md`。

- **v1**（`make_fig5_depth.py` → `fig5_v1`）：三格（AUC@20 / AUC@100 / Final 对规划深度 1–5）+ 真实深度上限（绿色，只有深度 1 / 2）。
- **v3**（`make_fig5_depth_v3.py` → `fig5_v3`，用户 2026-11-22，当前版本）：去掉绿色的真实深度点。
  - **去掉的原因**：只测了深度 1 / 2，放在"深度 1–5"的图里显得不完整，而且它回答的是另一个问题（预测还差多少）。
  - **保留的内容**：深度 1–5 曲线（橙色），Seen2Map 用纯橙色五角星，MAGICIAN 用灰色虚线，图例写作 "Ours, planning depth 1–5"。
  - **GT 上限结果**：仍保留在 FINAL_REPORT 里，是否另做 2×2 小表待定。
- **编号**：没有 v2，按用户要求直接命名为 v3。
