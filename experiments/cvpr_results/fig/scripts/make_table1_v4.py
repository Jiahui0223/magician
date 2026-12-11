"""CVPR Table 1 v4 (user request 2026-11-16): the paper's main Table 1 on the evaluation units that NO compared method was trained on,
with every method of the current paper Table 1 (Random Walk†, SCONE, MACARONS†, FisherRF (Full) f1c4, MAGICIAN, Seen2Map).

  table1_v4.*      MAIN table (label tab:main): outdoor Unseen-6 (alhambra, neuschwanstein, eiffel, bridge, barts, sestino_museum
                   x 5 official starts, 100 steps) | indoor HO-12 (12 MP3D val floors of the 5 houses never used for training or
                   checkpoint selection x 2 starts, 150 steps). Definitions and evidence: make_table1_1.py docstring, supplementary/table1_1/README.md.
  table1_v4_all.*  the same table on ALL units (outdoor All-14, indoor ALL-22) for the supplementary material (label tab:main_all);
                   asserted to equal the user's paper Table 1 (fig/table1/table1_paper_20261116.tex) cell by cell, bold and underline included.
Episodes, loaders, metrics, bold / underline rule and bootstrap are those of make_table1_1.py (no new runs, nothing typed by hand).
Outputs fig/table1/: table1_v4{,_all}.{tex,pdf,png,csv}, table1_v4_long.csv, table1_v4_paired.csv, table1_v4_check.csv, README.md
(the v3 README is archived in fig/table1/archive/20261116/). Older files (table1_v3.*, table1_v2.*, table1.*) are kept unchanged.
Usage: python make_table1_v4.py (seen2scene env, CPU, ~1 min); run_all.sh calls it after make_table1_v3.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cvpr_lib as L  # noqa: E402
import make_table1_1 as T  # noqa: E402

OUT = os.path.join(L.FIG, "table1")
lab = T.lab
CAP_MAIN = (r"\textbf{Quantitative comparison on indoor and outdoor scenes unseen during training.} We report the area under the coverage "
            r"curve (AUC) and surface coverage at different exploration steps. Outdoor evaluation uses 100 steps on the six Macarons++ scenes "
            r"used to train neither our model nor the MACARONS occupancy model adopted by MAGICIAN (Alhambra, Neuschwanstein, Eiffel Tower, "
            r"Bridge, Barts, Sestino Museum), with five official initial viewpoints each; indoor evaluation uses 150 steps on the 12 MP3D "
            r"validation floors never used for training or checkpoint selection, with two initial viewpoints each. Results on all 14 "
            r"Macarons++ scenes and 22 MP3D floors are in the supplementary material. Higher is better; bold and underlined values indicate "
            r"the best and second-best results, respectively. $^\dagger$Adapted under the same frozen protocol.")
CAP_ALL = (r"\textbf{Quantitative comparison on all evaluation scenes.} Outdoor: all 14 Macarons++ scenes of MAGICIAN's released test "
           r"configuration, five official initial viewpoints each, 100 steps; these include our six training scenes and the eight scenes used "
           r"to train the MACARONS occupancy model adopted by MAGICIAN. Indoor: all 22 MP3D validation floors, two initial viewpoints each, "
           r"150 steps; ten of them come from six houses whose validation loss was monitored during training (the checkpoint is the fixed "
           r"final step). Higher is better; bold and underlined values indicate the best and second-best results, respectively. "
           r"$^\dagger$Adapted under the same frozen protocol.")


def wide(To, Ti):
    return [[T.PLAIN[m]] + [f"{To[m][lab(k)]:.3f}" for k in T.OUT_K] + ([f"{Ti[m][lab(k)]:.3f}" for k in T.IN_K] if m in Ti else ["–"] * 6)
            for m in T.ROWS]


def main():
    os.makedirs(OUT, exist_ok=True)
    cu_o, cu_i, split = T.load()
    all14 = list(L.SCENE_ORDER)
    unseen6 = [s for s in all14 if s not in T.MAG_TRAIN]
    lv_all = sorted({k[0] for k in cu_i["OURS"]})
    ho12 = [lv for lv in lv_all if split[lv] == "HO"]
    assert (len(unseen6), len(lv_all), len(ho12)) == (6, 22, 12)
    for m, eps in cu_o.items():
        assert len(eps) == 70, m
    for m, eps in cu_i.items():
        assert len(eps) == 44, m
    un_o, un_i = T.unit_curves(cu_o, all14), T.unit_curves(cu_i, lv_all)
    To, Ti = T.table(un_o, unseen6, T.OUT_K), T.table(un_i, ho12, T.IN_K)
    Toa, Tia = T.table(un_o, all14, T.OUT_K), T.table(un_i, lv_all, T.IN_K)

    # all-unit version == the user's paper Table 1 (values, bold, underline)
    ref = T.parse_t1(T.T1_TEX)
    mo, mi = T.marks(Toa, T.OUT_K), T.marks(Tia, T.IN_K)
    chk, bad = [], 0
    for m in T.ROWS:
        for j in range(12):
            ds, Tx, k, mk, h = (("outdoor", Toa, T.OUT_K[j], mo, T.HDR_OUT[j]) if j < 6 else ("indoor", Tia, T.IN_K[j - 6], mi, T.HDR_IN[j - 6]))
            v_ref, mk_ref = ref[m][j]
            v = Tx[m][lab(k)] if m in Tx else None
            mk_v = mk.get((m, lab(k)), "") if m in Tx else ""
            ok = ((v is None and v_ref is None) or (v is not None and v_ref is not None and abs(round(v, 3) - v_ref) < 1e-9)) and mk_v == mk_ref
            bad += not ok
            chk.append([ds, T.PLAIN[m], h, "" if v_ref is None else f"{v_ref:.3f}", mk_ref, "" if v is None else f"{v:.5f}", mk_v, "OK" if ok else "MISMATCH"])
    L.write_csv(os.path.join(OUT, "table1_v4_check.csv"), ["block", "method", "metric", "paper_table1", "paper_mark", "recomputed", "recomputed_mark", "status"], chk)
    assert bad == 0, "table1_v4_all differs from the user's paper Table 1 (table1_v4_check.csv)"
    print(f"table1_v4_all == paper Table 1: {len(chk)}/{len(chk)} cells")

    T.write_tex(os.path.join(OUT, "table1_v4.tex"), To, Ti, CAP_MAIN, "tab:main")
    T.write_tex(os.path.join(OUT, "table1_v4_all.tex"), Toa, Tia, CAP_ALL, "tab:main_all", blk="")
    for p, v in ((os.path.join(OUT, "table1_v4.tex"), "Table 1 v4 (main, unseen scenes only)"),
                 (os.path.join(OUT, "table1_v4_all.tex"), "Table 1 v4-all (supplementary, all scenes)")):
        s = open(p).read().replace("% Table 1.1: Table 1 restricted to evaluation units unseen in training (generated by experiments/cvpr_results/fig/scripts/make_table1_1.py;",
                                   f"% {v}: generated by experiments/cvpr_results/fig/scripts/make_table1_v4.py (via make_table1_1.py helpers);")
        open(p, "w").write(s.replace("% do not edit by hand). Same layout as fig/table1/table1_paper_20261116.tex.",
                                     "% do not edit by hand. Same layout as fig/table1/table1_paper_20261116.tex."))
    note_u = ("Outdoor: alhambra, neuschwanstein, eiffel, bridge, barts, sestino_museum x 5 official starts (unseen by our model and by the "
              "MACARONS weights used by MAGICIAN / MACARONS). Indoor: 12 MP3D val floors of 5 houses never used for training or checkpoint "
              "selection x 2 starts. Scene / floor-equal means. Bold = best, underline = second best. † adapted under the same frozen protocol; "
              "– MACARONS not run on MP3D.")
    note_a = ("Outdoor: all 14 Macarons++ scenes x 5 official starts. Indoor: all 22 MP3D val floors x 2 starts. Identical to the paper "
              "Table 1 of 2026-11-16 (checked cell by cell). Bold = best, underline = second best. † adapted under the same frozen protocol.")
    T.render(os.path.join(OUT, "table1_v4"), To, Ti, "Table 1 (v4) — scenes unseen during training", [note_u])
    T.render(os.path.join(OUT, "table1_v4_all"), Toa, Tia, "Table 1 (v4-all, supplementary) — all evaluation scenes", [note_a], blk="")
    head = ["method"] + [f"outdoor_{h}" for h in T.HDR_OUT] + [f"indoor_{h}" for h in T.HDR_IN]
    L.write_csv(os.path.join(OUT, "table1_v4.csv"), head, wide(To, Ti))
    L.write_csv(os.path.join(OUT, "table1_v4_all.csv"), head, wide(Toa, Tia))
    long = []
    for tab, units_o, units_i, To_, Ti_ in (("v4 (unseen)", "Unseen-6", "HO-12", To, Ti), ("v4-all", "All-14", "ALL-22", Toa, Tia)):
        for m in T.ROWS:
            long += [[tab, "outdoor", units_o, T.PLAIN[m], h, f"{To_[m][lab(k)]:.6f}"] for h, k in zip(T.HDR_OUT, T.OUT_K)]
            if m in Ti_:
                long += [[tab, "indoor", units_i, T.PLAIN[m], h, f"{Ti_[m][lab(k)]:.6f}"] for h, k in zip(T.HDR_IN, T.IN_K)]
    L.write_csv(os.path.join(OUT, "table1_v4_long.csv"), ["table", "dataset", "units", "method", "metric", "value"], long)
    pr = (T.paired(un_o, unseen6, T.OUT_K, T.HDR_OUT, "outdoor", "Unseen-6") + T.paired(un_i, ho12, T.IN_K, T.HDR_IN, "indoor", "HO-12")
          + T.paired(un_o, all14, T.OUT_K, T.HDR_OUT, "outdoor", "All-14") + T.paired(un_i, lv_all, T.IN_K, T.HDR_IN, "indoor", "ALL-22"))
    L.write_csv(os.path.join(OUT, "table1_v4_paired.csv"), ["dataset", "group", "comparison", "metric", "mean", "ci95_lo", "ci95_hi",
                                                           "ours_higher/lower/n", "ci_excludes_0"], pr)
    readme(To, Ti, Toa, Tia, pr, len(chk))
    print(open(os.path.join(OUT, "table1_v4.csv")).read())


def readme(To, Ti, Toa, Tia, pr, nchk):
    P = {(r[1], r[2], r[3]): r for r in pr}

    def md_table(To_, Ti_):
        mo, mi = T.marks(To_, T.OUT_K), T.marks(Ti_, T.IN_K)
        s = "| 方法 | " + " | ".join(f"室外 {h}" for h in T.HDR_OUT) + " | " + " | ".join(f"室内 {h}" for h in T.HDR_IN) + " |\n"
        s += "|---|" + "---|" * 12 + "\n"
        for m in T.ROWS:
            cells = []
            for Tx, keys, mk in ((To_, T.OUT_K, mo), (Ti_, T.IN_K, mi)):
                for k in keys:
                    if m not in Tx:
                        cells.append("–")
                        continue
                    x, f = f"{Tx[m][lab(k)]:.3f}", mk.get((m, lab(k)), "")
                    cells.append(f"**{x}**" if f == "b" else f"<u>{x}</u>" if f == "u" else x)
            s += f"| {'**' + T.PLAIN[m] + '**' if m == 'OURS' else T.PLAIN[m]} | " + " | ".join(cells) + " |\n"
        return s

    def d(g, h):
        r = P[(g, "Ours - MAGICIAN", h)]
        w = r[7].split("/")
        return f"{float(r[4]):+.3f} [{float(r[5]):+.3f}, {float(r[6]):+.3f}]{'' if r[8] == 'yes' else ' ⚠ 不显著'}（{w[0]} 胜 {w[1]} 负）"

    md = f"""# Table 1（v4：只用训练中没见过的场景）

由 `scripts/make_table1_v4.py` 生成，勿手改（2026-11-16，用户要求：主表只用 unseen 场景）。数值全部由 episode 记录现算，没有手填或论文报告值；不跑新实验，episode 与 Table 1 v3 / 用户论文版 Table 1 完全相同，只改参与平均的场景 / 楼层。

## 当前论文用 Table 1 = `table1_v4.*`（label `tab:main`）

- **室外 Unseen-6**（100 步）：alhambra、neuschwanstein、eiffel、bridge、barts、sestino_museum，每个 5 个官方起点。14 个评估场景去掉 MAGICIAN / MACARONS 所用权重的 8 个训练场景；我们的 6 个训练场景包含在这 8 个里，所以这 6 个对所有方法都没见过。与 Fig. 3 的场景相同。
- **室内 HO-12**（150 步）：MP3D 官方 val 中 5 个房屋的 12 层，每层 2 个起点；从未用于训练或 checkpoint 选择。没有任何基线在 MP3D 上训练过。
- 方法与用户论文版 Table 1 相同：Random Walk†、SCONE、MACARONS†、FisherRF (Full)（f1c4，最新版本）、MAGICIAN、Seen2Map。

{md_table(To, Ti)}
加粗 = 最好，下划线 = 第二（三位小数比较，并列共享）。† = 在同一冻结协议下由我们的运行器运行；– = MACARONS 没有在 MP3D 上运行。

Ours − MAGICIAN（场景 / 楼层配对 bootstrap 10,000 次，seed 0）：
- 室外 Unseen-6：AUC@20 {d('Unseen-6', 'AUC@20')}；AUC@100 {d('Unseen-6', 'AUC@100')}；Final@100 {d('Unseen-6', 'Final@100')}
- 室内 HO-12：AUC@20 {d('HO-12', 'AUC@20')}；AUC@150 {d('HO-12', 'AUC@150')}；Final@150 {d('HO-12', 'Final@150')}

## 补充材料用 = `table1_v4_all.*`（label `tab:main_all`）

全部 14 个室外场景和 22 个室内楼层，方法同上。与用户 2026-11-16 给出的论文版 Table 1（`table1_paper_20261116.tex`）逐格一致：{nchk}/{nchk}（数值、加粗、下划线，`table1_v4_check.csv`）。

{md_table(Toa, Tia)}
Ours − MAGICIAN：室外 All-14 AUC@100 {d('All-14', 'AUC@100')}，Final@100 {d('All-14', 'Final@100')}；室内 ALL-22 AUC@150 {d('ALL-22', 'AUC@150')}，Final@150 {d('ALL-22', 'Final@150')}。

## 写论文时要注意

- 正文要说明主表只用 unseen 场景、全量结果在补充材料（caption 已写）；Datasets 段要相应改写。
- 室外 Final 相对 MAGICIAN 不显著，只能写“相当或略高”；室内 HO-12 的 AUC@20 相对 SCONE 也不显著（`table1_v4_paired.csv`）。
- Unseen-6 只有 6 个场景，区间较宽；eiffel、barts、sestino 属于我们的 Dev-5（开发 D1 规划器，无训练数据），需在补充材料披露。去掉这 3 个后的 Strict-3 结果、各子集对比、逐场景数值和完整中文分析见 `supplementary/table1_1/README.md`。
- Table 2（效率）和 Table 3（消融）目前仍按 All-14 计算，需要在文中说明或改成同一子集。

## 文件

| 文件 | 内容 |
|---|---|
| `table1_v4.tex` / `.pdf` / `.png` / `.csv` | **主表**（unseen）：LaTeX（table*，与论文版 Table 1 同版式）/ 预览 / 三位小数宽表 |
| `table1_v4_all.tex` / `.pdf` / `.png` / `.csv` | 补充材料（全部场景） |
| `table1_v4_long.csv` | 两张表的全精度长表 |
| `table1_v4_paired.csv` | Ours − 每个基线，Unseen-6 / HO-12 / All-14 / ALL-22，所有指标，含 95% CI 与胜负数 |
| `table1_v4_check.csv` | v4-all 与用户论文版 Table 1 的逐格校验 |
| `table1_paper_20261116.tex` | 用户 2026-11-16 给出的论文版 Table 1（原样保存） |
| `table1_v3.*`、`table1_v2.*`、`table1.*` | 旧版本，保留不改（v3 中 SCONE / FisherRF 仍是“—”，已过时）；v3 的 README 归档在 `archive/20261116/` |

重新生成：`/bsuscratch/jiahuizhang/envs/seen2scene/bin/python experiments/cvpr_results/fig/scripts/make_table1_v4.py`（CPU，约 1 分钟；已加入 `scripts/run_all.sh`，在 make_table1_v3.py 之后运行）。
"""
    open(os.path.join(OUT, "README.md"), "w").write(md)


if __name__ == "__main__":
    main()
