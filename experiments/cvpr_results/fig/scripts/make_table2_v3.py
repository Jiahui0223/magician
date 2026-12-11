"""CVPR Table 2 v3 (2026-11-16, user request): efficiency table with readable columns, ordered
   Planning time per step (s) | Time per step incl. map update (s) | Views evaluated per step | Compute time to 80 % coverage (s).
No new run: everything is re-read from EXP8-R2 (efficiency/exp8_r2): raw/r2_steps.csv.gz (per-step timing, one dedicated L40S per
process) and tables/F_time_to_target_per_episode.csv (cumulative online compute until a coverage threshold).
  per step: set P (Ours replaying its own Table 1 trajectories, start 0) vs set Q (MAGICIAN replaying the SAME trajectories -> identical
            states), steps t = 10..99, median over pooled decisions; views = mean per step (as Table 2 v2)
  time to 80 %: each method's own start-0 episode per scene (set P / set M), cumulative online cycle time until official coverage
            >= 0.8; 0.8 = the pre-registered rule of R2 (highest threshold that both methods reach in >= 80 % of the episodes)
Two scene groups: Unseen-6 (main, = Tables 1 / 3 / 4) and All-14 (= Table 2 v2; supplementary). All-14 must reproduce table2_values.json.
Outputs fig/table2/table2_v3{,_all14}.{tex,csv}, table2_v3_per_scene.csv, README_v3.md. CPU only."""
import csv
import gzip
import json
import os

import numpy as np

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
E8 = os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "efficiency", "exp8_r2")
OUT = os.path.join(R, "experiments", "cvpr_results", "fig", "table2")
U6 = ["alhambra", "neuschwanstein", "eiffel", "bridge", "barts", "sestino_museum"]
THR = "0.8"


def per_step(rows, units, s):
    rr = [r for r in rows if r["set"] == s and r["unit"] in units and 10 <= int(r["t"]) <= 99]
    f = lambda k: np.array([float(r[k]) for r in rr])  # noqa: E731
    return {"plan": float(np.median(f("decision"))), "cycle": float(np.median(f("cycle"))), "views": float(np.mean(f("views"))), "n": len(rr)}


def boot_ci(d, seed=0, n=10000):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    steps = [r for r in csv.DictReader(gzip.open(os.path.join(E8, "raw", "r2_steps.csv.gz"), "rt")) if r["env"] == "out"]
    tt = [r for r in csv.DictReader(open(os.path.join(E8, "tables", "F_time_to_target_per_episode.csv"))) if r["env"] == "out" and r["threshold"] == THR]
    all14 = sorted({r["unit"] for r in steps})
    res, per_scene = {}, []
    for grp, units in (("Unseen-6", U6), ("All-14", all14)):
        ours, mag = per_step(steps, set(units), "P"), per_step(steps, set(units), "Q")
        t = {m: {r["unit"]: r for r in tt if r["method"] == m and r["unit"] in units} for m in ("MAGICIAN", "RAYSCOUT")}
        tm, to = [float(t["MAGICIAN"][u]["cum_compute_s"]) for u in units], [float(t["RAYSCOUT"][u]["cum_compute_s"]) for u in units]
        both = [i for i, u in enumerate(units) if t["MAGICIAN"][u]["reached"] == "1" and t["RAYSCOUT"][u]["reached"] == "1"]
        d, lo, hi = boot_ci([to[i] - tm[i] for i in both])
        res[grp] = {"ours": ours, "mag": mag, "ttt_ours": float(np.median(to)), "ttt_mag": float(np.median(tm)),
                    "reach": (sum(t["RAYSCOUT"][u]["reached"] == "1" for u in units), sum(t["MAGICIAN"][u]["reached"] == "1" for u in units), len(units)),
                    "ttt_paired": (d, lo, hi, sum(to[i] < tm[i] for i in both), len(both))}
        if grp == "Unseen-6":
            for i, u in enumerate(units):
                per_scene.append([u, tm[i], to[i], t["MAGICIAN"][u]["steps_to_target"], t["RAYSCOUT"][u]["steps_to_target"]])
    # check: All-14 reproduces Table 2 v2
    v2 = json.load(open(os.path.join(OUT, "table2_values.json")))["values"]
    a = res["All-14"]
    ok = all(abs(x - y) < 1e-9 for x, y in ((a["mag"]["plan"], v2["plan_med"][0]), (a["ours"]["plan"], v2["plan_med"][1]), (a["mag"]["cycle"], v2["cycle_med"][0]),
                                             (a["ours"]["cycle"], v2["cycle_med"][1]), (a["ours"]["views"], v2["views"][1]), (a["ttt_mag"], v2["ttt"][0]),
                                             (a["ttt_ours"], v2["ttt"][1])))
    ok &= abs(a["mag"]["views"] - v2["views"][0]) < 1e-6
    assert ok, "All-14 does not reproduce Table 2 v2"
    for grp, name in (("Unseen-6", "table2_v3"), ("All-14", "table2_v3_all14")):
        v = res[grp]
        open(os.path.join(OUT, name + ".tex"), "w").write(tex(v, grp))
        with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", "planning_per_step_s", "time_per_step_s", "views_per_step", "time_to_80pct_s"])
            w.writerow(["MAGICIAN", v["mag"]["plan"], v["mag"]["cycle"], v["mag"]["views"], v["ttt_mag"]])
            w.writerow(["Seen2Map", v["ours"]["plan"], v["ours"]["cycle"], v["ours"]["views"], v["ttt_ours"]])
    with open(os.path.join(OUT, "table2_v3_per_scene.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene", "magician_time_to_80pct_s", "seen2map_time_to_80pct_s", "magician_steps", "seen2map_steps"])
        w.writerows(per_scene)
    readme(res, per_scene)
    for g, v in res.items():
        print(g, f"plan {v['mag']['plan']:.2f}/{v['ours']['plan']:.2f} cycle {v['mag']['cycle']:.2f}/{v['ours']['cycle']:.2f} views {v['mag']['views']:.0f}/"
              f"{v['ours']['views']:.1f} t80 {v['ttt_mag']:.0f}/{v['ttt_ours']:.0f} paired {v['ttt_paired']}")


def tex(v, grp):
    m, o = v["mag"], v["ours"]
    x = lambda a, b: f"{{\\scriptsize ({a / b:.1f}$\\times$)}}"  # noqa: E731
    hd = lambda a, b: f"\\begin{{tabular}}[b]{{@{{}}c@{{}}}}{a}\\\\{b}\\end{{tabular}}"  # noqa: E731
    n_dec = o["n"]
    nsc = v["reach"][2]
    scenes = "the six unseen Macarons++ scenes of Table~\\ref{tab:main}" if grp == "Unseen-6" else "all 14 Macarons++ scenes"
    d, lo, hi, faster, nb = v["ttt_paired"]
    h1, h2, h3 = hd("Planning", "time (s) $\\downarrow$"), hd("Total step", "time (s) $\\downarrow$"), hd("Views", "evaluated $\\downarrow$")
    h4 = hd("Time to 80\\%", "coverage (s) $\\downarrow$")
    c1, c2, c3, c4 = x(m["plan"], o["plan"]), x(m["cycle"], o["cycle"]), f"{{\\scriptsize ({m['views'] / o['views']:.0f}$\\times$)}}", x(v["ttt_mag"], v["ttt_ours"])
    return f"""% Table 2 v3 ({grp}), generated by experiments/cvpr_results/fig/scripts/make_table2_v3.py -- do not edit by hand (needs booktabs)
\\begin{{table}}[t]
\\centering
\\footnotesize
\\setlength{{\\tabcolsep}}{{4pt}}
\\renewcommand{{\\arraystretch}}{{1.15}}
\\begin{{tabular}}{{@{{}}lccc@{{\\hspace{{8pt}}}}c@{{}}}}
\\toprule
 & \\multicolumn{{3}}{{c}}{{Per exploration step}} & Per episode \\\\
\\cmidrule(lr){{2-4}} \\cmidrule(lr){{5-5}}
Method & {h1} & {h2} & {h3} & {h4} \\\\
\\midrule
MAGICIAN & {m["plan"]:.2f} & {m["cycle"]:.2f} & {m["views"]:.0f} & {v["ttt_mag"]:.0f} \\\\
\\textbf{{Seen2Map}} & \\textbf{{{o["plan"]:.2f}}} {c1} & \\textbf{{{o["cycle"]:.2f}}} {c2} & \\textbf{{{o["views"]:.0f}}} {c3} & \\textbf{{{v["ttt_ours"]:.0f}}} {c4} \\\\
\\bottomrule
\\end{{tabular}}
\\caption{{\\textbf{{Computational efficiency}} on {scenes}, one dedicated NVIDIA L40S per method; parentheses: factor in favour of Seen2Map.
\\emph{{Planning time}}: from the current map to the next action; \\emph{{total step time}}: planning plus the map / representation update
(both medians over {n_dec} decisions, both planners run on identical states). \\emph{{Views evaluated}}: candidate views scored per step
(MAGICIAN: renders in its $10{{\\times}}10$ beam; Seen2Map: two-step search, $K{{=}}4$ samples per view). \\emph{{Time to 80\\% coverage}}:
accumulated online computation until 80\\% of the surface is covered (median over scenes, one episode per scene; Seen2Map is faster in
{faster}/{nb} scenes). Evaluating a single view is more expensive for Seen2Map (supplementary), but it evaluates far fewer views.}}
\\label{{tab:efficiency}}
\\end{{table}}
"""


def readme(res, per_scene):
    u, a = res["Unseen-6"], res["All-14"]
    L = ["# Table 2 v3：效率表（2026-11-16）", "",
         "生成脚本：`scripts/make_table2_v3.py`。**没有新跑任何实验**：数字全部重新读取自 EXP8-R2 的原始计时（`efficiency/exp8_r2/raw/r2_steps.csv.gz`）和"
         "达到覆盖率阈值的时间表（`tables/F_time_to_target_per_episode.csv`）。All-14 的数字与 Table 2 v2 完全一致（脚本内断言）。", "",
         "列的顺序按用户要求：单步规划时间（秒）| 单步总时间（秒，含地图更新）| 每步评估的视角数 | 达到 80% 覆盖所需的计算时间（秒）。", "",
         "| 场景组 | 方法 | 规划 (s) | 单步总时间 (s) | 视角数 | 达到 80% (s) |", "|---|---|---|---|---|---|"]
    for g, v in (("Unseen-6（主表）", u), ("All-14（补充材料）", a)):
        L.append(f"| {g} | MAGICIAN | {v['mag']['plan']:.2f} | {v['mag']['cycle']:.2f} | {v['mag']['views']:.0f} | {v['ttt_mag']:.0f} |")
        L.append(f"| | Seen2Map | {v['ours']['plan']:.2f}（{v['mag']['plan'] / v['ours']['plan']:.1f}×）| {v['ours']['cycle']:.2f}（{v['mag']['cycle'] / v['ours']['cycle']:.1f}×）| "
                 f"{v['ours']['views']:.0f}（少 {v['mag']['views'] / v['ours']['views']:.0f}×）| {v['ttt_ours']:.0f}（{v['ttt_mag'] / v['ttt_ours']:.1f}×）|")
    d, lo, hi, faster, nb = u["ttt_paired"]
    L += ["", "## 口径", "",
          "### 每步三列",
          "",
          "- Seen2Map 和 MAGICIAN 两种规划器重放**同一批** Seen2Map 轨迹（起点 0），所以比较的是完全相同的状态。",
          "- 取 t = 10..99：Unseen-6 共 540 个决策，All-14 共 1260 个。",
          "- 规划时间和单步总时间取中位数，视角数取每步平均。",
          "",
          "### 达到 80%",
          "",
          "- 每种方法用自己的起点 0 轨迹，每个场景 1 条。",
          "- 数值为累计在线计算时间，即每步规划加地图更新，不含相机移动；表中取各场景的中位数。",
          "- 80% 的选法沿用 R2 预先写定的规则：两种方法都有 ≥ 80% 的 episode 能达到的最高阈值。",
          f"- Unseen-6 上两种方法都是 6/6 达到。90% 时 MAGICIAN 只有 4/6、Seen2Map 5/6 达到，不满足规则。",
          f"- 逐场景配对差（Seen2Map − MAGICIAN）：平均 {d:.0f} s，95% CI [{lo:.0f}, {hi:.0f}]；Seen2Map 在 {faster}/{nb} 个场景更快。", "",
          "## 逐场景（Unseen-6，达到 80%）", "", "| 场景 | MAGICIAN (s) | Seen2Map (s) | MAGICIAN 步数 | Seen2Map 步数 |", "|---|---|---|---|---|"]
    L += [f"| {s} | {a_:.0f} | {b:.0f} | {c} | {e} |" for s, a_, b, c, e in per_scene]
    L += ["", "alhambra 和 neuschwanstein 上，Seen2Map 走的步数反而更多（54 对 48、65 对 54），但每步更快，所以总时间仍然更短。", "",
          "## 如实说明", "",
          "1. **主表删掉了单视角的两列。** 单视角的仅增益计算和预测加增益计算，都是我们更贵（见 Table 2 v2 和补充材料详细表）。图注里保留了一句说明，详细数字放补充材料。",
          "2. **达到 80% 的统计量偏少。** 每种方法每个场景只有起点 0 一条带计时的轨迹（R2 只计时了起点 0），所以 Unseen-6 只有 6 对。"
          "如果要用全部 5 个起点（每种方法 30 条），需要在独占 GPU 上补跑带计时的重放，约 48 条轨迹；没有用户批准不跑。",
          "3. **Unseen-6 的 MAGICIAN 视角数（599）低于 All-14（698）**，因为不同场景的 beam 候选数不同。我们的视角数在两组上都约为 38。",
          "4. 只在服务器 GPU（L40S）上测过，没有测机载设备。"]
    open(os.path.join(OUT, "README_v3.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
