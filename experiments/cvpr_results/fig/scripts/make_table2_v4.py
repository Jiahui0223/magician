"""CVPR Table 2 v4 (2026-11-20) = Table 2 v3 with the time-to-80 % column over 5 starts per scene (supplementary experiment A2;
pre-declared by the user on 2026-11-19: the main Table 2 switches to the 5-start version whatever the result).
  per-step columns (planning time, total step time, views evaluated): unchanged from v3 (EXP8-R2, set P vs set Q = both planners on the
      SAME Seen2Map start-0 states, t = 10..99), computed by make_table2_v3.per_step.
  time to 80 %: A2 (supplementary/exp_a2_time_to_target): each method replays its OWN Table 1 trajectory on one dedicated L40S (EXP8-R2
      protocol), 5 starts x scene; compute time = sum of cycle_t until official coverage >= 0.8; not reached -> censored at the budget.
      Median over episodes (Unseen-6: 30, All-14: 70); paired difference on the episodes both methods reached (bootstrap over episodes).
Outputs fig/table2/table2_v4{,_all14}.{tex,csv}, table2_v4_per_episode.csv, README_v4.md (v3 files untouched). CPU only."""
import csv
import gzip
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_table2_v3 as V3  # noqa: E402

R = V3.R
A2 = os.path.join(R, "experiments", "cvpr_results", "supplementary", "exp_a2_time_to_target", "results", "a2_per_episode.csv")
OUT = V3.OUT


def main():
    steps = [r for r in csv.DictReader(gzip.open(os.path.join(V3.E8, "raw", "r2_steps.csv.gz"), "rt")) if r["env"] == "out"]
    all14 = sorted({r["unit"] for r in steps})
    ep = list(csv.DictReader(open(A2)))
    assert all(r["valid"] == "True" for r in ep) and len(ep) == 140, "A2 incomplete or invalid"
    E = {(r["method"], r["scene"], int(r["start"])): r for r in ep}
    res, rows = {}, []
    for grp, units in (("Unseen-6", V3.U6), ("All-14", all14)):
        keys = [(s, k) for s in units for k in range(5)]
        to = [float(E[("OURS", s, k)]["compute_s_to_0.8_censored"]) for s, k in keys]
        tm = [float(E[("MAG", s, k)]["compute_s_to_0.8_censored"]) for s, k in keys]
        ro = [E[("OURS", s, k)]["reached_0.8"] == "1" for s, k in keys]
        rm = [E[("MAG", s, k)]["reached_0.8"] == "1" for s, k in keys]
        both = [i for i in range(len(keys)) if ro[i] and rm[i]]
        d, lo, hi = V3.boot_ci([to[i] - tm[i] for i in both])
        res[grp] = {"ours": V3.per_step(steps, set(units), "P"), "mag": V3.per_step(steps, set(units), "Q"),
                    "ttt_ours": float(np.median(to)), "ttt_mag": float(np.median(tm)), "reach": (sum(ro), sum(rm), len(keys)),
                    "ttt_paired": (d, lo, hi, sum(to[i] < tm[i] for i in both), len(both))}
        if grp == "All-14":
            rows = [[s, k, E[("MAG", s, k)]["compute_s_to_0.8_censored"], E[("OURS", s, k)]["compute_s_to_0.8_censored"],
                     E[("MAG", s, k)]["steps_to_0.8"], E[("OURS", s, k)]["steps_to_0.8"], E[("MAG", s, k)]["reached_0.8"],
                     E[("OURS", s, k)]["reached_0.8"], "Unseen-6" if s in V3.U6 else ""] for s, k in keys]
    for grp, name in (("Unseen-6", "table2_v4"), ("All-14", "table2_v4_all14")):
        v = res[grp]
        t = V3.tex(v, grp).replace("% Table 2 v3", "% Table 2 v4").replace("make_table2_v3.py", "make_table2_v4.py")
        old = "(median over scenes, one episode per scene; Seen2Map is faster in\n{}/{} scenes)".format(*v["ttt_paired"][3:])
        new = ("(median over the {} episodes, five official starts per scene; episodes that never reach 80\\% count with their full budget; "
               "80\\% reached by Seen2Map / MAGICIAN in {}/{} and {}/{} episodes; Seen2Map is faster in {}/{} of the episodes both reach 80\\%)").format(
            v["reach"][2], v["reach"][0], v["reach"][2], v["reach"][1], v["reach"][2], v["ttt_paired"][3], v["ttt_paired"][4])
        assert old in t, "caption anchor not found"
        open(os.path.join(OUT, name + ".tex"), "w").write(t.replace(old, new))
        with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", "planning_per_step_s", "time_per_step_s", "views_per_step", "time_to_80pct_s_median_5starts", "reached_80pct"])
            w.writerow(["MAGICIAN", v["mag"]["plan"], v["mag"]["cycle"], v["mag"]["views"], v["ttt_mag"], f"{v['reach'][1]}/{v['reach'][2]}"])
            w.writerow(["Seen2Map", v["ours"]["plan"], v["ours"]["cycle"], v["ours"]["views"], v["ttt_ours"], f"{v['reach'][0]}/{v['reach'][2]}"])
    with open(os.path.join(OUT, "table2_v4_per_episode.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene", "start", "magician_time_to_80pct_s", "seen2map_time_to_80pct_s", "magician_steps", "seen2map_steps",
                    "magician_reached", "seen2map_reached", "group"])
        w.writerows(rows)
    u, a = res["Unseen-6"], res["All-14"]
    L = ["# Table 2 v4：效率表，time-to-80% 用 5 个起点（2026-11-20）", "",
         "生成脚本：`scripts/make_table2_v4.py`。v3 的文件没有改动。",
         "",
         "- 用户 2026-11-19 预先定好：主文 Table 2 换成 5 个起点的版本，不论结果如何。",
         "- 每步的三列（规划时间、单步总时间、视角数）与 v3 完全相同：EXP8-R2 起点 0，两种规划器在相同状态上运行。",
         "- 只有\"达到 80%\"一列换成补充实验 A2 的结果：每种方法独占一张 L40S，重放自己的 Table 1 轨迹，每个场景 5 个起点；对所有 episode 取中位数，没有达到 80% 的按整条预算计入。",
         "", "| 场景组 | 方法 | 规划 (s) | 单步总时间 (s) | 视角数 | 达到 80% (s)，5 起点中位数 | 达到 80% 的 episode |", "|---|---|---|---|---|---|---|"]
    for g, v in (("Unseen-6（主表）", u), ("All-14（补充材料）", a)):
        L.append(f"| {g} | MAGICIAN | {v['mag']['plan']:.2f} | {v['mag']['cycle']:.2f} | {v['mag']['views']:.0f} | {v['ttt_mag']:.0f} | {v['reach'][1]}/{v['reach'][2]} |")
        L.append(f"| | Seen2Map | {v['ours']['plan']:.2f} | {v['ours']['cycle']:.2f} | {v['ours']['views']:.0f} | {v['ttt_ours']:.0f}（{v['ttt_mag'] / v['ttt_ours']:.2f}×）| {v['reach'][0]}/{v['reach'][2]} |")
    for g, v in (("Unseen-6", u), ("All-14", a)):
        d, lo, hi, faster, nb = v["ttt_paired"]
        L.append(f"\n{g}：两种方法都达到 80% 的 {nb} 个 episode 上，Seen2Map − MAGICIAN = {d:+.1f} s，95% CI [{lo:+.1f}, {hi:+.1f}]（按 episode bootstrap，10,000 次，seed 0），"
                 f"Seen2Map 更快的有 {faster}/{nb} 个。")
    L.append("\nv3（只用起点 0，每个场景 1 条）：Unseen-6 为 283 → 119 s（2.4×）。v4 是它的 5 起点版本。")
    open(os.path.join(OUT, "README_v4.md"), "w").write("\n".join(L) + "\n")
    for g, v in res.items():
        print(g, f"t80 MAG {v['ttt_mag']:.1f} / Ours {v['ttt_ours']:.1f} ({v['ttt_mag'] / v['ttt_ours']:.2f}x) reach {v['reach']} paired {v['ttt_paired']}")


if __name__ == "__main__":
    main()
