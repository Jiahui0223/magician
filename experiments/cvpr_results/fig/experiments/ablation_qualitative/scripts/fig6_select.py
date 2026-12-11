"""EXP9 Fig. 6 case selection (CPU) -- applies the rule frozen in reports/01_GAP_ANALYSIS.md §4 to manifests/fig6_cov20_candidates.csv.
Outdoor: the 14 start-0 episodes ranked by delta = official Cov@20(RAYSCOUT) - Cov@20(MAGICIAN); picks min, median (7th of 14), 75th pct
(11th of 14); ties broken by the frozen scene order. Indoor: HO-12 levels, first start, ranked by C_obs delta@20; picks min and median
(6th of 12). Output: manifests/fig6_case_selection.csv"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, "..", "manifests")
ORDER = ["dunnottar", "colosseum", "bannerman", "pantheon", "redeemer", "liberty", "pisa", "fushimi", "alhambra", "neuschwanstein",
         "eiffel", "bridge", "barts", "sestino_museum"]
FIRST = {"2azQ1b91cZZ_L0": 60, "2azQ1b91cZZ_L1": 53, "QUCTc6BB5sX_L0": 31, "QUCTc6BB5sX_L1": 34, "TbHJrupSAjP_L0": 21, "TbHJrupSAjP_L1": 112,
         "TbHJrupSAjP_L2": 2, "Z6MFQCViBuw_L0": 6, "oLBMNvg9in8_L0": 12, "oLBMNvg9in8_L1": 36, "oLBMNvg9in8_L2": 50, "oLBMNvg9in8_L3": 8}
rows = list(csv.DictReader(open(os.path.join(M, "fig6_cov20_candidates.csv"))))
out = [r for r in rows if r["domain"] == "outdoor" and r["row_type"] == "episode" and int(r["start"]) == 0]
assert len(out) == 14, len(out)
out.sort(key=lambda r: (float(r["delta_rayscout_minus_magb"]), ORDER.index(r["scene"])))
pick_out = [("outdoor", "min delta (least favourable)", out[0]), ("outdoor", "median delta (7th of 14)", out[6]), ("outdoor", "75th pct delta (11th of 14)", out[10])]
ind = [r for r in rows if r["domain"] == "indoor" and r["row_type"] == "episode" and r["scene"] in FIRST and int(r["start"]) == FIRST[r["scene"]]]
assert len(ind) == 12, len(ind)
ind.sort(key=lambda r: (float(r["delta_rayscout_minus_magb"]), r["scene"]))
pick_in = [("indoor", "min delta (least favourable)", ind[0]), ("indoor", "median delta (6th of 12)", ind[5])]
with open(os.path.join(M, "fig6_case_selection.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["domain", "rule", "scene", "start", "split", "magb_cov20", "rayscout_cov20", "delta", "rank", "pool_size", "magb_record", "rayscout_record", "gt_points_source"])
    for dom, rule, r in pick_out + pick_in:
        pool = out if dom == "outdoor" else ind
        w.writerow([dom, rule, r["scene"], r["start"], r["split"], r["magb_cov20"], r["rayscout_cov20"], r["delta_rayscout_minus_magb"], pool.index(r) + 1, len(pool),
                    r["magb_record"], r["rayscout_record"], r["gt_points_source"]])
for dom, rule, r in pick_out + pick_in:
    print(f"{dom:8s} {rule:32s} {r['scene']:16s} s{r['start']:>4s} MAG {float(r['magb_cov20']):.3f} Ours {float(r['rayscout_cov20']):.3f} delta {float(r['delta_rayscout_minus_magb']):+.3f}")
print("outdoor deltas sorted:", [round(float(r["delta_rayscout_minus_magb"]), 3) for r in out])
print("indoor deltas sorted:", [round(float(r["delta_rayscout_minus_magb"]), 3) for r in ind])
