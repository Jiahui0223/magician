"""Supplementary Fig. 3 v7 (user 2026-11-23, after v6): success rule + "Seen2Map Final >= 0.85" (Pantheon s2 had low coverage for both
methods); failure = the single episode with the largest FINAL-coverage deficit to MAGICIAN (the coverage-plateau failure, which has a
known mechanism and a supplementary fix), instead of the two largest Cov@20 deficits of v6. Outputs selection_v7_success.csv,
selection_v7_failure.csv. --- v6 docstring ---
Supplementary Fig. 3 v6 (success cases) + failure-case figure: example selection (CPU). Rules fixed before any v6 rendering
(user 2026-11-23: "only our good results, not limited to the unseen scenes" + "one or two failure cases").
These are OUTCOME-SELECTED examples (unlike v1-v5); the captions must say so and point to the all-starts table (fig3_v5_all_starts.csv /
its All-14 extension written here).
Pool: the 14 Table 1 scenes x 5 official starts (Seen2Map = V3-T0-D1, MAGICIAN = MAG-B, official coverage).
Excluded everywhere: starts inside the mesh (alhambra s2, bannerman s1, neuschwanstein s2 / s4).
Success (6): additionally excluded = (scene, start) pairs shown in a main-paper figure (teaser: alhambra s1, colosseum s0, pantheon s1,
  eiffel s2, neuschwanstein s3; Fig. 3: pisa s0, redeemer s0, eiffel s2, bridge s3, barts s0; Fig. 5: colosseum s3) and the Christ the
  Redeemer scene (user 2026-11-21: not wanted in this figure); required: Seen2Map Final >= MAGICIAN Final; per scene the start with the
  largest Seen2Map - MAGICIAN Cov@20; the 6 scenes with the largest such gain, in that order.
Failure (2): the 2 scenes whose most negative Seen2Map - MAGICIAN Cov@20 is lowest (one start per scene, the most negative).
Outputs selection_v6_success.csv, selection_v6_failure.csv, all_starts_all14.csv. Usage: python select_fig3_v6.py"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "scripts"))
import supp_data as D  # noqa: E402

INSIDE = {("alhambra", 2), ("bannerman", 1), ("neuschwanstein", 2), ("neuschwanstein", 4)}
SHOWN = {("alhambra", 1), ("colosseum", 0), ("pantheon", 1), ("eiffel", 2), ("neuschwanstein", 3), ("pisa", 0), ("redeemer", 0),
         ("bridge", 3), ("barts", 0), ("colosseum", 3)}
NO_SCENE = {"redeemer"}
HDR = ["scene", "start", "split", "ours_cov20", "mag_cov20", "diff_cov20", "ours_auc20", "mag_auc20", "ours_final", "mag_final", "note"]


def main():
    co = D.outdoor()
    rows = []
    for s in D.SCENES14:
        for k in range(5):
            o, m = co["V3-T0-D1"][(s, k)], co["MAG-B"][(s, k)]
            v = [D.metric(o, "Cov", 20), D.metric(m, "Cov", 20), D.metric(o, "AUC", 20), D.metric(m, "AUC", 20), D.metric(o, "Cov", 100), D.metric(m, "Cov", 100)]
            note = "inside mesh" if (s, k) in INSIDE else ("shown in paper" if (s, k) in SHOWN else "")
            rows.append({"scene": s, "start": k, "split": "unseen" if s in D.UNSEEN6 else ("MAGICIAN-seen" if s in D.MAG_SEEN else "train"),
                         "ours_cov20": v[0], "mag_cov20": v[1], "diff_cov20": v[0] - v[1], "ours_auc20": v[2], "mag_auc20": v[3],
                         "ours_final": v[4], "mag_final": v[5], "note": note})
    ok = [r for r in rows if (r["scene"], r["start"]) not in INSIDE]
    best = {}
    for r in ok:
        if (r["scene"], r["start"]) in SHOWN or r["scene"] in NO_SCENE or r["ours_final"] < r["mag_final"] or r["ours_final"] < 0.85:
            continue
        if r["scene"] not in best or r["diff_cov20"] > best[r["scene"]]["diff_cov20"]:
            best[r["scene"]] = r
    succ = sorted(best.values(), key=lambda r: -r["diff_cov20"])[:6]
    worst = {}
    for r in ok:
        if r["scene"] not in worst or r["diff_cov20"] < worst[r["scene"]]["diff_cov20"]:
            worst[r["scene"]] = r
    fail = sorted([r for r in ok if (r["scene"], r["start"]) not in SHOWN], key=lambda r: r["ours_final"] - r["mag_final"])[:1]
    fmt = lambda r: [r[h] if not isinstance(r[h], float) else f"{r[h]:.4f}" for h in HDR]  # noqa: E731
    for name, rs in (("selection_v7_success.csv", succ), ("selection_v7_failure.csv", fail), ("all_starts_all14.csv", rows)):
        with open(os.path.join(HERE, name), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(HDR)
            w.writerows([fmt(r) for r in rs])
    for tag, rs in (("SUCCESS", succ), ("FAILURE", fail)):
        print(tag)
        for r in rs:
            print(" ", " ".join(str(x) for x in fmt(r)))
    n = len(rows) - len(INSIDE)
    print(f"all valid starts: Seen2Map Cov@20 higher in {sum(r['diff_cov20'] > 0 for r in ok)}/{n}, Final higher in {sum(r['ours_final'] > r['mag_final'] for r in ok)}/{n}")


if __name__ == "__main__":
    main()
