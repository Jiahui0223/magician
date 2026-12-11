"""Video 1 v4 (user 2026-11-23): replace the third segment of v3 (Neuschwanstein s0: Ours Final 0.941 < MAGICIAN 0.944) by an episode in
which Seen2Map is clearly better early AND at the end, and also fast. Rule fixed BEFORE looking at the ranking (outcome-selected on
purpose -- the video is a qualitative showcase; the caption/README must say so):
  pool  = Unseen-6 starts (the video only shows scenes no method was trained on), minus the scenes already in the video (barts, bridge),
          minus the starts flagged 'inside mesh' in ../fig3/all_starts_all14.csv, minus the replaced neuschwanstein s0;
  hard  = Ours AUC@20 > MAGICIAN AUC@20, Ours Final > MAGICIAN Final, Ours 100-step planning time < MAGICIAN's
          (A2 timing replay = the clock of the video, sum of decision_s over 100 steps);
  score = mean of three ranks inside the eligible pool: Ours AUC@20 (high first), Ours Final (high first), Ours planning time (low first);
          the lowest mean rank wins, ties -> larger AUC@20 margin over MAGICIAN.
Metrics = ../fig3/all_starts_all14.csv (records, official coverage; same numbers as Fig. 3). Output: selection_v4.csv (all eligible, ranked).
Usage: python select_v4_segment.py   (any env, CPU)"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
A2 = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/supplementary/a2_time/runs"
UNSEEN6 = ["alhambra", "neuschwanstein", "eiffel", "bridge", "barts", "sestino_museum"]
IN_VIDEO = {"barts", "bridge"}
REPLACED = {("neuschwanstein", 0)}


def t100(d, src, scene, start):
    rows = [json.loads(l) for l in open(os.path.join(A2, d, f"{src}_{scene}_s{start}", "steps.jsonl"))]
    assert [r["t"] for r in rows] == list(range(100)) and all(r["pick"] == r["recorded_pick"] for r in rows), (d, scene, start)
    return sum(r["decision_s"] for r in rows)


def rank(vals, reverse):
    order = sorted(range(len(vals)), key=lambda i: vals[i], reverse=reverse)
    r = [0] * len(vals)
    for k, i in enumerate(order):
        r[i] = k + 1
    return r


def main():
    rows = []
    for r in csv.DictReader(open(os.path.join(HERE, "..", "fig3", "all_starts_all14.csv"))):
        sc, st = r["scene"], int(r["start"])
        if sc not in UNSEEN6 or sc in IN_VIDEO or "inside mesh" in r["note"] or (sc, st) in REPLACED:
            continue
        e = {"scene": sc, "start": st, **{k: float(r[k]) for k in ("ours_auc20", "mag_auc20", "ours_cov20", "mag_cov20", "ours_final", "mag_final")}}
        e["ours_T100"], e["mag_T100"] = t100("OURS-K4D2", "V3-T0-D1", sc, st), t100("MAG-B", "MAG-B", sc, st)
        e["eligible"] = e["ours_auc20"] > e["mag_auc20"] and e["ours_final"] > e["mag_final"] and e["ours_T100"] < e["mag_T100"]
        rows.append(e)
    el = [e for e in rows if e["eligible"]]
    ra, rf, rt = rank([e["ours_auc20"] for e in el], True), rank([e["ours_final"] for e in el], True), rank([e["ours_T100"] for e in el], False)
    for e, a, f, t in zip(el, ra, rf, rt):
        e.update(rank_auc20=a, rank_final=f, rank_time=t, mean_rank=round((a + f + t) / 3, 3))
    el.sort(key=lambda e: (e["mean_rank"], -(e["ours_auc20"] - e["mag_auc20"])))
    keys = ["scene", "start", "ours_auc20", "mag_auc20", "ours_cov20", "mag_cov20", "ours_final", "mag_final", "ours_T100", "mag_T100",
            "rank_auc20", "rank_final", "rank_time", "mean_rank"]
    with open(os.path.join(HERE, "selection_v4.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for e in el:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()})
    print(f"pool {len(rows)}, eligible {len(el)}; not eligible:", [(e["scene"], e["start"]) for e in rows if not e["eligible"]])
    for e in el:
        print(f"{e['scene']:>15} s{e['start']}  AUC20 {e['ours_auc20']:.3f}/{e['mag_auc20']:.3f}  Final {e['ours_final']:.3f}/{e['mag_final']:.3f}"
              f"  T100 {e['ours_T100']:.0f}/{e['mag_T100']:.0f} s  ranks {e['rank_auc20']},{e['rank_final']},{e['rank_time']} -> {e['mean_rank']}")
    print("PICK", el[0]["scene"], el[0]["start"])


if __name__ == "__main__":
    main()
