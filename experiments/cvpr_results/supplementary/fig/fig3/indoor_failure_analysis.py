"""Indoor failure case for the supplementary failure figure (user 2026-11-23): first-seen step of every GT point over the full
150-step MP3D episode for Seen2Map (EXP7 OURS record) and MAGICIAN (EXP7 MAG-B record), plus a room-level account of the episode
from the MP3D region annotations (.house). seen2scene env, CPU, read-only on all inputs.

First-seen rule = fig6_masks.indoor_run (mp3d_sim.Coverage): a GT point (300k cached points, coverage/<level>.npz) is observed at
the first t whose svc sample_points lie within eps_rt; C_obs[t] = |observed & visible| / |visible|. HARD CHECK: the recomputed curve
equals the stored record coverage for all t = 0..150 (1e-9), svc pose_idx == executed key, both methods share start pose and C[0].
Rooms: MP3D regions of the level (house file 'R' lines, bounding boxes in z-up metres); a point / camera centre belongs to the
smallest-volume region box containing it (ties impossible in practice), else 'none'. Reported per method:
  room of the camera at every step, first step in a room other than the start room, rooms entered by step 20 / 50;
  per room, the share of its visible GT points observed at t = 0 (what the first view shows) and by step 20 / 50 / 150.
Output: work_dirs/cvpr_results/supplementary/renders/fig3/indoor_<level>_S<start>_firstseen.npz and a JSON summary printed +
written next to this script (indoor_failure_<level>_S<start>.json).
Usage: python indoor_failure_analysis.py QUCTc6BB5sX_L0 31"""
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
sys.path.insert(0, REPO + "experiments/exp5_future_view/task0/scripts")
import mp3d_sim as S  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EPI = REPO + "work_dirs/cvpr_results/exp7/episodes/mp3d150/"
COV = REPO + "work_dirs/exp5_future_view/task0/preprocessing/coverage/"
OUT = REPO + "work_dirs/cvpr_results/supplementary/renders/fig3/"
T = 150
LABEL = {"a": "bathroom", "b": "bedroom", "c": "closet", "d": "dining room", "e": "entryway", "f": "family room", "g": "garage",
         "h": "hallway", "i": "library", "j": "laundry room", "k": "kitchen", "l": "living room", "m": "meeting room", "n": "lounge",
         "o": "office", "p": "porch", "r": "rec room", "s": "stairs", "t": "toilet", "u": "utility room", "v": "tv room", "w": "gym",
         "x": "outdoor", "y": "balcony", "z": "other room", "-": "unlabelled"}


def run(method, level, start, pts, visible, eps):
    rec = json.load(open(EPI + f"{method}/{level}_S{start}.json"))
    assert rec["scene_id"] == level and int(rec["start_id"]) == start
    svc = os.path.join(os.path.dirname(REPO + rec["source"]), "svc")
    covered = np.zeros(len(pts), bool)
    first = np.full(len(pts), -1, np.int16)
    curve, cams = [], []
    for t in range(T + 1):
        z = np.load(f"{svc}/svc_t{t}.npz")
        assert int(z["t"]) == t and str(z["scene_key"]) == f"{level}/{start}"
        if list(map(int, z["pose_idx"])) != list(map(int, rec["executed"][t])):
            raise SystemExit(f"STOP: svc pose_idx != executed at t={t} ({method})")
        sp = z["sample_points"].astype(np.float64)
        if len(sp):
            d, _ = cKDTree(sp).query(pts, k=1, distance_upper_bound=eps, workers=2)
            new = np.isfinite(d)
            first[new & ~covered] = t
            covered |= new
        curve.append(float((covered & visible).sum() / max(1, visible.sum())))
        cams.append(z["cam_center"].astype(np.float64))
    diff = float(np.abs(np.asarray(curve) - np.asarray(rec["coverage"], np.float64)).max())
    if diff > 1e-9:
        raise SystemExit(f"STOP: recomputed C_obs differs from the record ({method}): {diff}")
    return {"first": np.where(visible, first, -1).astype(np.int16), "cams": np.asarray(cams), "curve": np.asarray(curve),
            "start_key": json.dumps(rec["executed"][0]), "c0": rec["coverage"][0], "sha": rec["checkpoint_sha"], "maxdiff": diff}


def room_of(p_m, regions):
    """smallest-volume region box containing each point (z-up metres) -> region id or -1"""
    out = np.full(len(p_m), -1, np.int64)
    best = np.full(len(p_m), np.inf)
    for k, r in regions.items():
        lo, hi = np.asarray(r["box"][:3]), np.asarray(r["box"][3:])
        vol = float(np.prod(hi - lo))
        inside = ((p_m >= lo) & (p_m <= hi)).all(1) & (vol < best)
        out[inside], best[inside] = k, vol
    return out


def main():
    level, start = sys.argv[1], int(sys.argv[2])
    scan, lev = level.split("_L")[0], int(level.split("_L")[1])
    z = np.load(COV + f"{level}.npz")
    pts, visible, eps = z["pts"].astype(np.float64), z["visible"].astype(bool), float(z["eps_rt"])
    runs = {m: run(m, level, start, pts, visible, eps) for m in ("OURS", "MAG-B")}
    assert runs["OURS"]["start_key"] == runs["MAG-B"]["start_key"] and runs["OURS"]["c0"] == runs["MAG-B"]["c0"]
    house = S.parse_house(scan)
    regions = {k: r for k, r in house["regions"].items() if r["level"] == lev}
    proom = room_of(S.rt_to_zup_m(pts), regions)
    summ = {"level": level, "start": start, "regions": {int(k): {"label": LABEL.get(r["label"], r["label"]),
            "box_m": [round(x, 2) for x in r["box"]], "n_visible_pts": int((visible & (proom == k)).sum())} for k, r in regions.items()},
            "unassigned_visible_pts": int((visible & (proom < 0)).sum()), "methods": {}}
    for m, R in runs.items():
        croom = room_of(S.rt_to_zup_m(R["cams"]), regions)
        r0 = int(croom[0])
        other = [t for t in range(T + 1) if croom[t] not in (r0, -1)]
        per = {}
        for k in regions:
            sel = visible & (proom == k)
            n = max(1, int(sel.sum()))
            f = R["first"][sel]
            per[int(k)] = {f"seen@{t}": round(float(((f >= 0) & (f <= t)).sum() / n), 3) for t in (0, 20, 50, 100, 150)}
        summ["methods"][m] = {"C": {t: round(float(R["curve"][t]), 3) for t in (0, 20, 50, 100, 150)},
                              "start_room": r0, "first_step_in_other_room": other[0] if other else None,
                              "rooms_entered_by_20": sorted({int(c) for c in croom[:21] if c >= 0}),
                              "rooms_entered_by_50": sorted({int(c) for c in croom[:51] if c >= 0}),
                              "camera_room_every_5": [int(c) for c in croom[::5]], "per_room_seen": per, "max_diff": R["maxdiff"]}
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(OUT + f"indoor_{level}_S{start}_firstseen.npz", pts=pts.astype(np.float32), visible=visible, eps_rt=eps,
                        room=proom, first_ours=runs["OURS"]["first"], first_mag=runs["MAG-B"]["first"], cams_ours=runs["OURS"]["cams"],
                        cams_mag=runs["MAG-B"]["cams"], cov_ours=runs["OURS"]["curve"], cov_mag=runs["MAG-B"]["curve"])
    json.dump(summ, open(os.path.join(HERE, f"indoor_failure_{level}_S{start}.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
