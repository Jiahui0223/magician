"""EXP9 Fig. 4 (multi-hypothesis future observations) -- case selection by the rule FROZEN in reports/01_GAP_ANALYSIS.md §3 (CPU only).

Usage (seen2scene env, no GPU):
  $PY -I fig4_select.py --domain outdoor      -> manifests/fig4_selection_outdoor.csv
  $PY -I fig4_select.py --domain indoor       -> manifests/fig4_selection_indoor.csv  (after fig4_indoor_replay.py has run)

Pools (declared before any rendering; candidate = the EXECUTED next view only, so the GT is the real next observation):
  outdoor  the 180 verified states of work_dirs/cvpr_results/overnight_20261110/intermediates/fig4 (fig4_scan.py, V3-T0@40K + D1):
           6 scenes (bannerman, redeemer | colosseum, pantheon | alhambra, neuschwanstein) x 5 official starts x t in {0,10,..,50}
  indoor   HO-12 levels of EXP7 MP3D-150, first start per level (EXP7 manifest order = the FIRST map of fig6_select.py),
           t in {10, 20, 30, 40, 50}; npz written by fig4_indoor_replay.py
Exclusion "start or trajectory inside the mesh" (outdoor; implementation of the frozen rule, decided before the ranking was seen):
  (1) manifest/start_pose_backface_summary.json:start_pose_inside_mesh  -> every state of that (scene, start)
  (2) manifest/start_pose_backface.csv: a checked step s <= t + 1 of the episode with back-face share >= 0.05
  (3) the per-state back-face check of the SAME pool views (intermediates/fig4/backface_<scene>.jsonl, fig4_backface.py, same
      test and threshold): candidate view t + 1, current view t, or any observed refresh view 0, 10, .., t >= 0.05.
      Needed because (2) only samples steps 0/10/20/50 (it misses e.g. neuschwanstein s0 step 30: 42 % back faces).
  Indoor: no inside-mesh exclusion (the T0.12 grid simulator enforces GT single-segment legality; no back-face audit exists).
Eligibility: the exactness guards are true AND the UNKNOWN-ray share of the executed view >= 0.20.
Selection metric (identical to fig4_scan.py `flip_share_on_unknown`, the "flip share" of the audit C §2.5):
  hit_k(r) = isfinite(t_dec[k, r]) (decoded first hit within the sensor range) for the K = 4 samples;
  flip(r)  = any_k hit_k(r) and not all_k hit_k(r)            (hit / no-hit differs among the 4 samples)
  metric   = mean of flip(r) over the UNKNOWN rays r (cls == 0) of the 64 x 114 scoring rays of the executed view.
Rule: eligible states sorted ascending by (metric, frozen pool order); N = #eligible; nearest-rank percentiles
  (a) "typical"         rank ceil(0.50 N)        (b) "higher diversity"  rank ceil(0.90 N)   (never the maximum)
  (a) and (b) must come from different scenes (outdoor) / levels (indoor): if (b) shares (a)'s scene, (b) moves to the nearest
  rank whose scene differs from (a)'s (distance 1, 2, ...; at equal distance the LOWER rank, i.e. towards the median).
Percentile reported per state = 100 * rank / N (nearest-rank convention).
Option --rule max_p90 (user request 2026-11-11 21:35, 01_GAP_ANALYSIS.md deviation log; same pool, eligibility, metric, ranking):
  (a) "largest disagreement"  rank N (the maximum)   (b) "large disagreement"  rank ceil(0.90 N)
  different-scene / level rule as above with (a) as the anchor: if (b) shares (a)'s scene, (b) moves to the nearest rank of another
  scene (lower rank first at equal distance). Output manifests/fig4_selection_<domain>_maxp90.csv; the default rule (median_p90)
  still writes manifests/fig4_selection_<domain>.csv byte-identically.
Option --rule max_p90_inbox (user decision 2026-11-11 22:15, deviation log "Fig. 4 v3"): max_p90 on the eligible states that ALSO
  satisfy the validity condition "the GT next-view hits on the UNKNOWN rays lie >= 50 % inside the scene ROI box" (outdoor:
  settings.json x_min / x_max x 10 = the evaluator / P1 box; indoor: the level box box_m of the scene card, z-up m -> runtime).
  GT hit of scoring ray (r, c) = real_depth (z-depth) at sensor pixel (4r + 2, 4c + 2) unprojected with the candidate camera
  (FoV 60, 256 x 456, PyTorch3D screen convention: pixel centre + 0.5); a state without any GT hit on its UNKNOWN rays fails.
  Rationale: it removes views whose real surface lies outside the modelled region (camera outside the box looking at the
  near ground), where the samples can only disagree about space the model does not represent. Output
  manifests/fig4_selection_<domain>_maxp90_inbox.csv (+ columns gt_hits_unknown_n / _in_roi_share, gt_hits_all_in_roi_share).
Option --rule max_p90_inbox_mixed (user request 2026-11-11 23:00, deviation log "Fig. 4 v4"): max_p90_inbox restricted to views that
  mix known and unknown rays, 0.20 <= UNKNOWN share <= 0.80 (the lower bound is the frozen eligibility threshold). Output
  manifests/fig4_selection_<domain>_maxp90_inbox_mixed.csv (same columns as max_p90_inbox).
The module also provides the state loader / metrics used by fig4_panels.py and fig4_layout.py (same code for both domains)."""
import argparse
import csv
import glob
import json
import math
import os

import numpy as np

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
EXP9 = REPO + "experiments/cvpr_results/fig/experiments/ablation_qualitative/"
MAN = EXP9 + "manifests/"
W9 = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig4/"
OUT_IN = REPO + "work_dirs/cvpr_results/overnight_20261110/intermediates/fig4/"          # outdoor 180-state pool (fig4_scan.py)
IND = W9 + "indoor/"                                                                    # indoor states (fig4_indoor_replay.py)
BF_CSV = REPO + "experiments/cvpr_results/fig/experiments/protocol/manifest/start_pose_backface.csv"
BF_SUM = REPO + "experiments/cvpr_results/fig/experiments/protocol/manifest/start_pose_backface_summary.json"
EXP7_MAN = REPO + "experiments/cvpr_results/fig/experiments/mp3d_uav/manifests/mp3d150_manifest.csv"
OUT_SVC = REPO + "work_dirs/cvpr_results/table1/g3/closed_loop/outdoor/V3-T0-D1/V2M/svc/V2M_{s}_s{k}_r0/svc_{s}_s{k}_t{t}.npz"
IN_RAW = REPO + "work_dirs/cvpr_results/exp7/episodes/mp3d150/raw/OURS/V2M/{tag}/"
rel = lambda p: p.replace(REPO, "")  # noqa: E731

POOL_OUT = {"train": ["bannerman", "redeemer"], "dev": ["colosseum", "pantheon"], "test": ["alhambra", "neuschwanstein"]}
STEPS = {"outdoor": (0, 10, 20, 30, 40, 50), "indoor": (10, 20, 30, 40, 50)}
FIRST_IN = {"2azQ1b91cZZ_L0": 60, "2azQ1b91cZZ_L1": 53, "QUCTc6BB5sX_L0": 31, "QUCTc6BB5sX_L1": 34, "TbHJrupSAjP_L0": 21, "TbHJrupSAjP_L1": 112,
            "TbHJrupSAjP_L2": 2, "Z6MFQCViBuw_L0": 6, "oLBMNvg9in8_L0": 12, "oLBMNvg9in8_L1": 36, "oLBMNvg9in8_L2": 50, "oLBMNvg9in8_L3": 8}
GH, GW, K = 64, 114, 4
RANGE = 70.0                     # sensor range, runtime units (outdoor scene units; indoor 70 / 7 = 10 m)
S_RT = 7.0                       # indoor runtime units per metre (mp3d_sim.S_RT)
UNK_MIN = 0.20                   # frozen eligibility threshold
BACK_THR = 0.05                  # back-face threshold of the manifest / fig4_backface.py
VIS_DZ = 7.0                     # "visibly different" depth gap of the m5 rule (10 % of the sensor range), descriptive only
CLS_UNKNOWN = 0
OUT_NAME = {"bannerman": "Bannerman", "redeemer": "Redeemer", "colosseum": "Colosseum", "pantheon": "Pantheon", "alhambra": "Alhambra",
            "neuschwanstein": "Neuschwanstein"}


# ------------------------------------------------------------------------------------------------ pools
def first_starts_indoor():
    """HO levels and their first start in EXP7 manifest order; asserted equal to the Fig. 6 FIRST map."""
    first = {}
    for r in csv.DictReader(open(EXP7_MAN)):
        if r["method"] == "OURS" and r["split"] == "HO" and r["scene_id"] not in first:
            first[r["scene_id"]] = int(r["start_id"])
    assert first == FIRST_IN, (first, FIRST_IN)
    return first


def pool(domain):
    """List of state descriptors in the frozen pool order."""
    out = []
    if domain == "outdoor":
        for sp, scenes in POOL_OUT.items():
            for s in scenes:
                for k in range(5):
                    for t in STEPS[domain]:
                        out.append({"domain": domain, "group": s, "split": sp, "start": k, "t": t, "case": f"outdoor_{s}_s{k}_t{t}"})
    else:
        for lv, st in first_starts_indoor().items():
            for t in STEPS[domain]:
                out.append({"domain": domain, "group": lv, "split": "HO", "start": st, "t": t, "case": f"indoor_{lv}_S{st}_t{t}"})
    for i, d in enumerate(out):
        d["pool_order"] = i
    return out


def svc_path(d, t):
    if d["domain"] == "outdoor":
        return OUT_SVC.format(s=d["group"], k=d["start"], t=t)
    return IN_RAW.format(tag=f"{d['group']}_S{d['start']}") + f"svc/svc_t{t}.npz"


def state_npz(d):
    return OUT_IN + f"{d['group']}_s{d['start']}.npz" if d["domain"] == "outdoor" else IND + f"{d['group']}_S{d['start']}_t{d['t']}.npz"


def load_state(d):
    """Arrays of one state (executed view). Outdoor keys carry the prefix t<t>_ (fig4_scan.py); indoor npz have no prefix
    (fig4_indoor_replay.py writes the same key set). Depth = t_dec * k_M * dz = z-depth in runtime units (inf = no hit)."""
    p = state_npz(d)
    z = np.load(p)
    pre = f"t{d['t']}_" if d["domain"] == "outdoor" else ""
    g = lambda n: z[pre + n]  # noqa: E731
    kM, dz = float(g("k_M")), g("dz").astype(np.float64)
    td = g("t_dec").astype(np.float64)
    S = {"npz": p, "keys_prefix": pre, "t_dec": g("t_dec"), "dz": g("dz"), "k_M": kM, "cls": g("cls"), "t_known": g("t_known"),
         "dep": td * kM * dz[None], "known_dep": g("t_known").astype(np.float64) * kM * dz, "real_depth": g("real_depth"), "real_valid": g("real_valid"),
         "R": g("R"), "T": g("T"), "pick": int(g("pick")), "value_k": g("value_k")}
    return S


def metrics(S):
    """Selection metric + descriptive statistics of one state (see module docstring)."""
    td, cls = S["t_dec"], S["cls"]
    fin = np.isfinite(td)
    unk = cls == CLS_UNKNOWN
    kn = ~unk
    flip = fin.any(0) & ~fin.all(0)
    m = {"n_rays": int(cls.size), "n_unknown": int(unk.sum()), "unknown_share": float(unk.mean()),
         "flip_share_on_unknown": float(flip[unk].mean()) if unk.any() else 0.0,           # == fig4_scan.py definition
         "flip_share_all_rays": float(flip.mean())}
    same = (td[:, kn] == td[0:1, kn]).all(0)                                              # inf == inf counts as identical
    eqk = (td[:, kn] == S["t_known"][None, kn]).all(0)
    m.update(n_known=int(kn.sum()), known_identical_share=float(same.mean()) if kn.any() else float("nan"),
             known_equal_t_known_share=float(eqk.mean()) if kn.any() else float("nan"))
    if unk.any():
        dep = np.where(fin, S["dep"], RANGE)                                             # m5 rule: no hit counted at the range
        pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
        vis = [((fin[i] != fin[j]) | (np.abs(dep[i] - dep[j]) > VIS_DZ))[unk].mean() for i, j in pairs]
        allhit = unk & fin.all(0)
        spread = (S["dep"][:, allhit].max(0) - S["dep"][:, allhit].min(0)) if allhit.any() else np.zeros(0)
        m.update(visdiff_pair_share_on_unknown=float(np.mean(vis)), pred_hit_share_on_unknown=float(fin[:, unk].mean()),
                 allhit_share_on_unknown=float(allhit.sum() / unk.sum()),
                 depth_spread_median_allhit_unknown=float(np.median(spread)) if spread.size else float("nan"),
                 depth_spread_p90_allhit_unknown=float(np.percentile(spread, 90)) if spread.size else float("nan"),
                 real_valid_share_on_unknown=float(S["real_valid"][unk].mean()))
    else:
        m.update(visdiff_pair_share_on_unknown=0.0, pred_hit_share_on_unknown=float("nan"), allhit_share_on_unknown=float("nan"),
                 depth_spread_median_allhit_unknown=float("nan"), depth_spread_p90_allhit_unknown=float("nan"), real_valid_share_on_unknown=float("nan"))
    m["real_valid_share"] = float(S["real_valid"].mean())
    return m


# ------------------------------------------------------------------------------------------------ guards / exclusions
def outdoor_context():
    js, bf = {}, {}
    for s in sum(POOL_OUT.values(), []):
        for r in map(json.loads, open(OUT_IN + f"{s}.jsonl")):
            js[(s, r["start"], r["t"])] = r
        for r in map(json.loads, open(OUT_IN + f"backface_{s}.jsonl")):
            bf[(s, r["start"], r["t"])] = r
    man = {}
    for r in csv.DictReader(open(BF_CSV)):
        man.setdefault((r["scene_id"], int(r["start_id"])), []).append((int(r["step_of_V3-T0-D1_episode"]), float(r["back_face_share"])))
    inside = set(json.load(open(BF_SUM))["start_pose_inside_mesh"])
    return js, bf, man, inside


def annotate_outdoor(d, ctx):
    js, bf, man, inside = ctx
    key = (d["group"], d["start"], d["t"])
    r, b = js[key], bf[key]
    d.update(guard_grid_hash_equal_log=r["grid_hash_equal_log"], guard_values_equal_log=r["values_equal_log"], guard_next_is_pick=r["next_is_pick"],
             guards_ok=bool(r["grid_hash_equal_log"] and r["values_equal_log"] and r["next_is_pick"]),
             back_share_next=b["back_share_next"], back_share_cur=b["back_share_cur"], back_share_hist_max=b["back_share_hist_max"],
             flip_share_on_unknown_jsonl=r["flip_share_on_unknown"], d1_score_logged=r["d1_score"], n_legal=r["n_legal"])
    why = []
    if f"{d['group']}:{d['start']}" in inside:
        why.append("(1) start pose inside the mesh (manifest summary)")
    bad = [(s, v) for s, v in man.get((d["group"], d["start"]), []) if s <= d["t"] + 1 and v >= BACK_THR]
    if bad:
        why.append("(2) manifest: trajectory back faces >= 5 % at step " + ",".join(f"{s} ({v:.3f})" for s, v in bad))
    if max(b["back_share_next"], b["back_share_cur"], b["back_share_hist_max"]) >= BACK_THR:
        why.append(f"(3) per-state check: back faces next {b['back_share_next']:.3f} / cur {b['back_share_cur']:.3f} / observed max {b['back_share_hist_max']:.3f}")
    d["exclusion"] = "; ".join(why)
    d["excluded_by_manifest_only"] = bool(why and any(w.startswith(("(1)", "(2)")) for w in why))


def annotate_indoor(d):
    tag = f"{d['group']}_S{d['start']}"
    p = IND + f"{tag}.jsonl"
    rows = {r["t"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}
    r = rows.get(d["t"])
    if r is None or not os.path.exists(state_npz(d)):
        d.update(guards_ok=False, exclusion="", missing=True)
        return
    d.update(guard_scores_equal_log_0_to_t=r["scores_equal_log_0_to_t"], guard_picks_equal_log_0_to_t=r["picks_equal_log_0_to_t"],
             guard_box_equal_log=r["box_equal_log_0_to_t"], guard_next_is_pick=r["next_is_pick"],
             guards_ok=bool(r["scores_equal_log_0_to_t"] and r["picks_equal_log_0_to_t"] and r["box_equal_log_0_to_t"] and r["next_is_pick"]),
             d1_score_logged=r["d1_score_logged"], n_legal=r["n_legal"], flip_share_on_unknown_jsonl=r["flip_share_on_unknown"], exclusion="", missing=False)


# ------------------------------------------------------------------------------------------------ selection
RULES = {  # rule -> (target rank of (a), target rank of (b), label (a), label (b), output suffix)
    "median_p90": (lambda n: math.ceil(0.5 * n), lambda n: math.ceil(0.9 * n), "(a) typical: median flip share",
                   "(b) higher diversity: 90th percentile flip share", ""),
    "max_p90": (lambda n: n, lambda n: math.ceil(0.9 * n), "(a) largest disagreement: maximum flip share",
                "(b) large disagreement: 90th percentile flip share", "_maxp90"),
    "max_p90_inbox": (lambda n: n, lambda n: math.ceil(0.9 * n), "(a) largest disagreement: maximum flip share (GT hits in ROI)",
                      "(b) large disagreement: 90th percentile flip share (GT hits in ROI)", "_maxp90_inbox"),
    "max_p90_inbox_mixed": (lambda n: n, lambda n: math.ceil(0.9 * n),
                            "(a) largest disagreement: maximum flip share (GT hits in ROI, 0.2-0.8 unknown)",
                            "(b) large disagreement: 90th percentile flip share (GT hits in ROI, 0.2-0.8 unknown)", "_maxp90_inbox_mixed")}
INBOX_RULES = {"max_p90_inbox", "max_p90_inbox_mixed"}
MIXED_RULES = {"max_p90_inbox_mixed"}
UNK_MAX_MIXED = 0.80             # upper bound of the UNKNOWN share for max_p90_inbox_mixed
INBOX_MIN = 0.50                 # validity condition of max_p90_inbox
MACARONS = "/bsuscratch/jiahuizhang/projects/occupancy/MAGICIAN/data/Macarons++/"
CARD = REPO + "work_dirs/exp5_future_view/task0/preprocessing/scenes/{key}.json"
SENSOR_HW, SENSOR_FOV = (256, 456), 60.0
HDR_INBOX = ["gt_hits_unknown_n", "gt_hits_unknown_in_roi_share", "gt_hits_all_in_roi_share", "roi_lo", "roi_hi"]


def roi_box(d):
    """Scene ROI box (runtime frame): outdoor settings.json x 10; indoor scene-card box_m (z-up m) -> runtime y-up x 7."""
    if d["domain"] == "outdoor":
        sj = json.load(open(MACARONS + d["group"] + "/settings.json"))
        return 10.0 * np.asarray(sj["scene"]["x_min"], np.float64), 10.0 * np.asarray(sj["scene"]["x_max"], np.float64)
    b = np.asarray(json.load(open(CARD.format(key=d["group"])))["box_m"], np.float64)
    C = np.array([[x, y, z] for x in b[:, 0] for y in b[:, 1] for z in b[:, 2]])
    C = S_RT * np.stack([C[:, 0], C[:, 2], -C[:, 1]], 1)                        # = mp3d_sim.zup_m_to_rt
    return C.min(0), C.max(0)


def gt_hit_points(S):
    """Runtime world points of the GT next depth at the 64 x 114 scoring pixels (4r + 2, 4c + 2) of the 256 x 456 sensor."""
    H, W = SENSOR_HW
    i, j = np.repeat(np.arange(GH) * 4 + 2, GW), np.tile(np.arange(GW) * 4 + 2, GH)
    tn = np.tan(np.radians(SENSOR_FOV / 2))
    z = np.asarray(S["real_depth"], np.float64)
    xn, yn = (W / 2 - (j + 0.5)) / (H / 2), (H / 2 - (i + 0.5)) / (H / 2)      # PyTorch3D NDC (+x left, +y up), short side = 1
    V = np.stack([xn * tn * z, yn * tn * z, z], 1)
    return (V - np.asarray(S["T"], np.float64)[None]) @ np.asarray(S["R"], np.float64).T


def inbox_metrics(d, S):
    lo, hi = roi_box(d)
    P = gt_hit_points(S)
    inb = ((P >= lo) & (P <= hi)).all(1)
    v = np.asarray(S["real_valid"], bool)
    m = v & (S["cls"] == CLS_UNKNOWN)
    return {"gt_hits_unknown_n": int(m.sum()), "gt_hits_unknown_in_roi_share": float(inb[m].mean()) if m.any() else float("nan"),
            "gt_hits_all_in_roi_share": float(inb[v].mean()) if v.any() else float("nan"),
            "roi_lo": json.dumps([round(float(x), 4) for x in lo]), "roi_hi": json.dumps([round(float(x), 4) for x in hi])}


def inbox_ok(d):
    return bool(d.get("gt_hits_unknown_in_roi_share", float("nan")) >= INBOX_MIN)


def rank_and_select(states, rule="median_p90"):
    el = [d for d in states if d["eligible"]]
    el.sort(key=lambda d: (d["flip_share_on_unknown"], d["pool_order"]))
    n = len(el)
    for i, d in enumerate(el):
        d["rank"], d["n_eligible"], d["percentile_nearest_rank"] = i + 1, n, 100.0 * (i + 1) / n
    ra, rb = RULES[rule][0](n), RULES[rule][1](n)
    a, b = el[ra - 1], el[rb - 1]
    note = ""
    if b["group"] == a["group"]:
        for dist in range(1, n):
            cand = [r for r in (rb - dist, rb + dist) if 1 <= r <= n and el[r - 1]["group"] != a["group"]]
            if cand:
                rb2 = cand[0]                                    # lower rank first at equal distance
                note = (f"(b) target rank {rb} = {b['case']} shares the scene of (a); moved to the nearest rank of another scene: {rb2} "
                        f"(distance {dist})")
                b = el[rb2 - 1]
                break
    a["selected_as"] = RULES[rule][2]
    b["selected_as"] = RULES[rule][3]
    return el, a, b, {"rank_target_a": ra, "rank_target_b": rb, "adjustment": note}


def pool_stats(states, el):
    vals = np.asarray([d["flip_share_on_unknown"] for d in el])
    kn = sum(d["n_known"] for d in el)
    kn_same = sum(round(d["known_identical_share"] * d["n_known"]) for d in el if d["n_known"])
    kn_eq = sum(round(d["known_equal_t_known_share"] * d["n_known"]) for d in el if d["n_known"])
    loaded = [d for d in states if "n_known" in d]
    allk = sum(d["n_known"] for d in loaded)
    allk_same = sum(round(d["known_identical_share"] * d["n_known"]) for d in loaded if d["n_known"])
    st = [("n_states_pool", len(states), "states in the frozen pool"),
          ("n_missing", sum(1 for d in states if d.get("missing")), "states without data (indoor: replay not run yet)"),
          ("n_excluded_inside_mesh", sum(1 for d in states if d.get("exclusion")), "start or trajectory inside the mesh (sources 1-3)"),
          ("n_excluded_by_manifest_only", sum(1 for d in states if d.get("excluded_by_manifest_only")), "excluded by sources (1)/(2) alone"),
          ("n_guard_failed", sum(1 for d in states if not d.get("missing") and not d["guards_ok"]), "exactness guard false"),
          ("n_unknown_below_0.20", sum(1 for d in states if d.get("ineligible_reason", "").startswith("UNKNOWN")), "UNKNOWN-ray share < 0.20"),
          ("n_eligible", len(el), "eligible states (ranked)"),
          ("metric_definition", "flip_share_on_unknown", "share of UNKNOWN rays whose hit/no-hit differs among the 4 samples (fig4_scan.py)"),
          ("metric_median_eligible", float(np.median(vals)), "np.median over eligible states"),
          ("metric_p90_eligible", float(np.percentile(vals, 90)), "np.percentile(.., 90), linear interpolation"),
          ("metric_mean_eligible", float(vals.mean()), ""),
          ("metric_max_eligible", float(vals.max()), ""),
          ("metric_min_eligible", float(vals.min()), ""),
          ("flip_share_all_rays_median_eligible", float(np.median([d["flip_share_all_rays"] for d in el])), "same metric over all 7,296 rays"),
          ("visdiff_pair_share_on_unknown_median_eligible", float(np.median([d["visdiff_pair_share_on_unknown"] for d in el])),
           "m5 rule (hit differs or |dz| > 7 units), mean over the 6 sample pairs; descriptive only"),
          ("depth_spread_median_allhit_unknown_median_eligible", float(np.nanmedian([d["depth_spread_median_allhit_unknown"] for d in el])),
           "median over states of the per-ray max-min depth (runtime units) on UNKNOWN rays hit by all 4 samples"),
          ("known_rays_eligible", kn, "rays with cls != UNKNOWN in the eligible states"),
          ("known_rays_samples_identical_share_eligible", kn_same / kn if kn else float("nan"), "4 samples bitwise identical on known rays"),
          ("known_rays_samples_equal_t_known_share_eligible", kn_eq / kn if kn else float("nan"), "4 samples == t_known (known surface / empty) on known rays"),
          ("known_rays_samples_identical_share_all_loaded", allk_same / allk if allk else float("nan"), f"same over all {len(loaded)} loaded states"),
          ("states_with_all_known_rays_identical", sum(1 for d in loaded if not d["n_known"] or d["known_identical_share"] == 1.0), f"of {len(loaded)} loaded states")]
    return st


HDR = ["row_type", "domain", "case", "scene", "split", "start", "t", "pool_order", "eligible", "ineligible_reason", "exclusion", "rank", "n_eligible",
       "percentile_nearest_rank", "selected_as", "flip_share_on_unknown", "flip_share_on_unknown_jsonl", "flip_share_all_rays", "unknown_share", "n_unknown",
       "visdiff_pair_share_on_unknown", "pred_hit_share_on_unknown", "allhit_share_on_unknown", "depth_spread_median_allhit_unknown",
       "depth_spread_p90_allhit_unknown", "known_identical_share", "known_equal_t_known_share", "real_valid_share", "real_valid_share_on_unknown",
       "guards_ok", "guard_detail", "back_share_next", "back_share_cur", "back_share_hist_max", "pick", "n_legal", "d1_score_logged", "state_npz",
       "svc_dir", "stat_name", "stat_value", "stat_note"]


def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.6f}"
    return "" if v is None else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["outdoor", "indoor"], default="outdoor")
    ap.add_argument("--rule", choices=sorted(RULES), default="median_p90",
                    help="median_p90 = frozen rule (default); max_p90 = 2026-11-11 21:35; max_p90_inbox = 2026-11-11 22:15; "
                         "max_p90_inbox_mixed = 2026-11-11 23:00")
    a = ap.parse_args()
    states = pool(a.domain)
    ctx = outdoor_context() if a.domain == "outdoor" else None
    for d in states:
        if a.domain == "outdoor":
            annotate_outdoor(d, ctx)
            d["missing"] = False
        else:
            annotate_indoor(d)
        if d["missing"]:
            d.update(eligible=False, ineligible_reason="missing (no replay npz)")
            continue
        S = load_state(d)
        d.update(metrics(S))
        d["pick"] = S["pick"]
        if "flip_share_on_unknown_jsonl" in d:      # recomputed metric must equal the value the scan / replay wrote
            assert d["flip_share_on_unknown"] == d["flip_share_on_unknown_jsonl"], (d["case"], d["flip_share_on_unknown"], d["flip_share_on_unknown_jsonl"])
        why = []
        if d["exclusion"]:
            why.append("inside mesh")
        if not d["guards_ok"]:
            why.append("exactness guard failed")
        if d["unknown_share"] < UNK_MIN:
            why.insert(0, f"UNKNOWN share {d['unknown_share']:.3f} < {UNK_MIN}")
        if a.rule in INBOX_RULES:
            d.update(inbox_metrics(d, S))
            if not inbox_ok(d):
                why.append(f"GT hits on UNKNOWN rays inside the ROI box {d['gt_hits_unknown_in_roi_share']:.3f} < {INBOX_MIN:.2f}")
        if a.rule in MIXED_RULES and d["unknown_share"] > UNK_MAX_MIXED:
            why.append(f"UNKNOWN share {d['unknown_share']:.3f} > {UNK_MAX_MIXED:.2f} (mixed views only)")
        d["eligible"], d["ineligible_reason"] = not why, "; ".join(why)
    el, sa, sb, sel = rank_and_select(states, a.rule)
    st = pool_stats(states, el)
    # sensitivity: the same rule with the manifest-only exclusion (sources 1/2), reported, not used
    alt = [dict(d) for d in states]
    for d in alt:
        d.pop("selected_as", None)
        if not d.get("missing"):
            d["eligible"] = d["guards_ok"] and d["unknown_share"] >= UNK_MIN and not d.get("excluded_by_manifest_only")
            if a.rule in INBOX_RULES:
                d["eligible"] = d["eligible"] and inbox_ok(d)
            if a.rule in MIXED_RULES:
                d["eligible"] = d["eligible"] and d["unknown_share"] <= UNK_MAX_MIXED
    _, xa, xb, xsel = rank_and_select(alt, a.rule)
    st += [("selected_a", sa["case"], f"rank {sa['rank']}/{sa['n_eligible']} (target {sel['rank_target_a']}), flip {sa['flip_share_on_unknown']:.4f}"),
           ("selected_b", sb["case"], f"rank {sb['rank']}/{sb['n_eligible']} (target {sel['rank_target_b']}), flip {sb['flip_share_on_unknown']:.4f}"),
           ("selection_adjustment", sel["adjustment"] or "none", "different-scene rule"),
           ("sensitivity_manifest_only_selection", f"{xa['case']} | {xb['case']}",
            f"exclusion sources (1)/(2) only: N {xa['n_eligible']}; {xsel['adjustment'] or 'no adjustment'}")]
    if a.rule in INBOX_RULES:
        base = [d for d in states if not d.get("missing") and d["guards_ok"] and d["unknown_share"] >= UNK_MIN and not d["exclusion"]
                and (a.rule not in MIXED_RULES or d["unknown_share"] <= UNK_MAX_MIXED)]
        alt2 = [dict(d) for d in states]
        for d in alt2:
            d.pop("selected_as", None)
            if not d.get("missing"):
                d["eligible"] = (d["guards_ok"] and d["unknown_share"] >= UNK_MIN and not d["exclusion"]
                                 and d.get("gt_hits_all_in_roi_share", float("nan")) >= INBOX_MIN
                                 and (a.rule not in MIXED_RULES or d["unknown_share"] <= UNK_MAX_MIXED))
        _, ya, yb, ysel = rank_and_select(alt2, a.rule)
        st += [("n_excluded_gt_outside_roi", sum(1 for d in base if not inbox_ok(d)),
                f"eligible without the validity condition but GT hits on UNKNOWN rays < {INBOX_MIN:.2f} inside the ROI box"),
               ("validity_definition", "gt_hits_unknown_in_roi_share >= 0.50", "GT next-view hits on UNKNOWN rays inside the scene ROI box"),
               ("sensitivity_all_rays_inbox_selection", f"{ya['case']} | {yb['case']}",
                f"condition on ALL GT hits instead of UNKNOWN-ray hits: N {ya['n_eligible']}; {ysel['adjustment'] or 'no adjustment'}")]
    order = el + sorted([d for d in states if not d["eligible"]], key=lambda d: d["pool_order"])
    out = MAN + f"fig4_selection_{a.domain}{RULES[a.rule][4]}.csv"
    hdr = HDR + (HDR_INBOX if a.rule in INBOX_RULES else [])
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for d in order:
            gd = {k[6:]: d[k] for k in d if k.startswith("guard_")}
            row = dict(d, row_type="state", scene=d["group"], guard_detail=json.dumps(gd, sort_keys=True), state_npz=rel(state_npz(d)),
                       svc_dir=rel(os.path.dirname(svc_path(d, 0))), selected_as=d.get("selected_as", ""))
            w.writerow([fmt(row.get(h)) for h in hdr])
        for name, val, note in st:
            w.writerow([fmt({"row_type": "pool_stat", "domain": a.domain, "stat_name": name, "stat_value": val, "stat_note": note}.get(h)) for h in hdr])
    print(f"{a.domain}: pool {len(states)}, eligible {len(el)}")
    for name, val, note in st:
        print(f"  {name:52s} {fmt(val) if not isinstance(val, str) else val:>40s}  {note}")
    for d in (sa, sb):
        print(f"  {d['selected_as']}: {d['case']} rank {d['rank']}/{d['n_eligible']} p{d['percentile_nearest_rank']:.1f} flip {d['flip_share_on_unknown']:.4f} "
              f"unknown {d['unknown_share']:.3f} back next {d.get('back_share_next', float('nan')):.4f}")
    print("wrote", rel(out))


if __name__ == "__main__":
    main()
