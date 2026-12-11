"""Shared loaders for the supplementary tables / figures (CPU). Every curve comes from a validated record (official replay checked).
Outdoor (Macarons++, 100 moves, official coverage, 101 values): Table 1 canonical records (V3-T0-D1 = Seen2Map, MAG-B, MACARONS, RANDOM),
  SCONE (scone_baseline outdoor), FisherRF-full f1c4 (fisherrf_reproduction closed_loop_f1c4) on the 14 scenes; St. Sofia and the
  supplementary variants (V3-T0-D1-REP1 / -REP2, V3-T0-DV2) from work_dirs/cvpr_results/supplementary/episodes.
Indoor (MP3D-150, 150 moves, C_obs, 151 values): EXP7 records (OURS, MAG-B, RANDOM), SCONE indoor, FisherRF-full f1c4 indoor
  (the same sources and checks as fig/scripts/make_compare_full_v2.py). MACARONS has no indoor runner (Table 1 "–").
Units and metrics follow Table 1 v4: mean over the starts of a scene / level first, then mean over scenes / levels."""
import csv
import glob
import json
import os
import sys

import numpy as np

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
sys.path.insert(0, os.path.join(R, "experiments", "cvpr_results", "fig", "scripts"))
import cvpr_lib as L  # noqa: E402

SUPP_EPI = os.path.join(R, "work_dirs", "cvpr_results", "supplementary", "episodes")
SC = os.path.join(R, "work_dirs", "cvpr_results", "scone_baseline")
FRF = os.path.join(R, "work_dirs", "cvpr_results", "fisherrf_reproduction", "full")
EXP7 = os.path.join(R, "work_dirs", "cvpr_results", "exp7", "episodes", "mp3d150")
FRF_IN_CSV = os.path.join(R, "experiments", "cvpr_results", "fisherrf_reproduction", "results", "indoor_full_f1c4_episodes.csv")

SCENES14 = list(L.SCENE_ORDER)
SCENES15 = SCENES14 + ["sofia_church"]
UNSEEN6 = ["alhambra", "neuschwanstein", "eiffel", "bridge", "barts", "sestino_museum"]
MAG_SEEN = ["colosseum", "pantheon"]
TRAIN6 = [s for s in SCENES14 if L.SPLIT[s] == "train"]
OUT_GROUPS = {"Unseen-6": UNSEEN6, "Unseen-7": UNSEEN6 + ["sofia_church"], "MAG-seen-2": MAG_SEEN, "Train-6": TRAIN6,
              "Strict-3": ["alhambra", "neuschwanstein", "bridge"], "All-14": SCENES14, "All-15": SCENES15}
OUT_METHODS = ["RANDOM", "SCONE", "MACARONS", "FISHERRF", "MAG-B", "V3-T0-D1"]
IN_METHODS = ["RANDOM", "SCONE", "FISHERRF", "MAG-B", "V3-T0-D1"]
NAME = {"RANDOM": "Random Walk", "SCONE": "SCONE", "MACARONS": "MACARONS", "FISHERRF": "FisherRF (Full)", "MAG-B": "MAGICIAN",
        "V3-T0-D1": "Seen2Map (Ours)", "V3-T0-D1-REP1": "Seen2Map rep 1", "V3-T0-D1-REP2": "Seen2Map rep 2", "V3-T0-DV2": "Seen2Map + D-v2"}
SHORT = {"alhambra": "Alhambra", "neuschwanstein": "Neuschwanstein", "eiffel": "Eiffel Tower", "bridge": "Manhattan Bridge", "barts": "St Barts",
         "sestino_museum": "Sestino Museum", "sofia_church": "St. Sofia", "colosseum": "Colosseum", "pantheon": "Pantheon", "dunnottar": "Dunnottar",
         "bannerman": "Bannerman", "redeemer": "Christ the Redeemer", "liberty": "Statue of Liberty", "pisa": "Pisa", "fushimi": "Fushimi"}
OUT_K = [("AUC", 20), ("AUC", 50), ("AUC", 100), ("Cov", 20), ("Cov", 50), ("Cov", 100)]
IN_K = [("AUC", 20), ("AUC", 50), ("AUC", 150), ("Cov", 20), ("Cov", 50), ("Cov", 150)]
HDR_OUT = ["AUC@20", "AUC@50", "AUC@100", "Cov@20", "Cov@50", "Final@100"]
HDR_IN = ["AUC@20", "AUC@50", "AUC@150", "Cov@20", "Cov@50", "Final@150"]


def metric(c, kind, T):
    c = np.asarray(c, float)
    return float(np.trapz(c[:T + 1]) / T) if kind == "AUC" else float(c[T])


def _supp(m, scenes=None):
    out = {}
    for f in glob.glob(os.path.join(SUPP_EPI, m, "*.json")):
        r = json.load(open(f))
        if scenes is None or r["scene"] in scenes:
            out[(r["scene"], int(r["start"]))] = np.asarray(r["coverage_official"], float)
    return out


def outdoor():
    """{method: {(scene, start): curve[101]}} incl. St. Sofia; extra variants REP1 / REP2 / DV2 (14 scenes + St. Sofia)."""
    cv = {}
    for m in ("V3-T0-D1", "MAG-B", "MACARONS", "RANDOM"):
        cv[m] = {k: np.asarray(r["coverage_official"], float) for k, r in L.load(m).items()}
    cv["SCONE"], cv["FISHERRF"] = {}, {}
    for s in SCENES14:
        for k in range(5):
            ep = json.load(open(os.path.join(SC, "outdoor", "closed_loop", "episodes", f"ep_scone_{s}_s{k}_r0.json")))
            mt = json.load(open(os.path.join(SC, "outdoor", "metrics", "scone", f"scone_{s}_s{k}_r0.json")))
            assert mt["official_equal_stored"] is True and mt["cov_official"] == ep["coverage"]
            cv["SCONE"][(s, k)] = np.asarray(ep["coverage"], float)
            d = os.path.join(FRF, "outdoor", "closed_loop_f1c4", f"{s}_s{k}")
            ep = json.load(open(os.path.join(d, "episodes", f"ep_FisherRF_{s}_s{k}_r0.json")))
            mt = json.load(open(os.path.join(d, "metrics", "FisherRF", f"FisherRF_{s}_s{k}_r0.json")))
            assert mt["official_equal_stored"] is True and mt["cov_official"] == ep["coverage"]
            cv["FISHERRF"][(s, k)] = np.asarray(ep["coverage"], float)
    for m in OUT_METHODS:
        cv[m].update(_supp(m, {"sofia_church"}))
    for m in ("V3-T0-D1-REP1", "V3-T0-D1-REP2", "V3-T0-DV2"):
        cv[m] = _supp(m)
    cv["V3-T0-D1-REP0"] = {k: v for k, v in cv["V3-T0-D1"].items()}
    for m, d in cv.items():
        assert all(len(c) == 101 for c in d.values()), m
    return cv


def indoor():
    """({method: {(level, start): curve[151]}}, {level: 'HO' | 'VALSEL'})"""
    cv, split = {}, {}
    for m, d in (("V3-T0-D1", "OURS"), ("MAG-B", "MAG-B"), ("RANDOM", "RANDOM")):
        cv[m] = {}
        for f in glob.glob(os.path.join(EXP7, d, "*.json")):
            r = json.load(open(f))
            assert r["valid"] is True and len(r["coverage"]) == 151
            cv[m][(r["scene_id"], int(r["start_id"]))] = np.asarray(r["coverage"], float)
            split[r["scene_id"]] = r["split"]
    keys = sorted(cv["V3-T0-D1"])
    frf_rows = {r["tag"]: r for r in csv.DictReader(open(FRF_IN_CSV))}
    cv["SCONE"], cv["FISHERRF"] = {}, {}
    for lv, st in keys:
        tag = f"{lv}_S{st}"
        d = os.path.join(SC, "indoor", "closed_loop", "SCONE", tag)
        v = json.load(open(os.path.join(d, "validation.json")))
        c = np.asarray(json.load(open(os.path.join(d, "episode.json")))["coverage"], float)
        assert v.get("valid") is True and len(c) == 151 and np.array_equal(c, np.asarray(v["coverage"], float)), tag
        cv["SCONE"][(lv, st)] = c
        c2 = np.asarray(json.load(open(os.path.join(FRF, "indoor", "closed_loop_f1c4", "FisherRF-full", tag, "episode.json")))["coverage"], float)
        assert tag in frf_rows and len(c2) == 151 and abs(np.trapz(c2) / 150 - float(frf_rows[tag]["AUC@150"])) < 1e-5, tag
        cv["FISHERRF"][(lv, st)] = c2
    return cv, split


def unit_table(cv, units, keys):
    """{unit: {label: mean over that unit's starts}} for units with all their starts present (outdoor 5, indoor 2)."""
    out = {}
    for u in units:
        ks = sorted(k for k in cv if k[0] == u)
        if not ks:
            continue
        out[u] = {f"{a}@{T}": float(np.mean([metric(cv[k], a, T) for k in ks])) for a, T in keys}
        out[u]["_n"] = len(ks)
    return out


def boot_ci(v, n=10000, seed=0):
    v = np.asarray(v, float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else None, None, None
    b = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ---------------------------------------------------------------- MP3D floor labels (user 2026-11-23)
# MP3D scans have no human-readable names (.house name / label fields are '-'). All supplementary tables / figures use the
# abbreviation of supplementary Fig. 2 v2: first five characters of the scan id + MP3D level index ("oLBMN L2"); the floors shown in
# the main paper (Fig. 3) carry the paper's name in brackets. The 5-character prefixes are unique over the 11 MP3D houses used.
PAPER_SCENE = {"oLBMNvg9in8_L2": "Scene 1",     # main Fig. 3 'MP3D Scene 1' (start 50), HO-12
               "8194nk5LbLH_L0": "Scene 2"}     # main Fig. 3 'MP3D Scene 2' (start 19), VALSEL house (not in HO-12)


def mp3d_short(level):
    scan, idx = level.rsplit("_L", 1)
    return f"{scan[:5]} L{int(idx)}"


def mp3d_label(level):
    return mp3d_short(level) + (f" ({PAPER_SCENE[level]})" if level in PAPER_SCENE else "")


def mp3d_names(levels_in_order):
    """SUPERSEDED (kept only so make_table1_v10.py still runs): 'House k, floor j' names of Table 1 v10, replaced the same day by
    mp3d_label (user 2026-11-23: use the Fig. 2 v2 abbreviations)."""
    houses, names = [], {}
    for lv in levels_in_order:
        scan, idx = lv.rsplit("_L", 1)
        if scan not in houses:
            houses.append(scan)
        names[lv] = f"House {houses.index(scan) + 1}, floor {int(idx) + 1}"
    return names, [(i + 1, s) for i, s in enumerate(houses)]
