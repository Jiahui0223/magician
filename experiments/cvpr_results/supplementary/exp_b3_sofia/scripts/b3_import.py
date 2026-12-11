"""B3 -- canonical per-episode record (CPU) for the sofia_church runs and the launcher regression, same format and checks as
fig/experiments/closed_loop/scripts/import_episodes.py (101 executed keys, 101-value official curve, metrics cov_official ==
episode curve, official_equal_stored), written to work_dirs/cvpr_results/supplementary/episodes/<MODEL>/<scene>_s<k>.json.
Ours models additionally: planner hello reports the V3-T0 sha and the requested rep.
V3-T0-D1-B3REG (barts s0 through b3_launch.py) must equal the Table 1 V3-T0-D1 record bitwise; on a mismatch the record is
written with bitwise_equal_table1 false and cl/B3_REGRESSION_FAIL is created (the B3 queue then stops claiming sofia jobs).
Usage: python b3_import.py MODEL SCENE START"""
import json
import os
import sys
import time

import yaml

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
CLD = os.path.join(REPO, "experiments", "cvpr_results", "fig", "experiments", "closed_loop")
W = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "cl")
EPI = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "episodes")
T1EPI = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "episodes")
T0_SHA = "7ed0ddd72bb91d1e8c6563f3192201c24a49fe862b49d2387ea8770915145ab6"
OURS = {"V3-T0-D1": 0, "V3-T0-D1-B3REG": 0, "V3-T0-D1-REP1": 1, "V3-T0-D1-REP2": 2, "V3-T0-DV2": 0}
GROUP = {"MAG-B": "MAG-B", "RANDOM": "random", "MACARONS": "macarons", "SCONE": "scone", "FISHERRF": "FisherRF"}


def paths(m, s, k):
    if m in OURS:
        tag = f"V2M_{s}_s{k}_r{OURS[m]}"
        return os.path.join(W, "closed_loop", m, "V2M", "episodes", f"ep_{tag}.json"), os.path.join(W, "metrics", m, "V2M", f"{tag}.json")
    g = GROUP[m]
    tag = f"{g}_{s}_s{k}_r0"
    if m == "FISHERRF":
        root = os.path.join(W, "closed_loop", m, f"{s}_s{k}")
        return os.path.join(root, "episodes", f"ep_{tag}.json"), os.path.join(root, "metrics", g, f"{tag}.json")
    if m == "SCONE":
        return os.path.join(W, "closed_loop", m, "episodes", f"ep_{tag}.json"), os.path.join(W, "metrics", m, g, f"{tag}.json")
    return os.path.join(W, "closed_loop", m, g, "episodes", f"ep_{tag}.json"), os.path.join(W, "metrics", m, g, f"{tag}.json")


def main():
    m, s, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
    ep_p, mt_p = paths(m, s, k)
    ep, mt = json.load(open(ep_p)), json.load(open(mt_p))
    assert len(ep["executed_keys"]) == 101 and len(ep["coverage"]) == 101 and ep["moves"] == 100, ep_p
    assert mt["cov_official"] == ep["coverage"] and mt.get("official_equal_stored") is True, mt_p
    assert len(mt["cov_mono"]) == 101
    split = {x["local_id"]: x["split"] for x in yaml.safe_load(open(os.path.join(CLD, "SCENE_REGISTRY.yaml")))["scenes"]}
    rec = {"model": m, "scene": s, "start": k, "split": split[s], "coverage_official": ep["coverage"], "coverage_mono": mt["cov_mono"],
           "executed_keys": ep["executed_keys"], "source": "supplementary_b3_run", "protocol": "M-protocol v1.1 (b3_launch.py hooks)",
           "episode_file": os.path.relpath(ep_p, REPO), "metrics_file": os.path.relpath(mt_p, REPO), "n_hover": ep.get("n_hover", 0),
           "runtime_s": ep.get("seconds_this_process", ep.get("seconds_total")), "imported": time.strftime("%F %T")}
    if m in OURS:
        hello = ep["planner_hello"][0]
        assert hello["ckpt_sha256"] == T0_SHA and int(hello["rep"]) == OURS[m], (hello["ckpt_sha256"], hello["rep"])
        rec.update(rep=OURS[m], ckpt_sha256=T0_SHA, planner_hello=hello)
    if m == "V3-T0-D1-B3REG":
        t1 = json.load(open(os.path.join(T1EPI, "V3-T0-D1", f"{s}_s{k}.json")))
        ok = t1["coverage_official"] == rec["coverage_official"] and t1["executed_keys"] == rec["executed_keys"]
        rec["bitwise_equal_table1"] = ok
        if not ok:
            open(os.path.join(W, "B3_REGRESSION_FAIL"), "w").write(f"{s} s{k} {time.strftime('%F %T')}\n")
        print("B3_REGRESSION", "BITWISE_OK" if ok else "MISMATCH", s, k)
    p = os.path.join(EPI, m, f"{s}_s{k}.json")
    if os.path.exists(p):
        if json.load(open(p))["coverage_official"] != rec["coverage_official"]:
            raise SystemExit(f"STOP: existing record differs {p}")
        print("exists", m, s, k)
        return
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(rec, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)
    print("written", m, s, k)


if __name__ == "__main__":
    main()
