"""Supplementary closed loops -- canonical per-episode record (CPU), same format and checks as
fig/experiments/closed_loop/scripts/import_episodes.py, written to work_dirs/cvpr_results/supplementary/episodes/<MODEL>/<scene>_s<k>.json
(never into table1/episodes). Extra checks: planner hello reports the V3-T0 checkpoint sha and the requested rep.
Model V3-T0-D1-REP0 is the A1 smoke: its curve and executed keys must equal the Table 1 V3-T0-D1 record bitwise; on a mismatch
the record is still written (bitwise_equal_table1 false), SMOKE_A1_FAIL and STOP files for REP1 / REP2 are created, exit 0 (no retry).
Usage: python supp_import.py MODEL SCENE START REP"""
import json
import os
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CL = os.path.join(REPO, "experiments", "cvpr_results", "fig", "experiments", "closed_loop")
W = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "cl")
EPI = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "episodes")
T1EPI = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "episodes")
T0_SHA = "7ed0ddd72bb91d1e8c6563f3192201c24a49fe862b49d2387ea8770915145ab6"
PROTO = {"V3-T0-D1-REP0": "e_sim.py --family d --policy d1 (D-v1) rep 0", "V3-T0-D1-REP1": "e_sim.py --family d --policy d1 (D-v1) rep 1",
         "V3-T0-D1-REP2": "e_sim.py --family d --policy d1 (D-v1) rep 2", "V3-T0-DV2": "E3 e3_sim.py --dv2 full rep 0",
         "V3-T0-DEPTH3-B3": "sim_out_d.py --policy d2 (D-v1: depth 3, beam 3, lambda 0), V3-T0",
         "V3-T0-DEPTH4-B3": "sim_out_d.py --policy d4 (D-v1: depth 4, beam 3, lambda 0), V3-T0",
         "V3-T0-DEPTH5-B3": "sim_out_d.py --policy d5 (PD-v1 pd_config.yaml: depth 5, beam 3, lambda 0), V3-T0",
         "V3-T0-D1-GTOFF": "sim_out_dgt.py --policy d1 --mode off (DGT-v1 regression: side channel, model predictions)",
         "V3-T0-D1-GT": "sim_out_dgt.py --policy d1 --mode on (DGT-v1: GT first-surface depth replaces the generated samples, D-v1 d1)",
         "V3-T0-DEPTH1-GT": "sim_out_dgt.py --policy depth1 --mode on (DGT-v1: GT depth, KD-v1 depth1 = one-step)"}


def main():
    m, s, k, rep = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    g = "V2M"
    tag = f"{g}_{s}_s{k}_r{rep}"
    ep_p = os.path.join(W, "closed_loop", m, g, "episodes", f"ep_{tag}.json")
    mt_p = os.path.join(W, "metrics", m, g, f"{tag}.json")
    ep, mt = json.load(open(ep_p)), json.load(open(mt_p))
    assert len(ep["executed_keys"]) == 101 and len(ep["coverage"]) == 101 and ep["moves"] == 100, ep_p
    assert mt["cov_official"] == ep["coverage"], mt_p
    assert len(mt["cov_mono"]) == 101
    hello = ep["planner_hello"][0]
    assert hello["ckpt_sha256"] == T0_SHA, hello["ckpt_sha256"]
    assert int(hello["rep"]) == rep and int(ep["rep"]) == rep, (hello["rep"], ep["rep"])
    split = {x["local_id"]: x["split"] for x in yaml.safe_load(open(os.path.join(CL, "SCENE_REGISTRY.yaml")))["scenes"]}
    rec = {"model": m, "scene": s, "start": k, "rep": rep, "split": split[s], "coverage_official": ep["coverage"],
           "coverage_mono": mt["cov_mono"], "executed_keys": ep["executed_keys"], "ckpt_sha256": hello["ckpt_sha256"],
           "planner": PROTO[m], "planner_hello": hello, "source": "supplementary_run",
           "episode_file": os.path.relpath(ep_p, REPO), "metrics_file": os.path.relpath(mt_p, REPO), "n_hover": ep.get("n_hover", 0),
           "host": ep.get("host"), "runtime_s": ep.get("seconds_this_process"),
           "eval_protocol": "M-protocol frozen simulator (exp3b m_t6_sim) + t25_out_cov official/mono", "imported": time.strftime("%F %T")}
    if m == "V3-T0-D1-GTOFF":                                            # DGT-v1 regression: must equal Table 1 V3-T0-D1 bitwise
        t1 = json.load(open(os.path.join(T1EPI, "V3-T0-D1", f"{s}_s{k}.json")))
        ok = t1["coverage_official"] == rec["coverage_official"] and t1["executed_keys"] == rec["executed_keys"]
        rec["bitwise_equal_table1"] = ok
        if not ok:
            open(os.path.join(W, "DGT_REGRESSION_FAIL"), "w").write(f"{s} s{k} {time.strftime('%F %T')}\n")
        print("DGT_REGRESSION", "BITWISE_OK" if ok else "MISMATCH", s, k)
    if m == "V3-T0-D1-REP0":
        t1 = json.load(open(os.path.join(T1EPI, "V3-T0-D1", f"{s}_s{k}.json")))
        ok = t1["coverage_official"] == rec["coverage_official"] and t1["executed_keys"] == rec["executed_keys"]
        rec["bitwise_equal_table1"] = ok
        if not ok:
            open(os.path.join(W, "SMOKE_A1_FAIL"), "w").write(f"{s} s{k} {time.strftime('%F %T')}\n")
            for r in ("V3-T0-D1-REP1", "V3-T0-D1-REP2"):
                open(os.path.join(W, f"STOP_{r}"), "w").write("A1 smoke mismatch\n")
        print("A1_SMOKE", "BITWISE_OK" if ok else "MISMATCH", s, k)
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
