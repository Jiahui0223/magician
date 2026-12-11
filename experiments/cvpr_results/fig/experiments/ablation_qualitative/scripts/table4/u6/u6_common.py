"""Table 4 Unseen-6 fixed states (2026-11-16): shared paths + job list from configs/table4_u6_fixed_set.json (frozen)."""
import json
import os

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
CFG = os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "ablation_qualitative", "configs", "table4_u6_fixed_set.json")
W6 = os.path.join(R, "work_dirs", "cvpr_results", "exp9_ablation_qualitative", "table4", "fixed_u6")
F_W = os.path.join(R, "work_dirs", "exp6_v3", "ablation_study", "experiment_F_stochastic_coverage_decision")
F_SCRIPTS = os.path.join(R, "experiments", "exp6_v3", "ablation_study", "experiment_F_stochastic_coverage_decision", "scripts")
T4_SCRIPTS = os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "ablation_qualitative", "scripts", "table4")
EP_DIR = os.path.join(R, "work_dirs", "cvpr_results", "table1", "episodes", "V3-DV2-KSV")
GROUP = "u6_lr1"


def episodes():
    return json.load(open(CFG))["episodes"]


def jobs(new_only=False):
    """f_run / t4_fixed job tuples: (tag, ("conf", (scene, start, states)))."""
    return [(f"conf_{e['scene']}_s{e['start']}", ("conf", (e["scene"], e["start"], e["states"]))) for e in episodes()
            if not (new_only and e["reuse_experiment_F"])]
