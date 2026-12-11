"""EXP8-R2 micro child, outdoor RAYSCOUT (seen2scene env): the frozen kd_out_planner.py chain (p1_full.patch b2, planner_v3.install,
kd_policy.install(D_POLICY, KD_K), t24_v2_out_planner main) with r2_micro_ours.install() on the inner score_state, inserted at the
same place where eff_prof_planner.py inserts its timers (before kd_policy/d_policy captures orig_score)."""
import os
import sys

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
sys.path.insert(0, os.path.join(R, "experiments", "cvpr_results", "fig", "scripts", "table3"))
sys.path.insert(0, os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "efficiency", "exp8_r2", "scripts"))
import kd_out_planner as KO  # noqa: E402  (module imports only; its __main__ block is not executed)
import r2_micro_ours as MO  # noqa: E402

if __name__ == "__main__":
    sys.stderr.write(f"V3_CKPT={KO.PV3.ckpt_override()}\n")
    sys.stderr.write(f"T3_P1_MODE={KO.PF.patch()}\n")
    KO.PV3.install()
    import v2_plan_core as PC
    MO.install(PC, KO.KD.DP.HP)
    KO.KD.install(os.environ["D_POLICY"], os.environ["KD_K"])
    KO.P24.main()
