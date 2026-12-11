"""EXP8-R2 micro child, indoor RAYSCOUT (seen2scene env): the frozen EXP7 d_in_planner.py chain with r2_micro_ours.install() on the
inner score_state (inserted where eff_in_prof_planner.py inserts its timers, before d_policy captures orig_score)."""
import os
import sys

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
sys.path.insert(0, os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "mp3d_uav", "scripts"))
sys.path.insert(0, os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "efficiency", "exp8_r2", "scripts"))
import d_in_planner as DIP  # noqa: E402
import r2_micro_ours as MO  # noqa: E402

if __name__ == "__main__":
    sys.stderr.write(f"V3_CKPT={DIP.PV3.ckpt_override()}\n")
    sys.stderr.write(f"T3_P1_MODE={DIP.PF.patch()}\n")
    DIP.PV3.install()
    import v2_plan_core as PC
    MO.install(PC, DIP.DP.HP)
    card = sys.argv[sys.argv.index("--card") + 1]
    sys.argv += ["--scene", card]
    DIP.DP.install(os.environ["D_POLICY"])
    del sys.argv[-2:]
    DIP.install_once_capture()
    DIP.P23.main()
