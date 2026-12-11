"""EXP8-R2 micro child, indoor MAGICIAN (magician env, run with -I): the frozen task0 magician_planner_grid.py main with
r2_micro_mag.install() on the official core (micro-benchmarks after the real plan at MICRO_STEPS; decisions unchanged)."""
import os
import sys

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
sys.path.insert(0, os.path.join(R, "experiments", "exp5_future_view", "task0", "magician_comparison", "adapters"))
sys.path.insert(0, os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "efficiency", "exp8_r2", "scripts"))
import magician_planner_grid as MPG  # noqa: E402
import r2_micro_mag as MM  # noqa: E402

if __name__ == "__main__":
    MM.install(MPG.CORE)
    MPG.main()
