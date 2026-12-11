"""EXP9 Figure 5 timing -- exclusive-GPU replay of the 14 V3-T0-D1 trajectories (start 0) through the Table 3 planner variants, with the
frozen EXP8 driver (efficiency/scripts/eff_replay.py) via the EXP8-R2 wrapper (source root from the canonical record). Identical
input states for every variant; decisions differ from the recorded ones for variants other than K4D2 (expected: only compute time is
measured). Methods OURS-K{1,4}D{1,2}: frozen table3/kd_out_planner.py exactly as in EXP8; OURS-K{2,8}D{1,2}: the kd9 copy (allowed K
set {1,2,4,8}, otherwise identical; swapped on the subprocess command line).
Usage: python r9_replay_out.py --method OURS-K2D1 --src V3-T0-D1 --scene S --start 0 --tmax 100 --out DIR"""
import os
import subprocess
import sys

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "efficiency", "scripts"))
sys.path.insert(0, os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "efficiency", "exp8_r2", "scripts"))
import eff_replay as ER  # noqa: E402
import r2_replay_out as R2  # noqa: E402

ER.OURS.update({"OURS-K2D1": ("2", "1"), "OURS-K2D2": ("2", "2"), "OURS-K8D1": ("8", "1"), "OURS-K8D2": ("8", "2")})
_Popen = subprocess.Popen


def Popen(cmd, *a, **k):
    if isinstance(cmd, list):
        cmd = [os.path.join(HERE, "kd9_out_planner.py") if isinstance(x, str) and os.path.basename(x) == "kd_out_planner.py" else x for x in cmd]
    return _Popen(cmd, *a, **k)


if __name__ == "__main__":
    a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    if ER.OURS.get(a["--method"], ("0",))[0] in ("2", "8"):
        subprocess.Popen = Popen
    ER.SRC[a["--src"]] = R2.resolve(a["--src"], a["--scene"], int(a["--start"]))
    ER.main()
