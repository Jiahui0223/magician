"""EXP8-R2 micro driver (magician env). Runs the frozen EXP8 replay drivers (eff_replay.py outdoor / eff_in_replay.py indoor, via the
R2 wrappers) but swaps the planner child script for the R2 micro child (same chain + micro-benchmarks at MICRO_STEPS). The swap is
done on the command list given to subprocess.Popen (basename match), so every other argument and environment variable is the
frozen one. MICRO_STEPS / MICRO_N / MICRO_OUT are passed through the environment.
Usage: python r2_micro_drive.py out|in <the r2_replay_out.py / r2_replay_in.py arguments>"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SWAP = {"kd_out_planner.py": "r2_micro_planner_out.py", "t24_mag_out_planner.py": "r2_micro_mag_out.py",
        "d_in_planner.py": "r2_micro_planner_in.py", "magician_planner_grid.py": "r2_micro_mag_in.py"}
_Popen = subprocess.Popen


def Popen(cmd, *a, **k):
    if isinstance(cmd, list):
        cmd = [os.path.join(HERE, SWAP[os.path.basename(x)]) if isinstance(x, str) and os.path.basename(x) in SWAP else x for x in cmd]
        sys.stderr.write("MICRO child: " + " ".join(str(x) for x in cmd[:4]) + "\n")
    return _Popen(cmd, *a, **k)


if __name__ == "__main__":
    subprocess.Popen = Popen
    kind = sys.argv.pop(1)
    sys.path.insert(0, HERE)
    if kind == "out":
        import r2_replay_out as W
        import runpy
        runpy.run_path(os.path.join(HERE, "r2_replay_out.py"), run_name="__main__")
    else:
        import runpy
        runpy.run_path(os.path.join(HERE, "r2_replay_in.py"), run_name="__main__")
