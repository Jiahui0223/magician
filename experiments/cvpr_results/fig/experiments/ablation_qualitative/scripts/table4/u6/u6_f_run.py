"""Experiment F's f_run.py (unchanged) for the Unseen-6 episodes that are NOT reused: path hooks only (oracle + claims root = W6,
output = W6/states). Usage: python u6_f_run.py [--only TAG] [--tmax T] [--out DIR]"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import u6_common as U  # noqa: E402

sys.path.insert(0, U.F_SCRIPTS)
import f_run as FR  # noqa: E402

FR.W = U.W6
FR.OUT = os.path.join(U.W6, "states")
FR.jobs = lambda a: U.jobs(new_only=os.environ.get("U6_ALL") != "1")      # U6_ALL=1: regression on a reused episode
os.makedirs(os.path.join(U.W6, "claims"), exist_ok=True)
if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--out" not in argv:
        argv += ["--out", FR.OUT]
    sys.argv = [sys.argv[0], "--set", "confirm"] + argv
    FR.main()
