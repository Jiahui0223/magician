"""Table 4 t4r1_fixed.py (LR1, unchanged) on the 30 Unseen-6 episodes: path hooks only (F rows from W6/states, oracle from W6),
output group u6_lr1 of the Table 4 fixed-state root. Usage: python u6_t4r1.py [--group G] [--only TAG] [--tmax T]"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import u6_common as U  # noqa: E402

sys.path.insert(0, U.T4_SCRIPTS)
import t4r1_fixed as T4R  # noqa: E402

CT = T4R.CT
CT.FR.W = U.W6
CT.FW = os.path.join(U.W6, "states")
CT.FR.jobs = lambda a: U.jobs()
CT.run_outdoor = T4R.run_outdoor_lr1
if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--group" not in argv:
        argv += ["--group", U.GROUP]
    sys.argv = [sys.argv[0], "--set", "confirm", "--ckpts", "T0,T4E,T4L"] + argv
    T4R.T4F.main()
