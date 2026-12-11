"""Supplementary GT-depth upper bound (protocol DGT-v1) -- Macarons++ planner child (seen2scene env).
= experiment D d_out_planner.py (t24_v2_out_planner under p1_full.patch() b2, planner_v3.install(), d_policy.install(D_POLICY)) with ONE
addition: dgt_hook.install(DGT_MODE, DGT_DIR) right before d_policy.install, so d_policy's captured `orig_score` is the GT wrapper."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
X = os.path.join(REPO, "experiments")
EXP5 = os.path.join(X, "exp5_future_view")
sys.path.insert(0, os.path.join(EXP5, "task2", "scripts"))
import t24_v2_out_planner as P24  # noqa: E402

sys.path.insert(0, os.path.join(EXP5, "task3_full_depth_p1", "scripts"))
sys.path.insert(0, os.path.join(X, "exp6_v3", "shared"))
sys.path.insert(0, os.path.join(X, "exp6_v3", "ablation_study", "experiment_D_h3_lookahead", "scripts"))
sys.path.insert(0, HERE)
import p1_full as PF  # noqa: E402
import planner_v3 as PV3  # noqa: E402
import d_policy as DP  # noqa: E402
import dgt_hook as GH  # noqa: E402

if __name__ == "__main__":
    sys.stderr.write(f"V3_CKPT={PV3.ckpt_override()}\n")
    sys.stderr.write(f"T3_P1_MODE={PF.patch()}\n")
    PV3.install()
    GH.install(os.environ["DGT_MODE"], os.environ["DGT_DIR"])
    DP.install(os.environ["D_POLICY"])
    P24.main()
