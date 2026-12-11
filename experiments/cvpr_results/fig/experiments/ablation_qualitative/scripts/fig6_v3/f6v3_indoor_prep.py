"""EXP9 Fig. 6 v3 indoor candidates -- mesh preparation (magician env, CPU only).  Usage:  $PY -I -B f6v3_indoor_prep.py
Runs scripts/fig6_v2/f6v2_prep.py UNCHANGED (GT domain D, bitwise GT re-sampling check, OBJ-face matching, per-face texture
atlas, ceiling cut, transfer statistics) on work_dirs/.../fig6_v3_indoor/v3_indoor_cases.csv with its directories pointed there."""
import sys

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
sys.path.insert(0, REPO + "experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/fig6_v2")
import f6v2_prep as P2  # noqa: E402

D = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v3_indoor/"

if __name__ == "__main__":
    P2.SEL, P2.MASKS, P2.OUT = D + "v3_indoor_cases.csv", D, D + "mesh/"
    sys.argv = sys.argv[:1]
    P2.main()
