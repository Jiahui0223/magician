"""EXP9 Fig. 6 v3 -- mesh preparation (magician env, CPU only).  Usage:  $PY -I -B f6v3_prep.py

Runs the v2 preparation scripts/fig6_v2/f6v2_prep.py UNCHANGED (GT domain D, GT-point / mesh alignment checks, texture inputs,
transfer statistics) on the v3 case list work_dirs/.../fig6_v3/v3_cases.csv, with its input / output directories pointed at
fig6_v3/.  Cases whose masks are bitwise identical to v2 (asserted by f6v3_masks.py) reuse the v2 mesh files through symlinks.
"""
import csv
import json
import os
import sys

REPO = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/"
EXP9 = REPO + "experiments/cvpr_results/fig/experiments/ablation_qualitative/"
sys.path.insert(0, EXP9 + "scripts/fig6_v2")
import f6v2_prep as P2  # noqa: E402

V2 = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v2/"
V3 = REPO + "work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v3/"


def main():
    P2.SEL, P2.MASKS, P2.OUT = V3 + "v3_cases.csv", V3, V3 + "mesh/"
    os.makedirs(P2.OUT, exist_ok=True)
    same = json.load(open(V3 + "f6v3_masks_summary.json"))["v2_cases_bitwise_identical"]
    todo = []
    for r in csv.DictReader(open(P2.SEL)):
        name = P2.case_name(r)
        if same.get(name) and os.path.exists(V2 + "mesh/" + name + ".npz"):
            for suf in (".npz", "_prep.json"):
                dst = P2.OUT + name + suf
                if not os.path.lexists(dst):
                    os.symlink(V2 + "mesh/" + name + suf, dst)
            print(name, "-> v2 mesh files (symlink)", flush=True)
        else:
            todo.append(name)
    sys.argv = [sys.argv[0]] + todo
    P2.main()


if __name__ == "__main__":
    main()
