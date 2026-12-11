"""EXP8-R2 -- outdoor replay driver (magician env). Thin wrapper around the frozen EXP8 driver ../../scripts/eff_replay.py (unchanged):
the only addition is that the SOURCE trajectory root is resolved from the canonical Table 1 record
(work_dirs/cvpr_results/table1/episodes/<SRC>/<scene>_s<k>.json -> episode_file), because the MAG-B episodes of 6 scenes were
imported from the EXP5 Task 2 run root and the EXP8 driver only knew the Table 1 run roots.
Same planner children, same JSON-lines protocol, same per-step fields as EXP8.
Usage: python r2_replay_out.py --method OURS-K4D2|OURS-K4D2-PROF|MAG-B --src V3-T0-D1|MAG-B --scene S --start K --tmax 100 --out DIR"""
import json
import os
import sys

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
sys.path.insert(0, os.path.join(R, "experiments", "cvpr_results", "fig", "experiments", "efficiency", "scripts"))
import eff_replay as ER  # noqa: E402

GROUP = {"V3-T0-D1": "V2M", "MAG-B": "MAG-B"}


def resolve(src, scene, start):
    rec = json.load(open(os.path.join(R, "work_dirs", "cvpr_results", "table1", "episodes", src, f"{scene}_s{start}.json")))
    root = os.path.dirname(os.path.dirname(os.path.join(R, rec["episode_file"])))          # <root>/episodes/ep_*.json -> <root>
    grp = GROUP[src]
    tag = ER.LC.tag(grp, scene, start, 0)
    assert os.path.isdir(os.path.join(root, "svc", tag)), (root, tag)
    return root, grp


if __name__ == "__main__":
    a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import r2_claim
    r2_claim.claim_or_exit(os.path.join(a["--out"], a["--method"], f"{a['--src']}_{a['--scene']}_s{a['--start']}"))
    ER.SRC[a["--src"]] = resolve(a["--src"], a["--scene"], int(a["--start"]))
    print(json.dumps({"src_root": ER.SRC[a["--src"]][0]}), flush=True)
    ER.main()
