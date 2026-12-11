"""EXP9 Table 4 -- planner-side core (the mechanism of experiments/exp6_v3/ablation_study/experiment_XA_multiscale_ray_scene/scripts/
planner_xa.py): experiments/exp6_v3/shared/planner_v3.install() (V3 planner patch: D100 fusion kept on the geometry, 4x grid as the
encoder input) with the model loader replaced by model_t4.load_core, which builds model_t4.V3ModelT4 for a checkpoint whose model_cfg
has a "cond" key and the frozen seen2scene.v3.model.V3Model otherwise (so V3-T0 final.pt runs through this chain unchanged:
regression). The loaded variant is written to stderr (planner log) as one "T4_MODEL {...}" line. Nothing else of the planner changes.
Requires experiments/exp6_v3/shared (planner_v3) and experiments/exp5_future_view/task1/scripts (v2_plan_core) on sys.path."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_t4 as MT4  # noqa: E402


class T4Core:
    def __init__(self, ckpt_path, device, expect_sha=None, steps=10):
        self.model, self.pred, self.ckpt_sha = MT4.load_core(ckpt_path, device, steps, expect_sha)
        self.dev, self.ckpt = device, ckpt_path
        sys.stderr.write("T4_MODEL " + json.dumps({"ckpt": ckpt_path, "sha256": self.ckpt_sha, **MT4.describe(self.model)}) + "\n")


def install():
    import planner_v3 as PV3
    PC = PV3.install()
    PC.Core = T4Core
    return PC
