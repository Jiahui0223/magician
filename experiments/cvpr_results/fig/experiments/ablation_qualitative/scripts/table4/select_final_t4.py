"""EXP9 Table 4 -- checkpoint selection of one finished arm: parameterised copy of experiments/exp6_v3/shared/select_final.py with the
rule UNCHANGED (seen2scene.v3.trainer.selection_score, protocol.md v1.0 §3 of EXP6 V3): score(step) = ES_in(step) / ES_in(5k) +
ES_out(step) / ES_out(5k) over the evaluated steps >= 5k (VALSEL and S-c only, no evaluation scene), minimum wins, ties -> the later
step. The chosen EMA is copied to <W>/checkpoints/final.pt (+ final.json with the scores, sha256 and the early-stop flag); a published
final.pt is never overwritten. Differences to the original: the paths are parameters, the early-stop flag reads train_v3.json from
the trainer's CFG_DIR (the same frozen file), the chosen EMA's model_cfg must carry the arm's cond, and final.json also records the
V3-T0 reference selection (T0: chosen EMA@40000, early stopping not triggered).
Usage: python select_final_t4.py ARM [--root W] [--run RUN_DIR] [--dry]
  W default   work_dirs/cvpr_results/exp9_ablation_qualitative/table4/<ARM>;  RUN_DIR default  <W>/runs/main (with RUN_DIR/train.log)"""
import hashlib
import json
import os
import shutil
import sys
import time

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, R)
sys.path.insert(0, HERE)
import torch  # noqa: E402

from seen2scene.v3 import trainer as T  # noqa: E402

import model_t4 as MT4  # noqa: E402


def arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


arm = sys.argv[1]
if arm not in MT4.ARMS:
    sys.exit(f"ARM must be one of {sorted(MT4.ARMS)}")
dry = "--dry" in sys.argv
W = os.path.abspath(arg("--root", f"{R}/work_dirs/cvpr_results/exp9_ablation_qualitative/table4/{arm}"))
run = os.path.abspath(arg("--run", f"{W}/runs/main"))
ev = [json.loads(x) for x in open(f"{run}/eval.jsonl")]
sc = T.selection_score(ev)
if not sc:
    sys.exit("no evaluated step >= 5000")
best = min(sc.values()); step = max(k for k, v in sc.items() if v == best)       # ties -> later step
src = f"{run}/ema_{step:06d}.pt"
log = [json.loads(x) for x in open(f"{run}/log.jsonl")]
budget = json.load(open(f"{T.CFG_DIR}/train_v3.json"))["steps"]
t0_ref = json.load(open(f"{R}/work_dirs/exp6_v3/task0_vae/checkpoints/final.json"))
info = {"arm": arm, "rule": "min over steps >= 5000 of ES_in/ES_in(5k) + ES_out/ES_out(5k); ties -> later step",
        "scores": {str(k): v for k, v in sorted(sc.items())}, "chosen_step": step, "chosen_score": best,
        "last_logged_step": log[-1]["step"], "evaluated_steps": [e["step"] for e in ev], "source": src,
        "early_stopped": log[-1]["step"] < budget, "budget_steps": budget, "ema_at_budget_exists": os.path.exists(f"{run}/ema_{budget:06d}.pt"),
        "t0_reference": {k: t0_ref[k] for k in ("chosen_step", "chosen_score", "last_logged_step", "early_stopped", "sha256")},
        "time": time.strftime("%F %T")}
ck = torch.load(src, map_location="cpu")
if MT4.cond_of(ck["model_cfg"]) != MT4.ARMS[arm] or "cond" not in ck["model_cfg"]:
    sys.exit(f"{src}: model_cfg cond {ck['model_cfg'].get('cond')} != arm {arm} {MT4.ARMS[arm]}")
info["model_cfg_cond"] = ck["model_cfg"]["cond"]
del ck
print(json.dumps({k: v for k, v in info.items() if k != "scores"}, indent=1)); print("scores", {k: round(v, 4) for k, v in sc.items()})
if dry:
    sys.exit(0)
tl = open(f"{run}/train.log").read().splitlines()
if not any(x.startswith("EXIT 0 ") for x in tl):
    sys.exit("train.log has no 'EXIT 0' line -- the run has not finished cleanly; nothing published")
os.makedirs(f"{W}/checkpoints", exist_ok=True)
dst = f"{W}/checkpoints/final.pt"
if os.path.exists(dst):
    sys.exit(f"{dst} exists -- the selection is frozen once published; remove it by hand if this is a deliberate redo")
shutil.copy2(src, dst + ".tmp"); os.replace(dst + ".tmp", dst)
info["sha256"] = hashlib.sha256(open(dst, "rb").read()).hexdigest()
json.dump(info, open(f"{W}/checkpoints/final.json", "w"), indent=1)
print("published", dst, info["sha256"][:16])
