#!/bin/bash
# EXP9 Table 3 regression / smoke run of the kd9 chain (magician env; uses the GPU in CUDA_VISIBLE_DEVICES).
# Usage: t9_smoke.sh K DEPTH SCENE START MOVES NAME [REF_MODEL]
#   REF_MODEL given -> compare executed keys (and simulator coverage) step by step with the canonical Table 1 / Table 3 record.
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
K=$1; DEP=$2; S=$3; ST=$4; MV=$5; NAME=$6; REF=$7
O=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/regression/$NAME
mkdir -p $O
MG="env -u LD_PRELOAD -u PYTHONPATH -u T3_CKPT -u V4_P1_MODE -u V3_CKPT -u V4_CKPT /bsuscratch/jiahuizhang/envs/magician/bin/python"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "start $(date '+%F %T') $(hostname -s) gpu $CUDA_VISIBLE_DEVICES worker $WORKER_ID: K=$K depth=$DEP $S s$ST moves=$MV"
t0=$(date +%s)
$MG $R/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table3_k/sim_out_kd9.py --v3-ckpt $R/work_dirs/exp6_v3/task0_vae/checkpoints/final.pt \
  --k $K --depth $DEP --noise 0 --group V2M --scene $S --start $ST --moves $MV --root $O > $O/sim.log 2>&1
rc=$?
echo "sim rc=$rc $(( $(date +%s) - t0 ))s"
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python - <<PY
import json, glob, os
o="$O"; ep=json.load(open(glob.glob(o+"/episodes/ep_*.json")[0]))
pk=[]
for f in glob.glob(o+"/planner_logs/*.steps.jsonl"):
    for l in open(f):
        s=json.loads(l); pk.append(s.get("peak_mem_gb") or 0)
res={"name":"$NAME","K":$K,"depth":$DEP,"scene":"$S","start":$ST,"moves":$MV,"n_steps":len(ep["steps"]),"planner_peak_mem_gb":max(pk) if pk else None,
     "kd":ep["planner_hello"].get("planner",{}).get("kd") if isinstance(ep.get("planner_hello"),dict) else None,
     "decision_s_mean":sum(st["decide_wall_s"] for st in ep["steps"] if st.get("decide_wall_s"))/max(1,sum(1 for st in ep["steps"] if st.get("decide_wall_s")))}
ref="$REF"
if ref:
    scene, start = "$S", int("$ST")
    r=json.load(open(f"$R/work_dirs/cvpr_results/table1/episodes/{ref}/{scene}_s{start}.json"))
    n=len(ep["executed_keys"]); res["ref"]=ref
    res["executed_keys_equal"]=f'{sum(a==b for a,b in zip(ep["executed_keys"], r["executed_keys"][:n]))}/{n}'
    re_=json.load(open(r["episode_file"]))
    res["sim_coverage_max_abs_diff"]=max(abs(a-b) for a,b in zip(ep["coverage"], re_["coverage"][:len(ep["coverage"])]))
json.dump(res, open(o+"/result.json","w"), indent=1); print(json.dumps(res))
PY
