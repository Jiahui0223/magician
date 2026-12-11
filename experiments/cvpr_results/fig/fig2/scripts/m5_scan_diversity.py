"""Fig. 2: scan real decision steps for how much the K = 4 depth hypotheses differ (seen2scene env, 1 GPU, read-only).

Exact planner inputs at every step of the stored V3-T0-D1 episodes (D100 fusion, latent of the last refresh step, frozen noise keys,
frozen score_state); for every legal candidate: share of rays whose hit / no-hit outcome differs between samples, mean pairwise depth
difference (no hit counted at the sensor range), share of M_unknown rays. Used to choose a figure state where the hypotheses are
visibly different, and to report how typical that is.
Output: work_dirs/cvpr_results/figs/fig2/scan/<scene>_s<k>.jsonl"""
import argparse, json, os, sys
import numpy as np
import torch
from seen2scene import PROJECT_ROOT
from seen2scene.futureview import predictor as PR
from seen2scene.futureview import rays as RY
from seen2scene.v3 import partial_tsdf as PT

REPO = str(PROJECT_ROOT)
X = os.path.join(REPO, "experiments")
for p in (os.path.join(X, "exp5_future_view", "task3_full_depth_p1", "scripts"), os.path.join(X, "exp5_future_view", "task1", "scripts"),
          os.path.join(X, "exp3b_macaronspp_transfer"), os.path.join(X, "exp6_v3", "shared"), os.path.join(X, "exp4_multiworld_belief", "ablation_study", "abl_1", "common")):
    sys.path.insert(0, p)
import v2_plan_core as PC  # noqa: E402
import v2_common as LC  # noqa: E402
import p1_full as PF  # noqa: E402
import m_common as MC  # noqa: E402
import t5_diagnostic as TD  # noqa: E402
import planner_v3 as PV3  # noqa: E402
import abl_common as AC  # noqa: E402

RUN = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "g3", "closed_loop", "outdoor", "V3-T0-D1", "V2M")
CKPT = os.path.join(REPO, "work_dirs", "exp6_v3", "task0_vae", "checkpoints", "final.pt")
ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="neuschwanstein"); ap.add_argument("--starts", type=int, nargs="+", default=[0, 1, 2, 3, 4]); ap.add_argument("--tmax", type=int, default=99)
a = ap.parse_args()
dev = torch.device("cuda")
core = PV3.V3Core(CKPT, dev, "7ed0ddd72bb91d1e8c6563f3192201c24a49fe862b49d2387ea8770915145ab6")
fr, dims, dom, win = TD.scene_geometry(a.scene)
z0 = AC.z0_of(a.scene)
od = os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "scan")
os.makedirs(od, exist_ok=True)
for k in a.starts:
    log = {r["t"]: r for r in map(json.loads, open(os.path.join(RUN, "planner_logs", f"pl_V2M_{a.scene}_s{k}_r0.steps.jsonl")))}
    fu = PF.P1FusionFull(fr, dims, dom, device=dev)
    h = eps = None
    with open(os.path.join(od, f"{a.scene}_s{k}.jsonl"), "w") as f:
        for t in range(a.tmax + 1):
            rec = MC.load_service_record(os.path.join(RUN, "svc", f"V2M_{a.scene}_s{k}_r0", f"svc_{a.scene}_s{k}_t{t}.npz"))
            fu.integrate_record(rec)
            if t % 10 == 0:
                h = core.pred.encode(PT.pack_grid(PT.aggregate_fusion(fu)))
                eps = PR.noise(dev, 4, lambda kk: RY.sha_seed(LC.seed_key(a.scene, k, 0, t, kk)))
            if len(rec["legal_R"]) == 0:
                continue
            geo = PC.Geometry.from_fusion(fr, dims, dom, fu, dev)
            out, _, views = PC.score_state(core, geo, h, rec["legal_R"], rec["legal_T"], eps, z0, keep_hits=True)
            zb, mk = np.asarray(rec["zbuf"]), np.asarray(rec["mask"], bool)
            row = {"start": k, "t": t, "pick": log[t]["choice"]["pick"], "obs_in_range": float(((zb < 70) & mk).mean()), "obs_far": float(((zb >= 70) & mk).mean()), "cands": []}
            for m, v in enumerate(views):
                tt = out["hits"][m]["t"]
                dep = torch.where(torch.isfinite(tt), tt.double() * fr.k_M * v["dz"], torch.full_like(v["dz"], 70.0)[None].expand_as(tt).double()).clamp(max=70.0)
                fin = torch.isfinite(tt)
                pair = torch.stack([(dep[i] - dep[j]).abs().mean() for i in range(4) for j in range(i + 1, 4)]).mean()
                row["cands"].append({"flip": float((fin.any(0) & ~fin.all(0)).float().mean()), "pair_l1": float(pair), "unknown": float((v["pr"]["cls"] == 0).float().mean()),
                                     "hit": float(fin.float().mean()), "score": float(log[t]["scores"][m])})
            f.write(json.dumps(row) + "\n"); f.flush()
            del geo, out, views
    del fu
    torch.cuda.empty_cache()
    print("done start", k, flush=True)
