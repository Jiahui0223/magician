"""Fig. 2, Stage 2 / 3 data: EXACT replay of one decision step of a Table 1 V3-T0-D1 episode (seen2scene env, 1 GPU, read-only).

Same inputs as the planner child at that step: records 0..t fused with the D100 fusion, latent h of the last refresh step
t_r = 10 * (t // 10) (R10: the encoder is refreshed every 10 steps), the K = 4 noise maps of the frozen seed keys of t_r, the frozen
score_state, the D1 rule (h_policy.h3_scores with lambda 0, depth 2: per-sample union of the novel cells of c1 and each second-step
neighbour, mean over samples, max over the neighbours). Checks: 4x grid hash of t_r = the planner log; D1 scores = the planner log.
Stored for the figure: per legal candidate and sample the decoded first-hit depth and the novel points (runtime frame) the planner
counted, the best second-step pose of every candidate with its novel points, the logged scores, the real depth observed after
executing the chosen view (record t + 1).
Output: work_dirs/cvpr_results/figs/fig2/model/<scene>_s<k>_t<t>_replay.npz"""
import argparse, hashlib, json, os, sys
import numpy as np
import torch
from seen2scene import PROJECT_ROOT
from seen2scene.futureview import geometry as G
from seen2scene.futureview import predictor as PR
from seen2scene.futureview import rays as RY
from seen2scene.v3 import partial_tsdf as PT

REPO = str(PROJECT_ROOT)
X = os.path.join(REPO, "experiments")
for p in (os.path.join(X, "exp5_future_view", "task3_full_depth_p1", "scripts"), os.path.join(X, "exp5_future_view", "task1", "scripts"),
          os.path.join(X, "exp3b_macaronspp_transfer"), os.path.join(X, "exp6_v3", "shared"), os.path.join(X, "exp6_v3", "H", "scripts"),
          os.path.join(X, "exp4_multiworld_belief", "ablation_study", "abl_1", "common")):
    sys.path.insert(0, p)
import v2_plan_core as PC  # noqa: E402
import v2_common as LC  # noqa: E402
import p1_full as PF  # noqa: E402
import m_common as MC  # noqa: E402
import t5_diagnostic as TD  # noqa: E402
import planner_v3 as PV3  # noqa: E402
import h_policy as HP  # noqa: E402
import abl_common as AC  # noqa: E402

RUN = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "g3", "closed_loop", "outdoor", "V3-T0-D1", "V2M")
CKPT = os.path.join(REPO, "work_dirs", "exp6_v3", "task0_vae", "checkpoints", "final.pt")
SHA = "7ed0ddd72bb91d1e8c6563f3192201c24a49fe862b49d2387ea8770915145ab6"
CFG = {"eps_cov": 1.0, "cell_size": 1.0, "c2_chunk": 16}

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="neuschwanstein"); ap.add_argument("--start", type=int, default=1); ap.add_argument("--t", type=int, default=4)
a = ap.parse_args()
dev = torch.device("cuda")
s, k, t = a.scene, a.start, a.t
svc = lambda i: MC.load_service_record(os.path.join(RUN, "svc", f"V2M_{s}_s{k}_r0", f"svc_{s}_s{k}_t{i}.npz"))  # noqa: E731
log = [json.loads(l) for l in open(os.path.join(RUN, "planner_logs", f"pl_V2M_{s}_s{k}_r0.steps.jsonl"))]
step = [r for r in log if r["t"] == t][0]
t_r = int(step["t_r"])
core = PV3.V3Core(CKPT, dev, SHA)
fr, dims, dom, win = TD.scene_geometry(s)
fu = PF.P1FusionFull(fr, dims, dom, device=dev)
z = np.load(os.path.join(REPO, "work_dirs", "exp6_v3", "H", "pose_tables", f"{s}.npz"))
HP.STATE["pose"] = {"lut": {tuple(int(x) for x in r): j for j, r in enumerate(z["idx"])}, "R": z["R"], "T": z["T"], "C": z["C"], "grid": json.loads(str(z["grid"]))}
h = eps = None
for i in range(t + 1):
    rec = svc(i)
    HP.capture(rec)
    fu.integrate_record(rec)
    if i == t_r:
        packed = PT.pack_grid(PT.aggregate_fusion(fu))
        sha_c = hashlib.sha256(packed.cpu().numpy().tobytes()).hexdigest()
        ref = [r for r in log if r["t"] == t_r][0]["refresh"]["coarse_sha256"]
        print("4x grid of t_r =", t_r, "equals the planner log:", sha_c == ref)
        h = core.pred.encode(packed)
        eps = PR.noise(dev, 4, lambda kk: RY.sha_seed(LC.seed_key(s, k, 0, t_r, kk)))
geo = PC.Geometry.from_fusion(fr, dims, dom, fu, dev)
z0 = AC.z0_of(s)
out, tm, views = PC.score_state(core, geo, h, rec["legal_R"], rec["legal_T"], eps, z0, keep_hits=True)
K = 4
sets = [[HP.value_cov(out["hits"][m]["t"][q], v, geo, z0, CFG) for q in range(K)] for m, v in enumerate(views)]
one = np.asarray([[float(x[1].sum()) for x in row] for row in sets]).mean(1)
score, info = HP.h3_scores(core, geo, h, rec["legal_R"], rec["legal_T"], eps, z0, sets, one, 0.0, 2, PC.score_state, CFG, {})
logged = np.asarray(step["scores"])
print("D1 scores replay :", np.round(score, 2)); print("D1 scores logged :", np.round(logged, 2))
print("max |replay - logged| =", float(np.abs(score - logged).max()), "| pick replay", int(np.argmax(score)), "logged", step["choice"]["pick"])


def novel_points(tt, v):
    """Points behind h_policy.value_cov: in-domain predicted hits farther than eps_cov from every observed S10 point -> (xyz runtime, weight, depth)."""
    hit = torch.isfinite(tt)
    p = v["o"][None] + v["d"] * torch.where(hit, tt, torch.zeros_like(tt))[:, None]
    ijk = torch.floor(p / 0.011).long()
    for ax in range(3):
        ijk[:, ax] = ijk[:, ax].clamp(0, geo.dims[ax] - 1)
    hit = hit & geo.domain[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    sel = torch.nonzero(hit)[:, 0]
    if sel.numel() == 0:
        return np.zeros((0, 5), np.float32)
    pr = geo.fr.model_to_runtime(p[sel].double().cpu().numpy())
    dist, _ = HP.obs_tree().query(pr, k=1, distance_upper_bound=CFG["eps_cov"])
    nov = ~np.isfinite(dist)
    zz = (tt[sel].double() * float(geo.fr.k_M) * v["dz"][sel].double()).cpu().numpy()
    return np.concatenate([pr[nov], np.minimum((zz[nov] / z0) ** 2, 1.0)[:, None], zz[nov][:, None]], 1).astype(np.float32)


np_ = lambda x: x.detach().float().cpu().numpy()  # noqa: E731
pick = int(step["choice"]["pick"])
save = {"scores_replay": score, "scores_logged": logged, "one_step": one, "pick": pick, "t_r": t_r, "z0": z0, "k_M": fr.k_M,
        "legal_idx": np.asarray(rec["legal_idx"]), "legal_R": np.asarray(rec["legal_R"]), "legal_T": np.asarray(rec["legal_T"]), "legal_center": np.asarray(rec["legal_center"]),
        "t_dec": np.stack([np_(out["hits"][m]["t"]) for m in range(len(views))]), "dz": np.stack([np_(v["dz"]) for v in views]),
        "t_known": np.stack([np_(v["pr"]["t_known"]) for v in views]), "cls": np.stack([np_(v["pr"]["cls"]) for v in views]).astype(np.int8),
        "obs_points": np.concatenate(HP.STATE["obs"]).astype(np.float32)}
for m, v in enumerate(views):
    for q in range(K):
        save[f"novel_{m}_{q}"] = novel_points(out["hits"][m]["t"][q], v)
# best second-step pose of every candidate (the pair the D1 score of c1 comes from) + its novel points
P = HP.STATE["pose"]
best = [tuple(r["best_c2"]) if r["best_c2"] else None for r in info["per_c1"]]
save["best_c2_idx"] = np.asarray([b if b else (-1,) * 5 for b in best])
need = sorted({b for b in best if b})
o2, _, v2 = PC.score_state(core, geo, h, [P["R"][P["lut"][c]] for c in need], [P["T"][P["lut"][c]] for c in need], eps, z0, keep_hits=True)
for m, b in enumerate(best):
    if b:
        j = need.index(b)
        save[f"c2_R_{m}"], save[f"c2_T_{m}"], save[f"c2_C_{m}"] = P["R"][P["lut"][b]], P["T"][P["lut"][b]], P["C"][P["lut"][b]]
        for q in range(K):
            save[f"novel2_{m}_{q}"] = novel_points(o2["hits"][j]["t"][q], v2[j])
nxt = svc(t + 1)
save.update(next_zbuf=np.asarray(nxt["zbuf"], np.float32), next_mask=np.asarray(nxt["mask"], bool), next_R=np.asarray(nxt["R"]), next_T=np.asarray(nxt["T"]),
            next_is_pick=bool((np.asarray(nxt["pose_idx"]) == np.asarray(rec["legal_idx"])[pick]).all()))
dep = save["t_dec"] * fr.k_M * save["dz"][:, None]
fin = np.isfinite(dep)
div = [float(np.nanmean(np.where(fin[m].all(0), dep[m].std(0), np.nan))) for m in range(len(views))]
flip = [float((fin[m].any(0) & ~fin[m].all(0)).mean()) for m in range(len(views))]
print("per candidate: one-step value", np.round(one, 1), "| depth std across K (runtime units)", np.round(div, 2), "| share of rays where hit / no-hit differs", np.round(flip, 3))
print("novel points of the pick per sample:", [len(save[f"novel_{pick}_{q}"]) for q in range(K)], "| best c2 of the pick:", best[pick], "| next view is the pick:", save["next_is_pick"])
od = os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "model")
np.savez_compressed(os.path.join(od, f"{s}_s{k}_t{t}_replay.npz"), **save)
