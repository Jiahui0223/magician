"""Fig. 2, Stage 1 / 2 model internals of one real state (seen2scene env, 1 GPU, frozen V3-T0 EMA@40000, read-only).

Replays the stored records 0..t of a Table 1 V3-T0-D1 episode with the planner's D100 fusion, then runs the frozen model exactly
through the planner-side interface (V3Predictor) for the legal candidates of that step and stores what the figure needs:
  latent      mu [16, X8, Y8, Z8] + valid8 / band8 / free8                      (3D VAE encoder output = the flow condition)
  per view    the 11 deterministic projection channels, the 64 ray-feature channels, the M_unknown mask, the rays (o, d, t_cap),
              t_known, K = 4 decoded first-hit distances, and for the executed candidate the decoded depth after every Euler step
Planner-exact: latent of the last refresh step t_r (R10) and the frozen noise keys of t_r, i.e. the samples the closed loop scored.
Output: work_dirs/cvpr_results/figs/fig2/model/<scene>_s<k>_t<t>.npz"""
import argparse, os, sys
import numpy as np
import torch
from seen2scene import PROJECT_ROOT
from seen2scene.futureview import geometry as G
from seen2scene.futureview import model as M
from seen2scene.v3 import model as V3
from seen2scene.v3 import predictor as V3P
from seen2scene.v3 import partial_tsdf as PT
from seen2scene.futureview import predictor as PR
from seen2scene.futureview import rays as RY

REPO = str(PROJECT_ROOT)
EXP5 = os.path.join(REPO, "experiments", "exp5_future_view")
for p in (os.path.join(EXP5, "task3_full_depth_p1", "scripts"), os.path.join(EXP5, "task1", "scripts"), os.path.join(REPO, "experiments", "exp3b_macaronspp_transfer")):
    sys.path.insert(0, p)
import v2_plan_core as PC  # noqa: E402
import v2_common as LC  # noqa: E402
import p1_full as PF  # noqa: E402
import m_common as MC  # noqa: E402
import t5_diagnostic as TD  # noqa: E402

RUN = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "g3", "closed_loop", "outdoor", "V3-T0-D1", "V2M")
CKPT = os.path.join(REPO, "work_dirs", "exp6_v3", "task0_vae", "checkpoints", "final.pt")
SHA = "7ed0ddd72bb91d1e8c6563f3192201c24a49fe862b49d2387ea8770915145ab6"

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="neuschwanstein"); ap.add_argument("--start", type=int, default=1); ap.add_argument("--t", type=int, default=4)
ap.add_argument("--K", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--cand", type=int, default=-1, help="candidate to trace (-1 = the executed one); another candidate writes <state>_c<cand>.npz")
a = ap.parse_args()
dev = torch.device("cuda")
svc = lambda t: MC.load_service_record(os.path.join(RUN, "svc", f"V2M_{a.scene}_s{a.start}_r0", f"svc_{a.scene}_s{a.start}_t{t}.npz"))  # noqa: E731
fr, dims, dom, win = TD.scene_geometry(a.scene)
fu = PF.P1FusionFull(fr, dims, dom, device=dev)
model, pred, sha = V3P.load_core(CKPT, dev, 10, SHA)
# planner-exact inputs: the latent of the last refresh step t_r = 10 * (t // 10) (R10) and the frozen noise keys of t_r
t_r = 10 * (a.t // 10)
for t in range(a.t + 1):
    fu.integrate_record(svc(t))
    if t == t_r:
        h = pred.encode(PT.pack_grid(PT.aggregate_fusion(fu)))
rec, nxt = svc(a.t), np.asarray(svc(a.t + 1)["pose_idx"])
geo = PC.Geometry.from_fusion(fr, dims, dom, fu, dev)
views = [geo.view(R, T) for R, T in zip(rec["legal_R"], rec["legal_T"])]
(cond, mem), m_unk = pred.cond(h, [(v["o"], v["d"], v["tcap"], v["pr"]) for v in views])
eps = PR.noise(dev, a.K, lambda kk: RY.sha_seed(LC.seed_key(a.scene, a.start, 0, t_r, kk)))
b, y = pred.sample((cond, mem), m_unk, eps)                                       # [V, K, R]
executed = int(np.flatnonzero((np.asarray(rec["legal_idx"]) == nxt[None]).all(1))[0])
pick = executed if a.cand < 0 else a.cand
TAG = "" if pick == executed else f"_c{pick}"
t_dec = torch.stack([G.decode(b[m], y[m], v["o"], v["d"], v["pr"], geo.struct, geo.domain)[0] for m, v in enumerate(views)])   # [V, K, R] model units
# Euler trajectory of the executed candidate (same integration as V3.sample, states kept)
v = views[pick]
x = eps * m_unk[pick][None, None]
traj = []
with torch.no_grad():
    for i in range(11):
        bb, yy = M.unpad_rays(x)[:, 0], M.unpad_rays(x)[:, 1]
        traj.append(torch.stack([G.decode(bb, yy, v["o"], v["d"], v["pr"], geo.struct, geo.domain)[0].float(), bb.float(), yy.float()]))
        if i == 10:
            break
        tau = torch.full((x.shape[0],), i / 10, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.velocity(x, tau, cond[pick][None].expand(a.K, -1, -1, -1))
        x = (x + out.float() / 10) * m_unk[pick][None, None]
traj = torch.stack(traj)                                                       # [11, 3 (t, b, y), K, R]
print("final Euler state equals pred.sample:", float((M.unpad_rays(x)[:, 0] - b[pick]).abs().max()), float((M.unpad_rays(x)[:, 1] - y[pick]).abs().max()))
np_ = lambda z: z.detach().float().cpu().numpy()  # noqa: E731
out = os.path.join(REPO, "work_dirs", "cvpr_results", "figs", "fig2", "model")
os.makedirs(out, exist_ok=True)
o_rt = np.stack([fr.model_to_runtime(np_(w["o"])[None].astype(np.float64))[0] for w in views])
d_rt = np.stack([MC.to_y_up(np_(w["d"]).astype(np.float64)) for w in views])       # unit directions, y-up runtime
np.savez_compressed(os.path.join(out, f"{a.scene}_s{a.start}_t{a.t}{TAG}.npz"), executed=executed,
                    mu=np_(h["mu"][0]), valid8=np_(h["valid8"][0, 0]), band8=np_(h["band8"][0, 0]), free8=np_(h["free8"][0, 0]), ext=np_(h["ext"]),
                    cond=np_(cond).astype(np.float16), m_unk=np_(m_unk) > 0, pick=pick, legal_idx=np.asarray(rec["legal_idx"]),
                    legal_R=np.asarray(rec["legal_R"]), legal_T=np.asarray(rec["legal_T"]), o_runtime=o_rt, d_runtime=d_rt.astype(np.float32),
                    tcap=np.stack([np_(w["tcap"]) for w in views]), dz=np.stack([np_(w["dz"]) for w in views]),
                    t_known=np.stack([np_(w["pr"]["t_known"]) for w in views]), cls=np.stack([np_(w["pr"]["cls"]) for w in views]).astype(np.int8),
                    t_dec=np_(t_dec), b=np_(b), y=np_(y), traj=np_(traj), k_M=fr.k_M, bmin_y=fr.bmin_y, bmax_y=fr.bmax_y, ckpt_sha=sha, t_r=t_r,
                    n_points=model.rays.n, cell4_runtime=4 * 0.011 * fr.k_M)
print("mu", tuple(h["mu"].shape), "cond", tuple(cond.shape), "views", len(views), "pick", pick, rec["legal_idx"][pick], "unknown rays of pick", int(m_unk[pick].sum()),
      "| hit share of the K samples (pick):", [round(float(torch.isfinite(t_dec[pick, k]).float().mean()), 3) for k in range(a.K)], "sha ok", sha == SHA)
