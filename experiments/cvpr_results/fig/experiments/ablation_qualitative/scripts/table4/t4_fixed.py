"""EXP9 Table 4 V2 -- fixed-state prediction + decision evaluation of the three RayForge conditioning arms (seen2scene env, 1 GPU per
process; offline, GT only to score) through the UNCHANGED Experiment CT evaluator
(experiments/exp6_v3/ablation_study/experiment_CT_continued_training/scripts/ct_fixed.py: same replayed states, candidates, K = 4 noise keys,
truth, per-camera metrics, planner scores). Three hooks, all in this file (no frozen file is modified):
  1. cores     planner_t4.T4Core (model_t4.load_core): V3ModelT4 for the ablation checkpoints (model_cfg.cond), V3Model for T0 / T1
  2. planner   outdoor D1 = the Table 4 closed-loop planner: after CT's install (D1 + D-v2 'full') the D-v2 mode is set to 'off'
               (dv2.py: 'off' -> value_cov is the frozen function -> D1 bitwise). --dv2 full keeps CT's D-v2 (regression R1 only).
               Indoor: CT's frozen H0 one-step DistP1 path (D1 has no indoor entry point).
  3. fair ES   per camera, the trainer's definition (seen2scene/v3/eval_dev.eval_samples): on labelled UNKNOWN rays, arc-length position of
               the first hit in voxels (no hit -> end of the UNKNOWN arc), ES = mean_k RMS(l_k - l*) - sum_{i != j} RMS(l_i - l_j) / (2K(K-1));
               samples b / y taken from the planner's own hits (the same predictions that are scored), labels = geometry.encode_labels.
Regressions: R1 (--dv2 full, A_40K = V3-T1): two-step scores == Experiment F rows bitwise (CT's own check); R2 (--dv2 off, A_40K) on the
e3 states (V3-D1-H3-NORISK = T1 + D1 closed-loop trajectories): planner scores == that episode's planner log (D1) bitwise.
Output work_dirs/cvpr_results/exp9_ablation_qualitative/table4/fixed/states/<group>/<tag>.jsonl (CT row format + es fields).
Usage: python t4_fixed.py --set indoor|explore|confirm --group G --ckpts T0,T4E,T4L [--dv2 off|full] [--only TAG] [--tmax T]"""
import argparse
import json
import os
import sys
import time

R = "/bsuscratch/jiahuizhang/projects/occupancy/seen2scene"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(R, "experiments", "exp6_v3", "ablation_study", "experiment_CT_continued_training", "scripts"))
import ct_fixed as CT  # noqa: E402

sys.path.insert(0, HERE)
import planner_t4 as P4  # noqa: E402

C, FR, torch, np, G = CT.C, CT.FR, CT.torch, CT.np, CT.G
W = os.path.join(R, "work_dirs", "cvpr_results", "exp9_ablation_qualitative", "table4", "fixed")
W4 = os.path.join(R, "work_dirs", "cvpr_results", "exp9_ablation_qualitative", "table4")
CKPTS = {"A_40K": ("work_dirs/exp6_v3/task1_xattn/checkpoints/final.pt", "639c9d3ae3f3c069dc0399dc4cdd44102be2bf20e70d666a6a529c6affc62bdb"),
         "T0": ("work_dirs/exp6_v3/task0_vae/checkpoints/final.pt", "7ed0ddd72bb91d1e8c6563f3192201c24a49fe862b49d2387ea8770915145ab6"),
         "T4E": (os.path.relpath(os.path.join(W4, "t4_explicit_only", "checkpoints", "final.pt"), R), "24f4b38d5f351bde1b417c8c59a7d286378cd4b9917818e362f29d78c284987d"),
         "T4L": (os.path.relpath(os.path.join(W4, "t4_latent_only", "checkpoints", "final.pt"), R), "9d4cb70cc599acf36f8bed363dd6eab0b960f7013c539968c0ec16530d9e0076")}

# ---------------------------------------------------------------- hook 3: fair ES from the planner's own samples
_HITS = {}
_rp = C.run_planner


def run_planner(core, geo, h, rec, eps, z0):
    run = _rp(core, geo, h, rec, eps, z0)
    _HITS.clear()
    for ht in run["HT"].values():
        _HITS[id(ht["t"])] = ht
    return run


C.run_planner = run_planner
_fs = CT.FROZEN_SCORE


def frozen_score(*a, **k):
    o2, tm, views = _fs(*a, **k)
    _HITS.clear()
    for ht in o2.get("hits", []):
        _HITS[id(ht["t"])] = ht
    return o2, tm, views


CT.FROZEN_SCORE = frozen_score
_cm = CT.camera_metrics


@torch.no_grad()
def camera_metrics(tk, hu, ts, v, geo, kM, new_pred, new_true, eps_cov):
    o = _cm(tk, hu, ts, v, geo, kM, new_pred, new_true, eps_cov)
    ht = _HITS.get(id(tk))
    o["es_view"], o["es_n_lm"] = None, 0
    if ht is None or "b" not in ht:
        o["es_missing"] = True
        return o
    b, y = ht["b"].float(), ht["y"].float()
    pr = v["pr"]
    lab = G.encode_labels(v["o"], v["d"], pr, ts, v["dz"].to(tk.dtype), kM, geo.struct, geo.domain)
    lm = (pr["n_u"] > 0) & (lab["b"] != 0)
    if not lm.any():
        return o
    labh = (lab["cat"] == G.CAT["HIT"]) & lm
    tcap = v["tcap"].float()
    lu = G.stats_fp16(pr, v["tcap"])[3].float() * tcap / G.VS
    hit = (b > 0) & (y < 1.0)
    ell = torch.where(hit, ((y + 1) / 2).clamp(0, 1), torch.ones_like(y)) * lu[None]
    ell_t = torch.where(labh, ((lab["y"].float() + 1) / 2).clamp(0, 1), torch.ones_like(lu)) * lu
    K = b.shape[0]

    def rms(a):
        return torch.sqrt((a[..., lm] ** 2).mean(-1))
    e1 = rms(ell - ell_t[None]).mean()
    pair = sum(rms(ell[i] - ell[j]) for i in range(K) for j in range(K) if i != j)
    o["es_view"] = float(e1 - pair / (2 * K * (K - 1)))
    o["es_n_lm"] = int(lm.sum())
    o["es_hit_agree_hu"] = int(((hit & lm[None]) == (hu & lm[None])).all())   # trainer hit rule == decoder hit_u on labelled rays
    return o


CT.camera_metrics = camera_metrics


# ---------------------------------------------------------------- R2: D1 planner log of the e3 (T1 + D1) trajectories
def d1_log(tag):
    if not tag.startswith("e3_"):
        return None
    s, k = tag[3:].rsplit("_s", 1)
    rec1 = json.load(open(os.path.join(R, "work_dirs", "cvpr_results", "table1", "episodes", "V3-D1-H3-NORISK", f"{s}_s{k}.json")))
    ep = json.load(open(os.path.join(R, rec1["episode_file"])))
    root = os.path.dirname(os.path.dirname(os.path.join(R, rec1["episode_file"])))
    return {r["t"]: r["scores"] for r in map(json.loads, open(os.path.join(root, "planner_logs", f"pl_{ep['tag']}.steps.jsonl")))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=("indoor", "explore", "confirm"))
    ap.add_argument("--group", required=True)
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--dv2", default="off", choices=("off", "full"))
    ap.add_argument("--only", default=None)
    ap.add_argument("--tmax", type=int, default=None)
    a = ap.parse_args()
    od = os.path.join(W, "states", a.group)
    claims = os.path.join(W, "claims", a.group)
    os.makedirs(od, exist_ok=True)
    os.makedirs(claims, exist_ok=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda")
    if a.set == "indoor":
        sys.path.insert(0, os.path.join(R, "experiments", "exp5_future_view", "task3_full_depth_p1", "e2_pilot", "scripts"))
        import e2_fixed as E2F
        E2F.X.setup("B0")
        J = [(f"{tag}", ("indoor", sts)) for tag, sts in E2F.states("valsel", "B0")]
    else:
        J = FR.jobs(argparse.Namespace(set=a.set))
    if a.only:
        J = [j for j in J if j[0] == a.only]
    if not J:
        return
    names = a.ckpts.split(",")
    if a.set != "indoor":
        kind0, spec0 = J[0][1]
        C.install(spec0[0] if kind0 in ("e3", "conf") else spec0[2][0]["scene"], dev)
        C.DV2.STATE["mode"] = a.dv2
    cores = {n: P4.T4Core(os.path.join(R, CKPTS[n][0]), dev, expect_sha=CKPTS[n][1]) for n in names}
    for tag, (kind, spec) in J:
        po = os.path.join(od, f"{tag}.jsonl")
        if os.path.exists(po) and not a.only:
            continue
        if not a.only:
            try:
                fd = os.open(os.path.join(claims, f"{tag}.claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.uname()[1]} {os.environ.get('CUDA_VISIBLE_DEVICES')} {time.strftime('%FT%T')}\n".encode())
                os.close(fd)
            except FileExistsError:
                continue
        tb = time.time()
        if kind != "indoor":
            C.DV2.STATE["mode"] = a.dv2
        rows = CT.run_indoor(a, tag, spec, cores, dev) if kind == "indoor" else CT.run_outdoor(a, tag, kind, spec, cores, dev)
        ref = d1_log(tag) if (kind != "indoor" and a.dv2 == "off") else None
        for r in rows:
            r["t4"] = {"dv2_mode": a.dv2 if kind != "indoor" else "indoor H0", "planner": "D1" if (kind != "indoor" and a.dv2 == "off") else ("D-v2" if kind != "indoor" else "H0")}
            if ref is not None and r["ckpt"] == "A_40K" and r["t"] in ref:
                r["regression"]["d1_log_bitwise"] = [float(x) for x in r["score"]] == [float(x) for x in ref[r["t"]]]
        with open(po + ".tmp", "w") as f:
            for r in rows:
                f.write(json.dumps(r, default=float) + "\n")
        os.replace(po + ".tmp", po)
        print(f"DONE {tag} rows {len(rows)} {time.time() - tb:.0f}s", flush=True)


if __name__ == "__main__":
    main()
