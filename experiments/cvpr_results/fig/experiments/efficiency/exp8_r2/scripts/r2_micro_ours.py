"""EXP8-R2 Task C1 / C2 -- RAYSCOUT single-view micro-benchmarks on REAL planner states (seen2scene env, imported by the micro planner
children r2_micro_planner_{out,in}.py). Nothing frozen is edited; the frozen functions are only CALLED again on the live state.

install(PC, HP) wraps the inner v2_plan_core.score_state (the function d_policy captures as orig_score). At the first-layer call of
every step t in MICRO_STEPS (env, comma list), after the real call has produced its result, it runs on that exact state:
  C1  gain_only_k1        HP.value_cov(t_dec[k=0], view, geo, z0, cfg) of ONE candidate from its already decoded depth: depth->points,
                          domain mask, KD-tree novelty query (eps_cov), voxel dedup (cell_size), weighted reduction  (batch size 1)
      gain_only_k4        the same for the K = 4 samples of one candidate (what D1 computes per candidate)
      kdtree_build        rebuild of the observed-point KD-tree (shared per step, cached by obs_tree(); reported separately)
  C2  pred_gain_k4        inner score_state([one candidate], eps K = 4) + value_cov x 4: rays + explicit geometry (cast / projection),
                          latent sampling + ray encoder (cond), rectified-flow sampling (10 Euler steps, K = 4), depth decoding
                          (+ the frozen DistP1 bookkeeping the inner function always does), coverage scoring  -> one candidate
      pred_gain_k1        the same with K = 1 (noise map 0)
      stage medians       projection_s / cond_s / sampling_s / decode_score_s as reported by score_state itself
  batched               inner score_state(all legal candidates, K = 4) + value_cov for all  -> views/s (throughput, not latency)
Each measurement: CUDA synchronize before and after, WARM untimed warm-up calls, then N timed calls (env MICRO_N, default 100),
candidates cycled j = rep % n_legal. Results are appended as one JSON line per state to MICRO_OUT. The real decision of the step
is unaffected (pure functions on the same state; noise maps are fixed tensors); the driver checks the picks against the record."""
import json
import os
import time

import numpy as np
import torch

STEPS = {int(x) for x in os.environ.get("MICRO_STEPS", "").split(",") if x.strip()}
N = int(os.environ.get("MICRO_N", "100"))
WARM = int(os.environ.get("MICRO_WARM", "10"))
NB = int(os.environ.get("MICRO_NBATCH", "20"))
OUT = os.environ.get("MICRO_OUT")
CFG = {"eps_cov": 1.0, "cell_size": 1.0}            # frozen D-v1 value config (d_config.yaml / d_config_mp3d.yaml `value`)
DONE = set()


def _t():
    torch.cuda.synchronize()
    return time.perf_counter()


def _stats(x):
    a = np.asarray(x, float)
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "min": float(a.min()), "std": float(a.std())}


def _bench(fn, n, warm):
    for i in range(warm):
        fn(i)
    out = []
    for i in range(n):
        t0 = _t()
        fn(i)
        out.append(_t() - t0)
    return out


def run(inner, HP, args, kw, res):
    core, geo, h, legal_R, legal_T, eps, z0 = args[:7]
    out, tm, views = res
    n = len(views)
    rec = {"t": int(HP.STATE["rec"]["t"]), "n_legal": n, "K": int(eps.shape[0]), "n_obs_points": int(sum(len(x) for x in HP.STATE["obs"])),
           "n_rays": int(out["hits"][0]["t"].shape[-1]) if n else 0, "gpu": torch.cuda.get_device_name(0), "N": N, "warm": WARM}
    if n == 0:
        rec["skipped"] = "no legal candidate"
        return rec
    hits = [out["hits"][m]["t"] for m in range(n)]
    HP.obs_tree()
    rec["gain_only_k1"] = _stats(_bench(lambda i: HP.value_cov(hits[i % n][0], views[i % n], geo, z0, CFG), N, WARM))
    rec["gain_only_k4"] = _stats(_bench(lambda i: [HP.value_cov(hits[i % n][k], views[i % n], geo, z0, CFG) for k in range(hits[i % n].shape[0])], N, WARM))

    def rebuild(i):
        HP.STATE["tree"] = None
        HP.obs_tree()
    rec["kdtree_build"] = _stats(_bench(rebuild, min(N, 20), 2))
    stage = {}

    def pred_gain(eps_used, key):
        def f(i):
            j = i % n
            o1, tm1, v1 = inner(core, geo, h, [legal_R[j]], [legal_T[j]], eps_used, z0, keep_hits=True)
            tk = o1["hits"][0]["t"]
            t0 = _t()
            for k in range(tk.shape[0]):
                HP.value_cov(tk[k], v1[0], geo, z0, CFG)
            tm1 = dict(tm1, value_cov_s=_t() - t0)
            for kk, vv in tm1.items():
                stage.setdefault(key, {}).setdefault(kk, []).append(float(vv))
        return f
    rec["pred_gain_k4"] = _stats(_bench(pred_gain(eps, "k4"), N, WARM))
    rec["pred_gain_k1"] = _stats(_bench(pred_gain(eps[:1], "k1"), N, WARM))
    rec["stages_median_s"] = {key: {kk: float(np.median(vv[WARM:])) for kk, vv in d.items()} for key, d in stage.items()}

    def batched(i):
        o1, _, v1 = inner(core, geo, h, legal_R, legal_T, eps, z0, keep_hits=True)
        for m in range(len(v1)):
            for k in range(o1["hits"][m]["t"].shape[0]):
                HP.value_cov(o1["hits"][m]["t"][k], v1[m], geo, z0, CFG)
    b = _bench(batched, NB, 2)
    rec["batched_all_legal_k4"] = dict(_stats(b), views=n, views_per_s=float(n / np.median(b)))
    rec["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    return rec


def install(PC, HP):
    inner = PC.score_state

    def wrapped(*args, **kw):
        res = inner(*args, **kw)
        rec = HP.STATE.get("rec")
        t = int(rec["t"]) if rec is not None else -1
        if t in STEPS and t not in DONE:                 # first (= first-layer) call of a selected step
            DONE.add(t)
            r = run(inner, HP, args, kw, res)
            if OUT:
                with open(OUT, "a") as f:
                    f.write(json.dumps(r) + "\n")
        return res
    PC.score_state = wrapped
    return PC
