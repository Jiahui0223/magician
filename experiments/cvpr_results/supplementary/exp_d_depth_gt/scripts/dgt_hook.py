"""Supplementary GT-depth upper bound (protocol DGT-v1) -- planner-side replacement of the generated predictions (seen2scene env).
install(mode, side_dir) wraps v2_plan_core.score_state (the function d_policy.install captures as its `orig_score`, so it must run BEFORE
d_policy.install):
  * every call: each requested (R, T) must match exactly one pose of the simulator's side file gt_t<t>.npz of the current step
    (t = h_policy.STATE["rec"]["t"]; |dR|, |dT| <= 1e-9), otherwise STOP -- the planner never falls back to the model silently;
  * mode off: then the frozen score_state runs unchanged (regression: the episode must equal Table 1 V3-T0-D1 bitwise);
  * mode on: no generation; per view the GT first-surface distance t* capped at the ray's tmax (region exit / sensor range; beyond ->
    inf = no hit) -- exactly the Experiment A / C GTD rule (c_scoring.gtd_scores) -- replaces the K decoded samples (K identical copies,
    so mean_k = the GT value and std_k = 0; the D search, value_cov, union and m_score.choose are untouched). distp1 = the frozen
    new_set_from_depth weight sum of the capped t* (the value the frozen scorer computes for a decoded sample).
Requests with deltas / want_flow / want_feat / jitter are not supported (STOP); D1 / depth1 never make them."""
import json
import os
import sys
import time

import numpy as np
import torch

STATE = {"t": None, "side": None, "n_calls": 0, "n_views": 0, "mode": None}


def _side(side_dir, t):
    if STATE["t"] != t:
        p = os.path.join(side_dir, f"gt_t{int(t)}.npz")
        z = np.load(p)
        assert int(z["t"]) == int(t), (p, int(z["t"]), t)
        STATE["side"] = {"idx": z["idx"], "R": z["R"], "T": z["T"], "tstar": z["tstar"]}
        STATE["t"] = t
    return STATE["side"]


def _match(side, R, T):
    R, T = np.asarray(R, np.float64).reshape(3, 3), np.asarray(T, np.float64).reshape(3)
    dr = np.abs(side["R"] - R[None]).reshape(len(side["R"]), -1).max(1)
    dt = np.abs(side["T"] - T[None]).max(1)
    j = np.flatnonzero((dr <= 1e-9) & (dt <= 1e-9))
    if len(j) != 1:
        raise RuntimeError(f"STOP DGT: requested pose matched {len(j)} side entries (t={STATE['t']}, T={T.tolist()})")
    return int(j[0])


def install(mode, side_dir):
    import v2_plan_core as PC
    import h_policy as HP
    assert mode in ("on", "off"), mode
    orig = PC.score_state
    G, SCO = PC.G, PC.SCO
    STATE["mode"] = mode

    @torch.no_grad()
    def score_state(core, geo, h, legal_R, legal_T, eps, z0, deltas=(), want_flow=False, want_feat=False, keep_hits=False, jitter=(0.0, 0.0)):
        if deltas or want_flow or want_feat or tuple(float(x) for x in jitter) != (0.0, 0.0):
            raise RuntimeError("STOP DGT: unsupported score_state request")
        t = int(HP.STATE["rec"]["t"])
        side = _side(side_dir, t)
        rows = [_match(side, R, T) for R, T in zip(legal_R, legal_T)]
        STATE["n_calls"] += 1
        STATE["n_views"] += len(rows)
        if mode == "off":
            return orig(core, geo, h, legal_R, legal_T, eps, z0, keep_hits=keep_hits)
        tm = {}
        t0 = time.time()
        views = [geo.view(R, T, jitter) for R, T in zip(legal_R, legal_T)]
        tm["projection_s"] = time.time() - t0
        K = eps.shape[0]
        out = {"distp1": [], "distp1_k": [], "n_unknown_rays": []}
        if keep_hits:
            out["hits"] = []
        k_M = geo.fr.k_M
        for v, r in zip(views, rows):
            ts = torch.as_tensor(side["tstar"][r], device=v["d"].device, dtype=v["d"].dtype)
            tt = torch.where(ts <= v["pr"]["tmax"], ts, torch.full_like(ts, float("inf")))
            ids, wv = SCO.new_set_from_depth(tt, v["o"], v["d"], v["dz"], k_M, geo.dims, geo.domain, geo.caster.band_dil, z0)
            w = float(wv.sum())
            out["distp1"].append(w)
            out["distp1_k"].append([w] * K)
            out["n_unknown_rays"].append(int((v["pr"]["cls"] == G.CLS_UNKNOWN).sum()))
            if keep_hits:
                out["hits"].append({"t": tt[None].expand(K, -1).contiguous(), "hit_u": None, "b": None, "y": None})
        tm.update({"cond_s": 0.0, "sampling_s": 0.0, "decode_score_s": time.time() - t0 - tm["projection_s"], "dgt": "gt"})
        return out, tm, views

    PC.score_state = score_state
    sys.stderr.write("DGT " + json.dumps({"mode": mode, "side_dir": side_dir, "hook_file": os.path.abspath(__file__)}) + "\n")
