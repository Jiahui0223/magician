"""Website section 'Looking Ahead: Predicting Before Planning' -- read-only GPU replay of ONE decision state of the paper planner
(Seen2Map = V3-T0 checkpoint sha256 7ed0ddd7... + D1 planner) that keeps the predictions of EVERY scored view.

Why a GPU replay: the stored Fig. 4 / FOP states keep only the executed candidate; the planner's noise maps come from
torch.Generator(device=cuda), so the planner's own samples of the other candidates can only be regenerated on the GPU
(same type as the closed loop: L40S). Approved by the user on 2026-12-06.

Nothing is changed: frozen modules are imported unchanged, no file outside the output folder is written, no value is tuned.
The capture wrappers only keep references / CPU copies of what the planner computes (no second forward).

outdoor (Macarons++, Table 1 closed loop V3-T0-D1, V2M, rep 0): the planner input of step t is rebuilt exactly as in the planner
  child (d_out_planner.py = p1_full b2 + planner_v3 + d_policy d1), with the same construction as fig4_scan.py: service records
  0..t -> P1FusionB2 (D100 input map + sparse map for the H0 band) + h_policy capture (S10 points), packed 4x grid, latent of P_t,
  noise of the frozen seed keys, frozen v2_plan_core.score_state, then d_policy.lookahead with the D-v1 config / pose table.
  Guards (bitwise vs the planner log of step t): coarse grid sha256, per-sample one-step values h_value_k, H0 distp1, D1 scores,
  per-root best paths and their Q, pick = argmax (lowest index) = logged pick, record t + 1 pose = legal_idx[pick].
indoor (MP3D-150 EXP7, OURS/V2M): the frozen chain of fig4_indoor_replay.py (d_in_planner order: p1_full b2, planner_v3, d_policy
  d1, capture-once, t23 planner V2K4 with the n_win 5 region), replayed from step 0 to t with the stored service records.
  Guards at every step 0..t: D1 scores bitwise == planner.jsonl, nv_choice pick / greedy / fallback / candidates == log, refresh box
  == log; at t: record t + 1 pose = legal_idx[pick].
Both: a pass-through wrapper installed BEFORE d_policy wraps score_state sees every forward of step t (the legal views and the
second-layer views of the lookahead); the second views of each root's best path are matched to the pose table, and the Q of each
best path is recomputed from the captured samples and must equal the planner's per-root Q bitwise.

Output (research only): work_dirs/cvpr_results/supplementary/website_assets/looking_ahead/replay/<state>.npz + <state>.json
Usage (1 L40S GPU, launcher la_replay.sh):
  python la_replay.py outdoor alhambra 0 10
  python la_replay.py indoor TbHJrupSAjP_L1 112 10
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *[".."] * 5))
OUT = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "website_assets", "looking_ahead", "replay")
CKPT = os.path.join(REPO, "work_dirs", "exp6_v3", "task0_vae", "checkpoints", "final.pt")
SHA = "7ed0ddd72bb91d1e8c6563f3192201c24a49fe862b49d2387ea8770915145ab6"
FIG4 = os.path.join(REPO, "experiments", "cvpr_results", "fig", "experiments", "ablation_qualitative", "scripts", "fig4")
FIG4_OUT = os.path.join(REPO, "experiments", "cvpr_results", "fig", "scripts", "fig4")
D_DIR = os.path.join(REPO, "experiments", "exp6_v3", "ablation_study", "experiment_D_h3_lookahead")
D_CFG_OUT = os.path.join(D_DIR, "configs", "d_config.yaml")
D_CFG_SHA_OUT = "e53c230db866e821b55fc40c0030c5eff448d12cbddcb2fbee00b4044b43c0b3"      # = planner_info of the Table 1 closed loop
RUN_OUT = os.path.join(REPO, "work_dirs", "cvpr_results", "table1", "g3", "closed_loop", "outdoor", "V3-T0-D1", "V2M")
GH, GW, K = 64, 114, 4
RANGE = 70.0


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


class Capture:
    """Pass-through wrapper of the frozen score_state: when armed, keeps (legal_R, legal_T, out, views) of every call."""
    def __init__(self, fn):
        self.fn, self.armed, self.calls = fn, False, []

    def __call__(self, core, geo, h, legal_R, legal_T, eps, z0, *a, **kw):
        out, tm, views = self.fn(core, geo, h, legal_R, legal_T, eps, z0, *a, **kw)
        if self.armed:
            self.calls.append({"R": [np.asarray(x, np.float64) for x in legal_R], "T": [np.asarray(x, np.float64) for x in legal_T],
                               "out": out, "views": views, "keep_hits": bool(kw.get("keep_hits", False))})
        return out, tm, views


def view_arrays(torch, HP, geo, v, tk, b, y, z0, pc):
    """CPU arrays of one scored view: samples, decode inputs, novel rays / points (value_cov definition), value per sample."""
    np_ = lambda x: x.detach().float().cpu().numpy()  # noqa: E731
    novel, pts, sid, val, ncell = [], [], [], [], []
    for q in range(K):
        t = tk[q]
        hit = torch.isfinite(t)
        p = v["o"][None] + v["d"] * torch.where(hit, t, torch.zeros_like(t))[:, None]
        ijk = torch.floor(p / 0.011).long()
        for ax in range(3):
            ijk[:, ax] = ijk[:, ax].clamp(0, geo.dims[ax] - 1)
        hit = hit & geo.domain[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        m = np.zeros(t.shape[0], bool)
        sel = torch.nonzero(hit)[:, 0]
        if sel.numel():
            pr = geo.fr.model_to_runtime(p[sel].double().cpu().numpy())
            dist, _ = HP.obs_tree().query(pr, k=1, distance_upper_bound=float(pc["eps_cov"]))
            nv = ~np.isfinite(dist)
            m[sel.cpu().numpy()[nv]] = True
            pts.append(pr[nv].astype(np.float32))
            sid.append(np.full(int(nv.sum()), q, np.int8))
        novel.append(m)
        ids, w = HP.value_cov(t, v, geo, z0, pc)                              # the planner's own per-sample value function
        val.append(float(w.sum()))
        ncell.append(int(len(ids)))
    return {"t": np_(tk), "b": np_(b), "y": np_(y), "dz": np_(v["dz"]), "cls": np_(v["pr"]["cls"]).astype(np.int8),
            "t_known": np_(v["pr"]["t_known"]), "novel": np.stack(novel), "novel_pts": np.concatenate(pts) if pts else np.zeros((0, 3), np.float32),
            "novel_sid": np.concatenate(sid) if sid else np.zeros(0, np.int8), "value_k": np.asarray(val), "n_cells_k": np.asarray(ncell)}


def sets_of(HP, geo, z0, pc, out, views, m):
    return [HP.value_cov(out["hits"][m]["t"][q], views[m], geo, z0, pc) for q in range(K)]


def match_pose(P, R, T):
    """Pose-table index tuple of a captured (R, T) (exact equality)."""
    hits = [c for c, j in P["lut"].items() if np.array_equal(P["R"][j], R) and np.array_equal(P["T"][j], T)]
    assert len(hits) == 1, len(hits)
    return hits[0]


def extract(torch, HP, DP, geo, z0, pc, cap, rec, nxt, per_root, scores, pick, P):
    """Everything the website needs from the captured forwards of step t."""
    root = cap.calls[0]
    legal_R = [np.asarray(x, np.float64) for x in rec["legal_R"]]
    assert len(root["R"]) == len(legal_R) and all(np.array_equal(a, b) for a, b in zip(root["R"], legal_R)), "first call is not the legal list"
    out, views = root["out"], root["views"]
    legal = [tuple(int(x) for x in r) for r in np.asarray(rec["legal_idx"]).reshape(-1, 5)]
    V = {}
    for m, v in enumerate(views):
        hk = out["hits"][m]
        V[("c", m)] = view_arrays(torch, HP, geo, v, hk["t"], hk["b"], hk["y"], z0, pc)
    # second-layer views: every later call of step t (the lookahead's ensure chunks)
    second = {}
    for c in cap.calls[1:]:
        for q, (R, T) in enumerate(zip(c["R"], c["T"])):
            idx = match_pose(P, R, T)
            assert idx not in second, idx
            second[idx] = (c, q)
    checks = {"n_calls_step_t": len(cap.calls), "n_second_layer_views": len(second)}
    paths, q_ok = [], True
    for i, pr in enumerate(per_root):
        assert tuple(pr["c1"]) == legal[i]
        bp = [tuple(int(x) for x in p) for p in pr["best_path"]] if pr["best_path"] else None
        rec_p = {"root": i, "c1": list(legal[i]), "best_path": [list(p) for p in bp] if bp else None, "q_planner": pr["q"],
                 "s_one_planner": pr["s_one"], "nodes": pr["nodes"]}
        if bp and len(bp) == 2:
            c2 = bp[1]
            if c2 in legal:                                   # a legal candidate: its prediction is the one of the first call
                j = legal.index(c2)
                v2, hk, key = views[j], out["hits"][j], ("c", j)
                rec_p["second_is_legal_candidate"] = j
            else:
                call, q = second[c2]
                v2, hk, key = call["views"][q], call["out"]["hits"][q], ("p", c2)
                rec_p["second_is_legal_candidate"] = None
            if key not in V:
                V[key] = view_arrays(torch, HP, geo, v2, hk["t"], hk["b"], hk["y"], z0, pc)
            s1 = sets_of(HP, geo, z0, pc, out, views, i)
            s2 = [HP.value_cov(hk["t"][k], v2, geo, z0, pc) for k in range(K)]
            U = [DP.union_sets(s1[k], s2[k]) for k in range(K)]
            q_re = DP.q_of(U, float(pc["lambda_risk"]))
            rec_p.update(second_view=list(c2), second_R=P["R"][P["lut"][c2]].tolist(), second_T=P["T"][P["lut"][c2]].tolist(),
                         second_C=P["C"][P["lut"][c2]].tolist(), q_recomputed=q_re, union_value_k=[float(u[1].sum()) for u in U],
                         second_value_k=[float(s[1].sum()) for s in s2])
            q_ok &= (q_re == pr["q"])
        paths.append(rec_p)
    checks["best_path_q_recomputed_bitwise"] = bool(q_ok)
    checks["score_equals_best_q"] = bool(all((p["q_planner"] == s) for p, s in zip(paths, scores) if p["best_path"] and len(p["best_path"]) == 2))
    checks["next_pose_is_pick"] = bool(np.array_equal(np.asarray(nxt["pose_idx"]), np.asarray(rec["legal_idx"])[pick]))
    # evaluation only (never a planner input): actual one-step value of the executed view = the same value function applied to the
    # depth recorded after moving (record t + 1, pixel (4r + 2, 4c + 2), 0.5 px from the ray's block centre)
    v = views[pick]
    zb, mk = np.asarray(nxt["zbuf"], np.float64), np.asarray(nxt["mask"], bool)
    real = zb[2::4, 2::4][:, :GW].reshape(-1)
    rv = (mk & (zb < RANGE))[2::4, 2::4][:, :GW].reshape(-1)
    dz = v["dz"].double().cpu().numpy()
    tr = np.where(rv, real / (float(geo.fr.k_M) * dz), np.inf)
    t_real = torch.as_tensor(tr, dtype=out["hits"][pick]["t"].dtype, device=out["hits"][pick]["t"].device)
    ids, w = HP.value_cov(t_real, v, geo, z0, pc)
    gt = {"real_depth": real.astype(np.float32), "real_valid": rv, "real_zbuf": zb.astype(np.float32), "real_mask": mk,
          "actual_one_step_value_eval_only": float(w.sum())}
    return V, paths, checks, gt


def save(tag, meta, V, gt, extra):
    os.makedirs(OUT, exist_ok=True)
    arr = {}
    for key, a in V.items():
        name = f"c{key[1]}" if key[0] == "c" else "p_" + "_".join(str(x) for x in key[1])
        for f, x in a.items():
            arr[f"{name}__{f}"] = x
    for f, x in gt.items():
        if isinstance(x, np.ndarray):
            arr[f"gt__{f}"] = x
    for f, x in extra.items():
        arr[f] = x
    np.savez_compressed(os.path.join(OUT, f"{tag}.npz"), **arr)
    meta["gt_actual_one_step_value_eval_only"] = gt["actual_one_step_value_eval_only"]
    json.dump(meta, open(os.path.join(OUT, f"{tag}.json"), "w"), indent=1, default=float)
    print(json.dumps({k: meta[k] for k in ("tag", "checks", "wall_s")}, default=float), flush=True)


# ------------------------------------------------------------------------------------------------------------------ outdoor
def run_outdoor(s, k, t):
    sys.path.insert(0, FIG4_OUT)
    sys.path.insert(0, os.path.join(D_DIR, "scripts"))
    import torch
    import yaml
    import fig4_scan as SC                                   # sys.path set-up + frozen modules (read-only)
    import d_policy as DP
    PC, LC, PF, MC, TD, PV3, HP, AC, PT, PR, RY = SC.PC, SC.LC, SC.PF, SC.MC, SC.TD, SC.PV3, SC.HP, SC.AC, SC.PT, SC.PR, SC.RY
    assert HP is DP.HP
    wall = time.time()
    tag = f"outdoor_{s}_s{k}_t{t}"
    dev = torch.device("cuda")
    PF._patch_geometry_b2()                                  # = p1_full.patch("b2") of the planner child (process-local)
    cfg_sha = sha_file(D_CFG_OUT)
    assert cfg_sha == D_CFG_SHA_OUT, cfg_sha
    cfg = yaml.safe_load(open(D_CFG_OUT))
    pc = dict(cfg["policies"]["d1"], **cfg["value"])
    pc["c2_chunk"] = cfg["search"].get("c2_chunk", 16)
    info = json.load(open(os.path.join(RUN_OUT, "planner_logs", f"pl_V2M_{s}_s{k}_r0.json")))
    assert info["ckpt"]["sha256"] == SHA and info["planner"]["d_policy"]["config_sha256"] == cfg_sha
    assert info["planner"]["d_policy"]["policy_cfg"] == {**pc, "doc": cfg["policies"]["d1"]["doc"]}, info["planner"]["d_policy"]["policy_cfg"]
    log = {r["t"]: r for r in map(json.loads, open(os.path.join(RUN_OUT, "planner_logs", f"pl_V2M_{s}_s{k}_r0.steps.jsonl")))}
    L = log[t]
    assert int(L["t_r"]) == t, "not a refresh step"
    z = np.load(os.path.join(cfg["pose_tables"], f"{s}.npz"))
    HP.STATE["pose"] = P = {"lut": {tuple(int(x) for x in r): j for j, r in enumerate(z["idx"])}, "R": z["R"], "T": z["T"], "C": z["C"],
                            "grid": json.loads(str(z["grid"]))}
    core = PV3.V3Core(CKPT, dev, SHA)
    assert core.model.xa is None, "V3-T0 must have no cross-attention"
    fr, dims, dom, win = TD.scene_geometry(s)
    z0 = AC.z0_of(s)
    svc = lambda i: MC.load_service_record(os.path.join(RUN_OUT, "svc", f"V2M_{s}_s{k}_r0", f"svc_{s}_s{k}_t{i}.npz"))  # noqa: E731
    fu = PF.P1FusionB2(fr, dims, dom, device=dev)
    HP.STATE.update(obs=[], tree=None, n_tree=-1)
    for i in range(t + 1):
        rec = svc(i)
        HP.capture(rec)
        fu.integrate_record(rec)
    packed = PT.pack_grid(PT.aggregate_fusion(fu))
    grid_sha = hashlib.sha256(packed.cpu().numpy().tobytes()).hexdigest()
    h = core.pred.encode(packed)
    eps = PR.noise(dev, K, lambda kk: RY.sha_seed(LC.seed_key(s, k, 0, t, kk)))
    geo = PC.Geometry.from_fusion(fr, dims, dom, fu, dev)
    cap = Capture(PC.score_state)
    cap.armed = True
    out, _, views = cap(core, geo, h, rec["legal_R"], rec["legal_T"], eps, z0, keep_hits=True)
    # d_policy.install's score_state body (lambda 0), on the captured frozen output
    sets = [[HP.value_cov(out["hits"][m]["t"][q], v, geo, z0, pc) for q in range(K)] for m, v in enumerate(views)]
    g = np.asarray([[float(s_[1].sum()) for s_ in row] for row in sets])
    mu = np.asarray([float(np.mean(list(r))) for r in g])
    sd = g.std(1)
    s_one = mu - float(pc["lambda_risk"]) * sd
    stats = {"predicted_views": 0, "blocked": 0}
    score, per_root = DP.lookahead(core, geo, h, eps, z0, sets, s_one, pc, cap, stats)
    A = L["all_scores"]
    pick = int(L["choice"]["pick"])
    sc = np.asarray(score, np.float64)
    checks = {"grid_sha256_equal_log": grid_sha == L["refresh"]["coarse_sha256"],
              "one_step_values_bitwise_equal_log": bool(np.array_equal(g, np.asarray(A["h_value_k"]))),
              "h0_distp1_bitwise_equal_log": bool(np.array_equal(np.asarray(out["distp1"], np.float64), np.asarray(A["h0_distp1"], np.float64))),
              "d1_scores_bitwise_equal_log": bool(np.array_equal(sc, np.asarray(L["scores"], np.float64))),
              "per_root_equal_log": [{"c1": p["c1"], "best_path": [list(x) for x in p["best_path"]] if p["best_path"] else None, "q": p["q"]}
                                     for p in per_root] == [{"c1": p["c1"], "best_path": p["best_path"], "q": p["q"]} for p in A["d"]["per_root"]],
              "pick_is_argmax_lowest": int(np.flatnonzero(sc == sc.max())[0]) == pick and L["choice"]["fallback"] is None,
              "ckpt_sha256": core.ckpt_sha == SHA if hasattr(core, "ckpt_sha") else None}
    nxt = svc(t + 1)
    V, paths, c2, gt = extract(torch, HP, DP, geo, z0, pc, cap, rec, nxt, per_root, list(sc), pick, P)
    checks.update(c2)
    checks["all_ok"] = all(v for kk, v in checks.items() if isinstance(v, bool))
    meta = {"tag": tag, "domain": "outdoor", "scene": s, "start": k, "t": t, "pick": pick, "fallback": L["choice"]["fallback"],
            "selection_rule": "m_score.choose: argmax of the D1 scores, lowest index on ties (fallback only if every score is 0)",
            "eligible_for_selection": list(range(len(views))), "scores_logged": L["scores"], "one_step_value_k": g.tolist(),
            "one_step_mean": mu.tolist(), "paths": paths, "stats": stats, "z0": float(z0), "k_M": float(fr.k_M), "pc": pc,
            "legal_idx": np.asarray(rec["legal_idx"]).tolist(), "legal_R": np.asarray(rec["legal_R"]).tolist(), "legal_T": np.asarray(rec["legal_T"]).tolist(),
            "cur_pose_idx": np.asarray(rec["pose_idx"]).tolist(), "cur_R": np.asarray(rec["R"]).tolist(), "cur_T": np.asarray(rec["T"]).tolist(),
            "executed_history": np.asarray(rec["executed_pose_idx_history"]).reshape(-1, 5).tolist(),
            "noise_key": LC.seed_key(s, k, 0, t, "<k>"), "grid_sha256": grid_sha, "checks": checks, "device": torch.cuda.get_device_name(dev),
            "ckpt_sha256": SHA, "d_config_sha256": cfg_sha, "d_policy_sha256": sha_file(DP.__file__), "h_policy_sha256": sha_file(HP.__file__),
            "wall_s": time.time() - wall}
    save(tag, meta, V, gt, {"cur_zbuf": np.asarray(rec["zbuf"], np.float32), "cur_mask": np.asarray(rec["mask"], bool)})


# ------------------------------------------------------------------------------------------------------------------- indoor
def run_indoor(level, start, t):
    sys.path.insert(0, FIG4)
    import fig4_indoor_replay as FIR                          # input checks / paths / frozen environment (read-only)
    tag0, ok, log = FIR.check_inputs(level, start, [t])
    tag0, raw, svc_dir, _ = FIR.paths(level, start)
    # the D config was moved by the 2026-11-18 cleanup (exp7/configs -> fig/experiments/mp3d_uav/configs): planner_info keeps the old path,
    # so the path test fails; accept the moved file only if its sha256 equals the config_sha256 the planner logged (planner.err D_POLICY)
    logged_cfg = sorted({json.loads(x.split("D_POLICY ", 1)[1])["config_sha256"] for x in open(os.path.join(raw, "planner.err")) if x.startswith("D_POLICY ")})
    cfg_moved = not ok["planner_info_d_config"]
    if cfg_moved:
        ok["planner_info_d_config"] = logged_cfg == [sha_file(FIR.D_CONFIG)]
    assert all(ok.values()), {k: v for k, v in ok.items() if not v}
    tag = f"indoor_{level}_S{start}_t{t}"
    wall = time.time()
    for kk, v in FIR.ENV.items():
        cur = os.environ.get(kk, v)
        same = os.path.realpath(cur) == os.path.realpath(v) if kk in ("D_CONFIG", "V3_CKPT") else cur == v
        if not same:
            raise RuntimeError(f"env {kk}={cur} differs from the frozen EXP7 child value {v}")
        os.environ[kk] = v
    sys.path.insert(0, FIR.EXP7S)
    import d_in_planner as DIP
    import torch
    P23, PF, PV3, DP, HP = DIP.P23, DIP.PF, DIP.PV3, DIP.DP, DIP.HP
    TP, NV, VF = P23.TP, P23.NV, P23.VF
    import v2_plan_core as PC
    argv0 = sys.argv
    sys.argv = [os.path.join(FIR.EXP7S, "d_in_planner.py"), "--group", FIR.GROUP, "--card", level, "--tag", tag0, "--ckpt", "<group ckpt>",
                "--sha256", "<group sha>", "--svc-dir", svc_dir]
    ck, sha = PV3.ckpt_override()
    assert os.path.abspath(ck) == FIR.CKPT and sha == SHA, (ck, sha)
    mode = PF.patch()
    assert mode == "b2", mode
    PV3.install()
    cap = Capture(PC.score_state)                             # pass-through, BEFORE d_policy wraps score_state (sees the lookahead calls)
    PC.score_state = cap
    sys.argv += ["--scene", level]
    dp_info = DP.install(os.environ["D_POLICY"])
    assert [dp_info["config_sha256"]] == logged_cfg, (dp_info["config_sha256"], logged_cfg)
    del sys.argv[-2:]
    DIP.install_once_capture()
    fv0 = VF.frozen_values()
    VF.frozen_values = lambda: dict(fv0, checkpoint={"path": os.path.relpath(ck, VF.REPO), "sha256": sha})
    dev = torch.device("cuda")
    pl = TP.Planner("V2K4", level, tag0, dev)
    sys.argv = argv0
    assert pl.core.ckpt_sha == SHA, pl.core.ckpt_sha
    assert pl.core.model.xa is None, "V3-T0 must have no cross-attention"
    POST = {}
    d1_score_state = PC.score_state                           # = d_policy wrapper around cap

    def post(core, geo, h, legal_R, legal_T, eps, z0, *a, **kw):
        want = kw.pop("keep_hits", False)
        out, tm, views = d1_score_state(core, geo, h, legal_R, legal_T, eps, z0, *a, keep_hits=True, **kw)
        if cap.armed:
            POST.update(out=out, views=views, geo=geo, eps=eps, z0=z0, h=h, n=POST.get("n", 0) + 1)
        if not want:
            out = {kk: v for kk, v in out.items() if kk != "hits"}
        return out, tm, views
    PC.score_state = post
    svc = lambda i: TP.MC.load_service_record(os.path.join(svc_dir, f"svc_t{i}.npz"))  # noqa: E731
    dev_name = torch.cuda.get_device_name(dev)
    all_eq, all_pk, all_bx = True, True, True
    for i in range(t + 1):
        rec = svc(i)
        L = log[i]
        cap.armed = i == t
        cap.calls.clear()
        ans = pl.step(i, rec)
        greedy = ans["pick"]
        pick, fb, nvc = NV.nv_choice(ans["scores"], rec, f"T2|{FIR.GROUP}|{tag0}", i)
        sr, sl = np.asarray(ans["scores"], np.float64), np.asarray(L["scores"], np.float64)
        eq = bool(sr.shape == sl.shape and np.array_equal(sr, sl))
        pk = bool(pick == L["pick"] and greedy == L["pick_greedy_rule"] and fb == L["fallback"] and list(nvc) == list(L["nv_candidates"]))
        bx = (ans["refresh"] is None) == (L["refresh"] is None) and (ans["refresh"] is None or ans["refresh"]["box_m"] == L["refresh"]["box_m"])
        all_eq, all_pk, all_bx = all_eq and eq, all_pk and pk, all_bx and bx
        print(f"{tag} t{i:3d} scores {'==' if eq else '!='} log pick {pick}/{L['pick']} box {bx}", flush=True)
        if not (eq and pk and bx):
            raise RuntimeError(f"{tag} t{i}: replay differs from the EXP7 log -- stopped")
    assert ans["refresh"] is not None and POST.get("n") == 1, "step t must be a refresh step with one scoring call"
    out, views, geo, z0 = POST["out"], POST["views"], POST["geo"], POST["z0"]
    pc = dict(dp_info["policy_cfg"])
    per_root = out["d"]["per_root"]
    nxt = svc(t + 1)
    V, paths, c2, gt = extract(torch, HP, DP, geo, z0, pc, cap, rec, nxt, per_root, list(sr), pick, HP.STATE["pose"])
    g = np.asarray(out["h_value_k"], np.float64)
    one = np.asarray([V[("c", m)]["value_k"] for m in range(len(views))])
    checks = {"d1_scores_bitwise_equal_log_0_to_t": all_eq, "picks_equal_log_0_to_t": all_pk, "refresh_box_equal_log_0_to_t": all_bx,
              "one_step_values_recomputed_bitwise": bool(np.array_equal(g, one)), "ckpt_sha256": pl.core.ckpt_sha == SHA}
    checks.update(c2)
    checks["all_ok"] = all(v for kk, v in checks.items() if isinstance(v, bool))
    meta = {"tag": tag, "domain": "indoor", "scene": level, "start": start, "t": t, "pick": int(pick), "fallback": bool(fb),
            "selection_rule": "v2nv_planner.nv_choice (prefer unvisited): argmax of the D1 scores over the candidates not executed before "
                              "(first on ties); all candidates if every one was visited; random fallback only if the max is <= 0",
            "eligible_for_selection": list(nvc), "pick_greedy_rule": int(greedy), "scores_logged": log[t]["scores"],
            "one_step_value_k": g.tolist(), "one_step_mean": out["h_mean"], "paths": paths, "stats": {kk: out["d"][kk] for kk in out["d"] if kk != "per_root"},
            "z0": float(z0), "k_M": float(geo.fr.k_M), "pc": pc, "box_m": ans["refresh"]["box_m"],
            "legal_idx": np.asarray(rec["legal_idx"]).tolist(), "legal_R": np.asarray(rec["legal_R"]).tolist(), "legal_T": np.asarray(rec["legal_T"]).tolist(),
            "cur_pose_idx": np.asarray(rec["pose_idx"]).tolist(), "cur_R": np.asarray(rec["R"]).tolist(), "cur_T": np.asarray(rec["T"]).tolist(),
            "executed_history": np.asarray(rec["executed_pose_idx_history"]).reshape(-1, 5).tolist(),
            "noise_key": f"exp5-V2|task0cl|{tag0}|t{t}|k<k>", "checks": checks, "device": dev_name, "ckpt_sha256": SHA,
            "d_policy": dp_info, "d_config_moved_same_sha256": cfg_moved, "wall_s": time.time() - wall}
    save(tag, meta, V, gt, {"cur_zbuf": np.asarray(rec["zbuf"], np.float32), "cur_mask": np.asarray(rec["mask"], bool)})


if __name__ == "__main__":
    dom, scene, start, step = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    del sys.argv[1:]
    assert step % 10 == 0, "refresh steps only (latent of P_t)"
    (run_outdoor if dom == "outdoor" else run_indoor)(scene, start, step)
