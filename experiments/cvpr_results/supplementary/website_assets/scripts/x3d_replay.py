"""Website '3D exploration' viewer -- read-only GPU replay of whole Seen2Map episodes (paper model V3-T0 sha256 7ed0ddd7... + D1
planner) that keeps, at every keyframe t = 0, 10, 20, ..., the model's predicted first-surface depth of EVERY view the planner scored
at step t (the legal next views and the second views of the D1 lookahead), reduced to the points the planner counts as new.

Same frozen chains, checks and capture wrapper as la_replay.py (Looking Ahead section; imported unchanged):
  outdoor (Macarons++, Table 1 closed loop V3-T0-D1 / V2M rep 0): planner input of step t rebuilt from the service records 0..t
    (P1FusionB2 + h_policy capture), latent of P_t, frozen seed keys, frozen v2_plan_core.score_state, d_policy.lookahead (D-v1).
    Guards at every keyframe, bitwise vs the planner log: coarse grid sha256, per-sample one-step values, H0 distp1, D1 scores,
    per-root best paths, pick = argmax (lowest index) = logged pick.
  indoor (MP3D-150 EXP7, OURS / V2M): the frozen fig4_indoor_replay chain from step 0 to the last keyframe with the stored
    service records. Guards at EVERY step: D1 scores bitwise == planner.jsonl, nv_choice pick / greedy / fallback / candidates
    == log, refresh box == log.
Keyframes: decision steps that are multiples of 10 (latent refresh steps, R10). The final step (100 / 150) has no planner decision
(the episode ends after the last move), so it has no prediction and is not replayed.

Per view and sample k (la_replay.view_arrays = the value_cov definition of the planner): predicted first hit within the sensor range,
inside the planning domain and farther than eps_cov (1 runtime unit) from every observed S10 point -> one 'new' point (runtime frame).
Output (research only): work_dirs/cvpr_results/supplementary/website_assets/3d_exploration/replay/<tag>.npz + <tag>.json
  t<ttt>_pts float32 [N, 3] runtime frame, t<ttt>_sid int8 (sample 0..3), t<ttt>_view int16 (view index within the step),
  t<ttt>_layer int8 (0 = legal next view, 1 = lookahead second view).
Usage (1 L40S, launcher x3d_replay.sh): python x3d_replay.py outdoor eiffel 3 | python x3d_replay.py indoor oLBMNvg9in8_L1 36"""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import la_replay as LA  # noqa: E402  (Capture, view_arrays, constants; read-only)

REPO, K = LA.REPO, LA.K
OUT = os.path.join(REPO, "work_dirs", "cvpr_results", "supplementary", "website_assets", "3d_exploration", "replay")
KEYS = {"outdoor": list(range(0, 100, 10)), "indoor": list(range(0, 150, 10))}


def collect(torch, HP, geo, z0, pc, calls):
    """'New' predicted points of every view of every scoring call of one step (first call = the legal next views)."""
    P, S, V, Lr = [], [], [], []
    nv = 0
    for ci, c in enumerate(calls):
        for q, v in enumerate(c["views"]):
            hk = c["out"]["hits"][q]
            a = LA.view_arrays(torch, HP, geo, v, hk["t"], hk["b"], hk["y"], z0, pc)
            P.append(a["novel_pts"])
            S.append(a["novel_sid"])
            V.append(np.full(len(a["novel_pts"]), nv, np.int16))
            Lr.append(np.full(len(a["novel_pts"]), 0 if ci == 0 else 1, np.int8))
            nv += 1
    n_first = len(calls[0]["views"]) if calls else 0
    return {"pts": np.concatenate(P), "sid": np.concatenate(S), "view": np.concatenate(V), "layer": np.concatenate(Lr)}, \
        {"n_views": nv, "n_legal_views": n_first, "n_calls": len(calls)}


def save(tag, arr, meta):
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"{tag}.npz"), **arr)
    json.dump(meta, open(os.path.join(OUT, f"{tag}.json"), "w"), indent=1, default=float)


# ------------------------------------------------------------------------------------------------------------------ outdoor
def run_outdoor(s, k):
    sys.path.insert(0, LA.FIG4_OUT)
    sys.path.insert(0, os.path.join(LA.D_DIR, "scripts"))
    import torch
    import yaml
    import fig4_scan as SC
    import d_policy as DP
    PC, LC, PF, MC, TD, PV3, HP, AC, PT, PR, RY = SC.PC, SC.LC, SC.PF, SC.MC, SC.TD, SC.PV3, SC.HP, SC.AC, SC.PT, SC.PR, SC.RY
    assert HP is DP.HP
    wall = time.time()
    tag = f"outdoor_{s}_s{k}"
    dev = torch.device("cuda")
    PF._patch_geometry_b2()
    cfg_sha = LA.sha_file(LA.D_CFG_OUT)
    assert cfg_sha == LA.D_CFG_SHA_OUT, cfg_sha
    cfg = yaml.safe_load(open(LA.D_CFG_OUT))
    pc = dict(cfg["policies"]["d1"], **cfg["value"])
    pc["c2_chunk"] = cfg["search"].get("c2_chunk", 16)
    info = json.load(open(os.path.join(LA.RUN_OUT, "planner_logs", f"pl_V2M_{s}_s{k}_r0.json")))
    assert info["ckpt"]["sha256"] == LA.SHA and info["planner"]["d_policy"]["config_sha256"] == cfg_sha
    assert info["planner"]["d_policy"]["policy_cfg"] == {**pc, "doc": cfg["policies"]["d1"]["doc"]}
    log = {r["t"]: r for r in map(json.loads, open(os.path.join(LA.RUN_OUT, "planner_logs", f"pl_V2M_{s}_s{k}_r0.steps.jsonl")))}
    z = np.load(os.path.join(cfg["pose_tables"], f"{s}.npz"))
    HP.STATE["pose"] = {"lut": {tuple(int(x) for x in r): j for j, r in enumerate(z["idx"])}, "R": z["R"], "T": z["T"], "C": z["C"],
                        "grid": json.loads(str(z["grid"]))}
    core = PV3.V3Core(LA.CKPT, dev, LA.SHA)
    assert core.model.xa is None, "V3-T0 must have no cross-attention"
    fr, dims, dom, win = TD.scene_geometry(s)
    z0 = AC.z0_of(s)
    svc = lambda i: MC.load_service_record(os.path.join(LA.RUN_OUT, "svc", f"V2M_{s}_s{k}_r0", f"svc_{s}_s{k}_t{i}.npz"))  # noqa: E731
    fu = PF.P1FusionB2(fr, dims, dom, device=dev)
    HP.STATE.update(obs=[], tree=None, n_tree=-1)
    arr, per = {}, {}
    keys = KEYS["outdoor"]
    for i in range(max(keys) + 1):
        rec = svc(i)
        HP.capture(rec)
        fu.integrate_record(rec)
        if i not in keys:
            continue
        t0 = time.time()
        L = log[i]
        assert int(L["t_r"]) == i, "not a refresh step"
        packed = PT.pack_grid(PT.aggregate_fusion(fu))
        grid_sha = hashlib.sha256(packed.cpu().numpy().tobytes()).hexdigest()
        h = core.pred.encode(packed)
        eps = PR.noise(dev, K, lambda kk: RY.sha_seed(LC.seed_key(s, k, 0, i, kk)))
        geo = PC.Geometry.from_fusion(fr, dims, dom, fu, dev)
        cap = LA.Capture(PC.score_state)
        cap.armed = True
        out, _, views = cap(core, geo, h, rec["legal_R"], rec["legal_T"], eps, z0, keep_hits=True)
        sets = [[HP.value_cov(out["hits"][m]["t"][q], v, geo, z0, pc) for q in range(K)] for m, v in enumerate(views)]
        g = np.asarray([[float(s_[1].sum()) for s_ in row] for row in sets])
        s_one = g.mean(1) - float(pc["lambda_risk"]) * g.std(1)
        stats = {"predicted_views": 0, "blocked": 0}
        score, per_root = DP.lookahead(core, geo, h, eps, z0, sets, s_one, pc, cap, stats)
        A = L["all_scores"]
        pick = int(L["choice"]["pick"])
        sc = np.asarray(score, np.float64)
        ck = {"grid_sha256_equal_log": grid_sha == L["refresh"]["coarse_sha256"],
              "one_step_values_bitwise_equal_log": bool(np.array_equal(g, np.asarray(A["h_value_k"]))),
              "h0_distp1_bitwise_equal_log": bool(np.array_equal(np.asarray(out["distp1"], np.float64), np.asarray(A["h0_distp1"], np.float64))),
              "d1_scores_bitwise_equal_log": bool(np.array_equal(sc, np.asarray(L["scores"], np.float64))),
              "per_root_equal_log": [{"c1": p["c1"], "best_path": [list(x) for x in p["best_path"]] if p["best_path"] else None, "q": p["q"]}
                                     for p in per_root] == [{"c1": p["c1"], "best_path": p["best_path"], "q": p["q"]} for p in A["d"]["per_root"]],
              "pick_is_argmax_lowest": int(np.flatnonzero(sc == sc.max())[0]) == pick and L["choice"]["fallback"] is None}
        if not all(ck.values()):
            raise RuntimeError(f"{tag} t{i}: replay differs from the planner log {ck} -- stopped")
        P, cnt = collect(torch, HP, geo, z0, pc, cap.calls)
        for f, x in P.items():
            arr[f"t{i:03d}_{f}"] = x
        per[i] = {"checks": ck, "pick": pick, "n_points": int(len(P["pts"])), **cnt, "noise_key": LC.seed_key(s, k, 0, i, "<k>"),
                  "grid_sha256": grid_sha, "wall_s": time.time() - t0}
        print(f"{tag} t{i:3d} guards ok, views {cnt['n_views']} ({cnt['n_legal_views']} legal), new points {len(P['pts'])}", flush=True)
        del cap, out, views, sets, h, geo
        torch.cuda.empty_cache()
    meta = {"tag": tag, "domain": "outdoor", "scene": s, "start": k, "run": f"Table 1 closed loop V3-T0-D1 / V2M_{s}_s{k}_r0", "keyframes": keys,
            "per_keyframe": per, "all_ok": all(all(p["checks"].values()) for p in per.values()), "pc": pc, "z0": float(z0), "k_M": float(fr.k_M),
            "device": torch.cuda.get_device_name(dev), "ckpt_sha256": LA.SHA, "d_config_sha256": cfg_sha, "wall_s": time.time() - wall}
    save(tag, arr, meta)
    print(json.dumps({"tag": tag, "all_ok": meta["all_ok"], "wall_s": meta["wall_s"]}), flush=True)


# ------------------------------------------------------------------------------------------------------------------- indoor
def run_indoor(level, start):
    sys.path.insert(0, LA.FIG4)
    import fig4_indoor_replay as FIR
    keys = KEYS["indoor"]
    tag0, ok, log = FIR.check_inputs(level, start, keys)
    tag0, raw, svc_dir, _ = FIR.paths(level, start)
    logged_cfg = sorted({json.loads(x.split("D_POLICY ", 1)[1])["config_sha256"] for x in open(os.path.join(raw, "planner.err")) if x.startswith("D_POLICY ")})
    cfg_moved = not ok["planner_info_d_config"]
    if cfg_moved:                       # config moved by the 2026-11-18 cleanup: accept only the file with the logged sha256
        ok["planner_info_d_config"] = logged_cfg == [LA.sha_file(FIR.D_CONFIG)]
    assert all(ok.values()), {k: v for k, v in ok.items() if not v}
    tag = f"indoor_{level}_S{start}"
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
    ck_path, sha = PV3.ckpt_override()
    assert os.path.abspath(ck_path) == FIR.CKPT and sha == LA.SHA, (ck_path, sha)
    assert PF.patch() == "b2"
    PV3.install()
    cap = LA.Capture(PC.score_state)                           # pass-through, BEFORE d_policy wraps score_state (sees the lookahead calls)
    PC.score_state = cap
    sys.argv += ["--scene", level]
    dp_info = DP.install(os.environ["D_POLICY"])
    assert [dp_info["config_sha256"]] == logged_cfg, (dp_info["config_sha256"], logged_cfg)
    del sys.argv[-2:]
    DIP.install_once_capture()
    fv0 = VF.frozen_values()
    VF.frozen_values = lambda: dict(fv0, checkpoint={"path": os.path.relpath(ck_path, VF.REPO), "sha256": sha})
    dev = torch.device("cuda")
    pl = TP.Planner("V2K4", level, tag0, dev)
    sys.argv = argv0
    assert pl.core.ckpt_sha == LA.SHA and pl.core.model.xa is None
    POST = {}
    d1_score_state = PC.score_state

    def post(core, geo, h, legal_R, legal_T, eps, z0, *a, **kw):
        want = kw.pop("keep_hits", False)
        out, tm, views = d1_score_state(core, geo, h, legal_R, legal_T, eps, z0, *a, keep_hits=True, **kw)
        if cap.armed:
            POST.update(geo=geo, z0=z0, n=POST.get("n", 0) + 1)
        if not want:
            out = {kk: v for kk, v in out.items() if kk != "hits"}
        return out, tm, views
    PC.score_state = post
    svc = lambda i: TP.MC.load_service_record(os.path.join(svc_dir, f"svc_t{i}.npz"))  # noqa: E731
    pc = dict(dp_info["policy_cfg"])
    arr, per, steps_ok = {}, {}, []
    for i in range(max(keys) + 1):
        rec = svc(i)
        L = log[i]
        cap.armed = i in keys
        cap.calls.clear()
        POST.clear()
        t0 = time.time()
        ans = pl.step(i, rec)
        greedy = ans["pick"]
        pick, fb, nvc = NV.nv_choice(ans["scores"], rec, f"T2|{FIR.GROUP}|{tag0}", i)
        sr, sl = np.asarray(ans["scores"], np.float64), np.asarray(L["scores"], np.float64)
        eq = bool(sr.shape == sl.shape and np.array_equal(sr, sl))
        pk = bool(pick == L["pick"] and greedy == L["pick_greedy_rule"] and fb == L["fallback"] and list(nvc) == list(L["nv_candidates"]))
        bx = (ans["refresh"] is None) == (L["refresh"] is None) and (ans["refresh"] is None or ans["refresh"]["box_m"] == L["refresh"]["box_m"])
        steps_ok.append(eq and pk and bx)
        if not (eq and pk and bx):
            raise RuntimeError(f"{tag} t{i}: replay differs from the EXP7 log (scores {eq} pick {pk} box {bx}) -- stopped")
        if i in keys:
            assert ans["refresh"] is not None and POST.get("n") == 1, "keyframe must be a refresh step with one scoring call"
            P, cnt = collect(torch, HP, POST["geo"], POST["z0"], pc, cap.calls)
            for f, x in P.items():
                arr[f"t{i:03d}_{f}"] = x
            per[i] = {"checks": {"d1_scores_bitwise_equal_log": eq, "pick_equal_log": pk, "refresh_box_equal_log": bx}, "pick": int(pick),
                      "n_points": int(len(P["pts"])), **cnt, "box_m": ans["refresh"]["box_m"], "noise_key": f"exp5-V2|task0cl|{tag0}|t{i}|k<k>",
                      "wall_s": time.time() - t0}
            print(f"{tag} t{i:3d} guards ok, views {cnt['n_views']} ({cnt['n_legal_views']} legal), new points {len(P['pts'])}", flush=True)
            cap.calls.clear()
            POST.clear()
            torch.cuda.empty_cache()
    meta = {"tag": tag, "domain": "indoor", "scene": level, "start": start, "run": f"EXP7 MP3D-150 OURS / V2M {tag0}", "keyframes": keys,
            "steps_replayed": f"0..{max(keys)}", "all_steps_equal_log": all(steps_ok), "per_keyframe": per,
            "all_ok": all(steps_ok) and all(all(p["checks"].values()) for p in per.values()), "pc": pc,
            "device": torch.cuda.get_device_name(dev), "ckpt_sha256": LA.SHA, "d_policy": dp_info, "d_config_moved_same_sha256": cfg_moved,
            "wall_s": time.time() - wall}
    save(tag, arr, meta)
    print(json.dumps({"tag": tag, "all_ok": meta["all_ok"], "wall_s": meta["wall_s"]}), flush=True)


if __name__ == "__main__":
    dom, scene, start = sys.argv[1], sys.argv[2], int(sys.argv[3])
    del sys.argv[1:]
    (run_outdoor if dom == "outdoor" else run_indoor)(scene, start)
