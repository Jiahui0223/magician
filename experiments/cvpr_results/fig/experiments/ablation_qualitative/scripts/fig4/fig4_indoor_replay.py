"""EXP9 Fig. 4 indoor -- exact single-episode replay of an EXP7 MP3D-150 RAYSCOUT trajectory on ONE GPU (seen2scene env, L40S).

WRITTEN, NOT RUN (2026-11-11). Launcher: fig4_indoor_replay.sh (sets the frozen EXP7 planner-child environment).
  python fig4_indoor_replay.py --level QUCTc6BB5sX_L0 [--steps 10 20 30 40 50] [--force] [--tol 0]
  python fig4_indoor_replay.py --level QUCTc6BB5sX_L0 --check-inputs        (CPU: input files / log consistency only)

What it replays: the frozen indoor chain of experiments/cvpr_results/fig/experiments/mp3d_uav/scripts/d_in_planner.py, assembled in this process in the
same order as its __main__ (no simulator, no stdin protocol):
  V3_CKPT = work_dirs/exp6_v3/task0_vae/checkpoints/final.pt (PV3.ckpt_override: sha256 7ed0ddd7...45ab6)
  T3_P1_MODE = b2 -> PF.patch()          (p1_full B2: D100 input map + sparse S10 novelty map)
  PV3.install()                          (planner_v3: V3Core, 4x packed grid as encoder input)
  DP.install("d1") with D_CONFIG = experiments/cvpr_results/fig/experiments/mp3d_uav/configs/d_config_mp3d.yaml and --scene <level>
                                          (MP3D pose table work_dirs/cvpr_results/exp7/pose_tables/<level>.npz)
  DIP.install_once_capture()             (capture-once of the S10 points)
  then t23_v2_in_planner.main's planner set-up: frozen-values hook with the V3 checkpoint, TP.Planner("V2K4", level, tag, cuda)
  (t06_planner V2K4 path, K = 4, R10, n_win = 5 region patched by t23 at import), and per step
  ans = pl.step(t, svc_t);  pick = v2nv_planner.nv_choice(ans["scores"], svc_t, "T2|V2M|<tag>", t)   (prefer-unvisited choice).
The service records fed to pl.step are the stored EXP7 records raw/OURS/V2M/<tag>/svc/svc_t<t>.npz (the agent's real observations),
so the planner state at every step is the state the closed loop had.
The LeakGuard of t23 is not installed (it only denies file reads; every planner.jsonl line of EXP7 has guard_denied == [], asserted).

Guards (every step t = 0 .. max(steps)), compared with the EXP7 planner.jsonl line of the same step:
  scores   D1 scores of all legal candidates == logged "scores" BITWISE (float64; the log stores Python repr floats, which round-trip
           exactly, so the recorded precision is full float64).  --tol > 0 only for diagnosis: states are then still marked
           scores_equal_log = False and fig4_select.py treats them as guard failures.
  pick     nv_choice pick == logged pick, pick_greedy_rule (argmax) == logged, fallback == logged, nv_candidates == logged  (always fatal)
  region   refresh box_m == logged box_m at every refresh step (exact list equality)
  next     svc t + 1 pose_idx == legal_idx[pick] (the executed view is the candidate we store)
  ckpt     planner core ckpt sha256 == 7ed0ddd7...45ab6 == planner_info.json
Not available indoors: the 4x grid hash guard (EXP7 indoor logs do not record it); the hash of every refresh grid is computed and saved
here (coarse_sha256) for future replays.

Sample capture (same mechanism as the outdoor fig4_scan.py / Fig. 2 m3_planner_replay.py: score_state with keep_hits=True): the D1
policy wrapper of d_policy already calls the frozen score_state with keep_hits=True and pops the hits only when not requested;
here v2_plan_core.score_state is wrapped once more to request keep_hits=True and keep (out, views, geo) of the planner's OWN call,
then the hits are removed from the dict returned to the planner. The samples saved are therefore exactly the K = 4 samples whose
values produced the logged D1 scores (no second forward). At the refresh steps t in --steps (default 10, 20, 30, 40, 50; the latent
is exactly the one of P_t), for the EXECUTED candidate (nv_choice pick) it saves, with the key names of the outdoor fig4 npz:
  b, y [4, 7296]; t_dec [4, 7296] (model units of the refresh region frame, inf = no hit); dz [7296]; k_M (region frame);
  cls, t_known [7296]; novel [4, 7296] (rays counted as new coverage by value_cov); value_k [4] (= out["h_value_k"][pick]);
  pick, R, T (= legal_R / legal_T[pick]); real_zbuf / real_mask (svc t + 1, 256 x 456), real_depth / real_valid (64 x 114 at pixels
  [2::4, 2::4], valid = mask & zbuf < 70 runtime units = 10 m), cur_zbuf / cur_mask (svc t) + replay metadata.
Depth z = t_dec * k_M * dz in runtime units (7 units = 1 m).
Outputs: work_dirs/cvpr_results/exp9_ablation_qualitative/fig4/indoor/<tag>_t<t>.npz, <tag>.jsonl (one metrics row per saved state, read by
fig4_select.py --domain indoor), <tag>.steps.jsonl (guard row of every replayed step), <tag>.done.json (summary)."""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig4_select as FS  # noqa: E402  (CPU only: pool definition / paths)

REPO = FS.REPO.rstrip("/")
EXP7S = os.path.join(REPO, "experiments", "cvpr_results", "fig", "experiments", "mp3d_uav", "scripts")
CKPT = os.path.join(REPO, "work_dirs", "exp6_v3", "task0_vae", "checkpoints", "final.pt")
SHA = "7ed0ddd72bb91d1e8c6563f3192201c24a49fe862b49d2387ea8770915145ab6"
D_CONFIG = os.path.join(REPO, "experiments", "cvpr_results", "fig", "experiments", "mp3d_uav", "configs", "d_config_mp3d.yaml")
POSE_TABLES = os.path.join(REPO, "work_dirs", "cvpr_results", "exp7", "pose_tables")
ENV = {"T3_P1_MODE": "b2", "D_POLICY": "d1", "D_CONFIG": D_CONFIG, "V3_CKPT": CKPT}      # = sim_in_d.child environment
GROUP = "V2M"
VCFG = {"eps_cov": 1.0, "cell_size": 1.0}
RANGE, GW = FS.RANGE, FS.GW


def paths(level, start):
    tag = f"{level}_S{start}"
    raw = FS.IN_RAW.format(tag=tag)
    return tag, raw, os.path.join(raw, "svc"), FS.IND


def check_inputs(level, start, steps):
    """CPU-only consistency of the inputs of one level (no torch import)."""
    tag, raw, svc, _ = paths(level, start)
    tmax = max(steps)
    log = [json.loads(x) for x in open(os.path.join(raw, "planner.jsonl"))]
    info = json.load(open(os.path.join(raw, "planner_info.json")))
    ok = {"planner_info_ckpt_sha": info["ckpt_sha256"] == SHA, "planner_info_d1": info.get("d_policy") == "d1",
          "planner_info_b2": info.get("t3_p1_mode") == "b2", "planner_info_n_win5": info.get("n_win") == 5,
          "planner_info_d_config": os.path.abspath(info.get("d_config", "")) == D_CONFIG, "log_steps_contiguous": [r["t"] for r in log] == list(range(len(log))),
          "log_len_ge_tmax": len(log) > tmax, "guard_denied_empty": all(r["guard_denied"] == [] for r in log),
          "svc_files": all(os.path.exists(os.path.join(svc, f"svc_t{t}.npz")) for t in range(tmax + 2)),
          "pose_table": os.path.exists(os.path.join(POSE_TABLES, f"{level}.npz")), "ckpt": os.path.exists(CKPT)}
    nxt = []
    for t in steps:                                         # executed view of the log == next record (cheap CPU check)
        a, b = np.load(os.path.join(svc, f"svc_t{t}.npz")), np.load(os.path.join(svc, f"svc_t{t + 1}.npz"))
        nxt.append(bool(np.array_equal(b["pose_idx"], a["legal_idx"][log[t]["pick"]])))
    ok["next_is_logged_pick_at_steps"] = all(nxt)
    ok["refresh_logged_at_steps"] = all(log[t]["refresh"] is not None for t in steps)
    return tag, ok, log


def novel_rays(HP, tt, v, geo, torch):
    """= fig4_scan.novel_rays: rays whose predicted hit value_cov counts as new coverage (in domain, > eps_cov from every S10 point)."""
    hit = torch.isfinite(tt)
    p = v["o"][None] + v["d"] * torch.where(hit, tt, torch.zeros_like(tt))[:, None]
    ijk = torch.floor(p / 0.011).long()
    for ax in range(3):
        ijk[:, ax] = ijk[:, ax].clamp(0, geo.dims[ax] - 1)
    hit = hit & geo.domain[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    out = np.zeros(tt.shape[0], bool)
    sel = torch.nonzero(hit)[:, 0]
    if sel.numel():
        pr = geo.fr.model_to_runtime(p[sel].double().cpu().numpy())
        dist, _ = HP.obs_tree().query(pr, k=1, distance_upper_bound=VCFG["eps_cov"])
        out[sel.cpu().numpy()[~np.isfinite(dist)]] = True
    return out


def replay(level, start, steps, tol, force):
    tag, ok, log = check_inputs(level, start, steps)
    assert all(ok.values()), {k: v for k, v in ok.items() if not v}
    tag, raw, svc_dir, out_dir = paths(level, start)
    os.makedirs(out_dir, exist_ok=True)
    done_p = os.path.join(out_dir, f"{tag}.done.json")
    if os.path.exists(done_p) and not force:
        print(f"{tag}: done ({done_p}); use --force to redo", flush=True)
        return
    for k, v in ENV.items():                               # the launcher sets them; refuse a different environment
        cur = os.environ.get(k, v)
        same = os.path.realpath(cur) == os.path.realpath(v) if k in ("D_CONFIG", "V3_CKPT") else cur == v
        if not same:
            raise RuntimeError(f"env {k}={cur} differs from the frozen EXP7 child value {v}")
        os.environ[k] = v                                  # canonical /bsuscratch path, as in the EXP7 planner_info.json
    # ---------------------------------------------------------------- frozen EXP7 chain (order of d_in_planner.__main__)
    sys.path.insert(0, EXP7S)
    import d_in_planner as DIP                             # imports t23_v2_in_planner (n_win = 5 region patch), p1_full, planner_v3, d_policy
    import torch
    P23, PF, PV3, DP, HP = DIP.P23, DIP.PF, DIP.PV3, DIP.DP, DIP.HP
    TP, NV, VF = P23.TP, P23.NV, P23.VF
    argv0 = sys.argv
    sys.argv = [os.path.join(EXP7S, "d_in_planner.py"), "--group", GROUP, "--card", level, "--tag", tag, "--ckpt", "<group ckpt>", "--sha256", "<group sha>",
                "--svc-dir", svc_dir]                      # the child's command line (sim_in_d.child)
    ck, sha = PV3.ckpt_override()
    assert os.path.abspath(ck) == CKPT and sha == SHA, (ck, sha)
    mode = PF.patch()
    assert mode == "b2", mode
    PV3.install()
    sys.argv += ["--scene", level]
    dp_info = DP.install(os.environ["D_POLICY"])
    del sys.argv[-2:]
    DIP.install_once_capture()
    # t23_v2_in_planner.main set-up (protocol channel / guard omitted)
    fv0 = VF.frozen_values()
    VF.frozen_values = lambda: dict(fv0, checkpoint={"path": os.path.relpath(ck, VF.REPO), "sha256": sha})
    dev = torch.device("cuda")
    pl = TP.Planner("V2K4", level, tag, dev)
    sys.argv = argv0
    assert pl.core.ckpt_sha == SHA, pl.core.ckpt_sha
    assert pl.core.model.xa is None, "V3-T0 must have no cross-attention"
    import v2_plan_core as PC
    # ---------------------------------------------------------------- capture hooks (no change of any computed value)
    CAP = {}
    d1_score_state = PC.score_state                        # = d_policy wrapper around the frozen score_state

    def score_state_capture(core, geo, h, legal_R, legal_T, eps, z0, *a, **kw):
        want = kw.pop("keep_hits", False)
        out, tm, views = d1_score_state(core, geo, h, legal_R, legal_T, eps, z0, *a, keep_hits=True, **kw)
        CAP.update(out=out, views=views, geo=geo, eps=eps, z0=z0, n_calls=CAP.get("n_calls", 0) + 1)
        if not want:
            out = {k: v for k, v in out.items() if k != "hits"}
        return out, tm, views
    PC.score_state = score_state_capture
    orig_coarse = PC.Geometry.coarse

    def coarse_hashed(self):
        g = orig_coarse(self)
        CAP["coarse_sha256"] = hashlib.sha256(g.cpu().numpy().tobytes()).hexdigest()      # same convention as the outdoor planner log
        return g
    PC.Geometry.coarse = coarse_hashed
    # ---------------------------------------------------------------- replay
    np_ = lambda x: x.detach().float().cpu().numpy()  # noqa: E731
    svc = lambda t: TP.MC.load_service_record(os.path.join(svc_dir, f"svc_t{t}.npz"))  # noqa: E731
    dev_name = torch.cuda.get_device_name(dev)
    if "L40S" not in dev_name:
        print(f"WARNING: {dev_name}; EXP7 ran on L40S (gpu114 / gpu115) -- bitwise score equality is only expected on the same GPU type", flush=True)
    tmax = max(steps)
    steps_f = open(os.path.join(out_dir, f"{tag}.steps.jsonl"), "w")
    rows, all_eq, all_pick, all_box, max_diff, last_hash, wall = [], True, True, True, 0.0, None, time.time()
    for t in range(tmax + 1):
        rec = svc(t)
        L = log[t]
        CAP.clear()
        t0 = time.time()
        ans = pl.step(t, rec)
        greedy = ans["pick"]
        pick, fb, nvc = NV.nv_choice(ans["scores"], rec, f"T2|{GROUP}|{tag}", t)
        dt = time.time() - t0
        sr, sl = np.asarray(ans["scores"], np.float64), np.asarray(L["scores"], np.float64)
        same_shape = sr.shape == sl.shape
        eq = bool(same_shape and np.array_equal(sr, sl))
        d = float(np.abs(sr - sl).max()) if same_shape and sr.size else (0.0 if same_shape else float("inf"))
        pk = bool(pick == L["pick"] and greedy == L["pick_greedy_rule"] and fb == L["fallback"] and list(nvc) == list(L["nv_candidates"]))
        bx = (ans["refresh"] is None) == (L["refresh"] is None) and (ans["refresh"] is None or ans["refresh"]["box_m"] == L["refresh"]["box_m"])
        if ans["refresh"] is not None:
            last_hash = CAP.get("coarse_sha256")
        all_eq, all_pick, all_box, max_diff = all_eq and eq, all_pick and pk, all_box and bx, max(max_diff, d)
        g = {"t": t, "n_legal": int(len(rec["legal_R"])), "scores_bitwise_equal_log": eq, "scores_max_abs_diff": d, "pick_replay": pick, "pick_logged": L["pick"],
             "pick_greedy_replay": greedy, "pick_greedy_logged": L["pick_greedy_rule"], "pick_equal_log": pk, "box_equal_log": bx,
             "refresh": ans["refresh"] is not None, "coarse_sha256": CAP.get("coarse_sha256"), "score_state_calls": CAP.get("n_calls", 0), "step_s": dt,
             "peak_mem_gb": torch.cuda.max_memory_allocated(dev) / 2 ** 30}
        steps_f.write(json.dumps(g) + "\n")
        steps_f.flush()
        print(f"{tag} t{t:3d} scores {'==' if eq else '!='} log (max |d| {d:.3g}) pick {pick}/{L['pick']} box {bx} {dt:.1f}s", flush=True)
        if not pk or not bx or (not eq and d > tol):
            raise RuntimeError(f"{tag} t{t}: replay differs from the EXP7 log (scores equal {eq}, max |d| {d}, pick {pk}, box {bx}) -- stopped")
        if t not in steps:
            continue
        # ------------------------------------------------------------ executed candidate of a refresh step
        assert ans["refresh"] is not None and CAP.get("n_calls") == 1, (t, CAP.get("n_calls"))
        out, views, geo = CAP["out"], CAP["views"], CAP["geo"]
        assert len(views) == len(rec["legal_R"]) and len(out["hits"]) == len(views)
        v, hit = views[pick], out["hits"][pick]
        nxt = svc(t + 1)
        next_is_pick = bool(np.array_equal(np.asarray(nxt["pose_idx"]), np.asarray(rec["legal_idx"])[pick]))
        td, dz, kM = np_(hit["t"]), np_(v["dz"]), float(geo.fr.k_M)
        dep = td.astype(np.float64) * kM * dz.astype(np.float64)[None]
        fin = np.isfinite(td)
        cls = np_(v["pr"]["cls"]).astype(np.int8)
        unk = cls == FS.CLS_UNKNOWN
        zb, mk = np.asarray(nxt["zbuf"], np.float32), np.asarray(nxt["mask"], bool)
        real = zb[2::4, 2::4][:, :GW].reshape(-1)
        rm = (mk & (zb < RANGE))[2::4, 2::4][:, :GW].reshape(-1)
        nov = np.stack([novel_rays(HP, hit["t"][q], v, geo, torch) for q in range(FS.K)])
        vk = np.asarray(out["h_value_k"][pick], np.float64)
        flip = float((fin.any(0) & ~fin.all(0))[unk].mean()) if unk.any() else 0.0          # = fig4_scan.py flip_share_on_unknown
        save = {"b": np_(hit["b"]), "y": np_(hit["y"]), "t_dec": td, "dz": dz, "cls": cls, "t_known": np_(v["pr"]["t_known"]), "novel": nov,
                "real_depth": real, "real_valid": rm, "real_zbuf": zb, "real_mask": mk, "value_k": vk, "pick": np.int64(pick),
                "R": np.asarray(rec["legal_R"])[pick], "T": np.asarray(rec["legal_T"])[pick], "k_M": np.float64(kM),
                "cur_zbuf": np.asarray(rec["zbuf"], np.float32), "cur_mask": np.asarray(rec["mask"], bool),
                "legal_idx": np.asarray(rec["legal_idx"]), "scores_replay": sr, "scores_logged": sl, "z0": np.float64(CAP["z0"]),
                "box_m": np.asarray(ans["refresh"]["box_m"], np.float64), "meta_json": json.dumps({
                    "level": level, "start": start, "tag": tag, "t": t, "t_r": t, "pick": pick, "noise_key": f"exp5-V2|task0cl|{tag}|t{t}|k<k>",
                    "coarse_sha256": last_hash, "ckpt_sha256": SHA, "device": dev_name, "d_policy": dp_info, "svc_dir": FS.rel(svc_dir + "/"),
                    "planner_log": FS.rel(os.path.join(raw, "planner.jsonl"))}, sort_keys=True, default=str)}
        np.savez_compressed(os.path.join(out_dir, f"{tag}_t{t}.npz"), **save)
        row = {"level": level, "start": start, "tag": tag, "t": t, "pick": int(pick), "n_legal": len(views),
               "scores_equal_log_0_to_t": all_eq, "scores_max_abs_diff_0_to_t": max_diff, "picks_equal_log_0_to_t": all_pick, "box_equal_log_0_to_t": all_box,
               "next_is_pick": next_is_pick, "coarse_sha256": last_hash, "d1_score_logged": float(L["scores"][pick]), "d1_score_replay": float(sr[pick]),
               "unknown_share": float(unk.mean()), "n_unknown": int(unk.sum()), "flip_share_on_unknown": flip,
               "pred_hit_share_on_unknown": float(fin[:, unk].mean()) if unk.any() else None, "real_valid_share": float(rm.mean()),
               "real_valid_share_on_unknown": float(rm[unk].mean()) if unk.any() else None, "value_k": vk.tolist(), "k_M": kM}
        rows.append(row)
        print(json.dumps(row), flush=True)
        del out, views, geo, hit, v
        CAP.clear()
        torch.cuda.empty_cache()
    steps_f.close()
    n_obs = sum(len(x) for x in HP.STATE["obs"])
    n_exp = sum(len(np.load(os.path.join(svc_dir, f"svc_t{t}.npz"))["sample_points"]) for t in range(tmax + 1))
    with open(os.path.join(out_dir, f"{tag}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump({"tag": tag, "level": level, "start": start, "steps_saved": list(steps), "replayed_t": [0, tmax], "scores_bitwise_equal_all": all_eq,
               "scores_max_abs_diff": max_diff, "tol": tol, "picks_equal_all": all_pick, "box_equal_all": all_box, "capture_once_points": n_obs,
               "capture_once_points_expected": n_exp, "device": dev_name, "wall_s": time.time() - wall, "inputs_check": ok}, open(done_p, "w"), indent=1)
    assert n_obs == n_exp, (n_obs, n_exp)
    print(f"{tag}: replay 0..{tmax} scores bitwise {all_eq} (max |d| {max_diff}), picks {all_pick}, boxes {all_box}; wall {time.time() - wall:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True, help="HO level key, e.g. QUCTc6BB5sX_L0 (start = first EXP7 start of the level)")
    ap.add_argument("--steps", type=int, nargs="+", default=list(FS.STEPS["indoor"]))
    ap.add_argument("--tol", type=float, default=0.0, help="diagnosis only: tolerated |score diff| (states stay scores_equal_log False)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check-inputs", action="store_true", help="CPU-only input check, no torch / GPU")
    a = ap.parse_args()
    first = FS.first_starts_indoor()
    assert a.level in first, f"{a.level} is not an HO-12 level: {sorted(first)}"
    assert all(t % 10 == 0 for t in a.steps), "only R10 refresh steps (latent of P_t)"
    if a.check_inputs:
        tag, ok, _ = check_inputs(a.level, first[a.level], a.steps)
        print(tag, json.dumps(ok), "ALL_OK" if all(ok.values()) else "FAIL", flush=True)
        return
    replay(a.level, first[a.level], sorted(a.steps), a.tol, a.force)


if __name__ == "__main__":
    main()
